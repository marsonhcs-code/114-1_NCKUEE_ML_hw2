"""
UAV Semantic Segmentation Training Script
Course: Machine Learning (NCKU EE)
Student ID: N26141826
Description:
    This script trains a U-Net model with a ResNet34 encoder for semantic segmentation
    of UAV aerial imagery. It includes data preprocessing, augmentation, training loop
    with validation, visualization of progress, and final submission generation with TTA.

Key Features:
    - Architecture: U-Net + ResNet34 (Pre-trained on ImageNet)
    - Loss Function: Combo Loss (0.5 * CrossEntropy + 0.5 * Jaccard Loss)
    - Optimization: AdamW + CosineAnnealingLR
    - Input Size: 768x768 (Optimized for native resolution & memory)
    - Inference: Test Time Augmentation (TTA) enabled.
"""

import os
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from tqdm import tqdm
import albumentations as A
from albumentations.pytorch import ToTensorV2

# ==========================================
# 1. Configuration & Hyperparameters
# ==========================================
CONFIG = {
    "DATA_DIR": './UAV_dataset',
    "TRAIN_IMG_DIR": './UAV_dataset/train/imgs',
    "TRAIN_MASK_DIR": './UAV_dataset/train/masks',
    "TEST_IMG_DIR": './UAV_dataset/test/imgs',  # Script will auto-detect subfolder
    "CHECKPOINT_DIR": './checkpoints',
    "VIS_DIR": './progress_images',
    "LOG_FILE": 'training_log.csv',
    "SUBMISSION_FILE": 'submission.csv',
    
    "IMG_SIZE": (768, 768),  # Selected to match native resolution ~800x600
    "BATCH_SIZE": 8,         # Optimized for 24GB VRAM
    "CLASSES": 16,
    "EPOCHS": 50,
    "LR": 1e-4,
    "WEIGHT_DECAY": 1e-2,
    "DEVICE": 'cuda:1' if torch.cuda.is_available() else 'cpu'
}

# Create necessary directories
os.makedirs(CONFIG["CHECKPOINT_DIR"], exist_ok=True)
os.makedirs(CONFIG["VIS_DIR"], exist_ok=True)

print(f"✅ Configuration Loaded. Using Device: {CONFIG['DEVICE']}")

# ==========================================
# 2. Data Preprocessing & Augmentation
# ==========================================
def get_training_augmentation():
    """
    Defines the heavy augmentation pipeline to prevent overfitting.
    Includes Geometric (Flip, Rotate) and Photometric (Color, Noise) transformations.
    """
    train_transform = [
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.7),
        # Affine transform replaces ShiftScaleRotate to avoid warnings
        A.Affine(scale=(0.9, 1.1), rotate=(-15, 15), translate_percent=(-0.1, 0.1), p=0.7),
        
        # Simulating weather conditions (Fog, Dust, etc.)
        A.OneOf([
            A.RandomBrightnessContrast(p=1),
            A.HueSaturationValue(p=1),
            A.RandomGamma(p=1),
        ], p=0.5),
        
        A.OneOf([
            A.GaussianBlur(p=1),
            A.MotionBlur(p=1),
            A.GaussNoise(p=1),
        ], p=0.3),
        
        # Preprocessing
        A.Resize(height=CONFIG["IMG_SIZE"][0], width=CONFIG["IMG_SIZE"][1]),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ]
    return A.Compose(train_transform)

def get_validation_augmentation():
    """Simple resizing and normalization for validation/testing."""
    test_transform = [
        A.Resize(height=CONFIG["IMG_SIZE"][0], width=CONFIG["IMG_SIZE"][1]),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ]
    return A.Compose(test_transform)

# ==========================================
# 3. Dataset Class
# ==========================================
class UAVDataset(Dataset):
    """
    Custom Dataset for UAV Semantic Segmentation.
    Handles image loading, mask cleaning, and augmentation application.
    """
    def __init__(self, img_dir, mask_dir=None, augmentation=None):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.img_ids = sorted([f for f in os.listdir(img_dir) if f.endswith('.png')])
        self.augmentation = augmentation

    def __len__(self):
        return len(self.img_ids)

    def __getitem__(self, idx):
        img_name = self.img_ids[idx]
        img_path = os.path.join(self.img_dir, img_name)
        
        # Load Image (RGB)
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.mask_dir:
            # Load Mask (Grayscale)
            mask_path = os.path.join(self.mask_dir, img_name)
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            
            # Apply Augmentations
            if self.augmentation:
                augmented = self.augmentation(image=image, mask=mask)
                image = augmented['image']
                mask = augmented['mask']
            
            # [Safety Check] Ensure labels are within 0-15 range
            mask[mask >= CONFIG["CLASSES"]] = 0 
            mask = mask.long()
            
            return image, mask, img_name
        else:
            # Inference Mode (No Mask)
            if self.augmentation:
                augmented = self.augmentation(image=image)
                image = augmented['image']
            return image, img_name

# ==========================================
# 4. Model & Loss Definition
# ==========================================
def build_model():
    """
    Constructs the U-Net model with ResNet34 encoder.
    """
    model = smp.Unet(
        encoder_name="resnet34",        # Lighter backbone to prevent overfitting
        encoder_weights="imagenet",     # Transfer learning
        in_channels=3,                  
        classes=CONFIG["CLASSES"],                
    )
    return model

def combo_loss(preds, targets):
    """
    Custom loss combining CrossEntropy (pixel-wise accuracy) and Jaccard (IoU optimization).
    """
    ce_loss = nn.CrossEntropyLoss()(preds, targets)
    jaccard_loss = smp.losses.JaccardLoss(mode='multiclass', from_logits=True)(preds, targets)
    return 0.5 * ce_loss + 0.5 * jaccard_loss

# ==========================================
# 5. Helper Functions (Metrics, Plotting, RLE)
# ==========================================
def compute_iou_batch(preds, labels, num_classes=16):
    """Computes Mean IoU for a single batch."""
    iou_list = []
    preds = torch.argmax(preds, dim=1).flatten()
    labels = labels.flatten()
    
    for cls in range(num_classes):
        pred_inds = (preds == cls)
        target_inds = (labels == cls)
        intersection = (pred_inds & target_inds).sum().item()
        union = pred_inds.sum().item() + target_inds.sum().item() - intersection
        
        if union == 0:
            iou_list.append(float('nan')) 
        else:
            iou_list.append(intersection / union)
    return np.nanmean(iou_list)

def rle_encode(mask):
    """Run-Length Encoding for Kaggle Submission."""
    pixels = mask.flatten(order='F')
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[:-1:2]
    return ' '.join(str(x) for x in runs)

def save_progress_image(model, dataset, device, epoch, save_dir):
    """Visualizes predictions using GridSpec layout."""
    model.eval()
    raw_image, mask_true, fname = dataset[0] 
    input_tensor = raw_image.unsqueeze(0).to(device)
    
    with torch.no_grad():
        output = model(input_tensor)
        pred_mask = torch.argmax(output, dim=1).squeeze().cpu().numpy()
    
    # Un-normalize for display
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img_show = raw_image.permute(1, 2, 0).cpu().numpy()
    img_show = std * img_show + mean
    img_show = np.clip(img_show, 0, 1)
    mask_true = mask_true.cpu().numpy()

    # Plotting
    fig = plt.figure(figsize=(20, 8))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1, 1, 1], wspace=0.3)
    
    titles = [f"Original: {fname}\n(Epoch {epoch+1})", "Ground Truth", "Prediction"]
    images = [img_show, mask_true, pred_mask]
    
    for i in range(3):
        ax = plt.subplot(gs[i])
        if i == 0:
            ax.imshow(images[i])
        else:
            ax.imshow(images[i], cmap='tab20', vmin=0, vmax=15, interpolation='nearest')
        ax.set_title(titles[i], fontsize=14, pad=10)
        ax.axis('off')

    plt.subplots_adjust(top=0.85, bottom=0.05, left=0.05, right=0.95)
    plt.savefig(os.path.join(save_dir, f"epoch_{epoch+1:03d}.png"), dpi=150, bbox_inches='tight')
    plt.close(fig)
    model.train()

def plot_training_history(log_file):
    """Generates Loss and IoU curves from the CSV log."""
    if not os.path.exists(log_file): return
    df = pd.read_csv(log_file)
    epochs = df['epoch']
    
    # Plot Loss
    plt.figure(figsize=(10, 5))
    plt.plot(epochs, df['train_loss'], label='Train Loss', color='blue')
    plt.plot(epochs, df['val_loss'], label='Val Loss', color='orange')
    plt.title('Training & Validation Loss')
    plt.xlabel('Epoch'), plt.ylabel('Loss'), plt.legend(), plt.grid(True)
    plt.savefig('loss_curve.png')
    plt.close()
    
    # Plot IoU
    plt.figure(figsize=(10, 5))
    plt.plot(epochs, df['val_iou'], label='Validation mIoU', color='green')
    plt.title('Evaluation Metric (mIoU)')
    plt.xlabel('Epoch'), plt.ylabel('Mean IoU'), plt.legend(), plt.grid(True)
    plt.savefig('iou_curve.png') 
    plt.close()

# ==========================================
# 6. Training & Validation Loop
# ==========================================
def train_one_epoch(model, loader, optimizer, device):
    model.train()
    running_loss = 0.0
    loop = tqdm(loader, desc="Training")
    
    for images, masks, _ in loop:
        images, masks = images.to(device), masks.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = combo_loss(outputs, masks)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        loop.set_postfix(loss=loss.item())
        
    return running_loss / len(loader)

def validate(model, loader, device):
    model.eval()
    val_loss = 0.0
    val_iou_accum = 0.0
    
    with torch.no_grad():
        for images, masks, _ in loader:
            images, masks = images.to(device), masks.to(device)
            outputs = model(images)
            loss = combo_loss(outputs, masks)
            val_loss += loss.item()
            val_iou_accum += compute_iou_batch(outputs, masks, CONFIG["CLASSES"])
            
    return val_loss / len(loader), val_iou_accum / len(loader)

# ==========================================
# 7. Final Inference & Submission (with TTA)
# ==========================================
def generate_submission(model, device):
    """
    Generates submission.csv using Test Time Augmentation (TTA).
    """
    print("\n🚀 Starting Final Inference with TTA...")
    
    # Auto-detect test images path
    test_dir = CONFIG["TEST_IMG_DIR"]
    if not os.path.exists(test_dir) or not any(f.endswith('.png') for f in os.listdir(test_dir)):
        possible_sub = os.path.join(test_dir, 'images')
        if os.path.exists(possible_sub):
            test_dir = possible_sub
    print(f"Reading test images from: {test_dir}")

    # Helper class specifically for Inference
    class TestDataset(Dataset):
        def __init__(self, img_dir):
            self.img_ids = sorted([f for f in os.listdir(img_dir) if f.endswith('.png')])
            self.img_dir = img_dir
        def __len__(self): return len(self.img_ids)
        def __getitem__(self, idx):
            img_name = self.img_ids[idx]
            path = os.path.join(self.img_dir, img_name)
            img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
            h, w = img.shape[:2]
            # Preprocess
            img_res = cv2.resize(img, CONFIG["IMG_SIZE"])
            norm = (img_res / 255.0 - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
            norm = norm.transpose(2, 0, 1).astype(np.float32)
            return torch.from_numpy(norm), img_name, h, w

    test_ds = TestDataset(test_dir)
    loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=0)
    
    model.eval()
    records = []
    
    with torch.no_grad():
        for images, img_names, heights, widths in tqdm(loader, desc="Inference"):
            images = images.to(device)
            
            # TTA: Original + Horizontal Flip + Vertical Flip
            p1 = torch.softmax(model(images), dim=1)
            p2 = torch.softmax(torch.flip(model(torch.flip(images, [3])), [3]), dim=1) # H-Flip
            p3 = torch.softmax(torch.flip(model(torch.flip(images, [2])), [2]), dim=1) # V-Flip
            
            avg_prob = (p1 + p2 + p3) / 3.0
            pred_mask = torch.argmax(avg_prob, dim=1).squeeze().cpu().numpy().astype(np.uint8)
            
            # Resize back to original size
            pred_mask = cv2.resize(pred_mask, (widths.item(), heights.item()), interpolation=cv2.INTER_NEAREST)
            
            # RLE Encoding
            row = {"img": img_names[0]}
            for cid in range(CONFIG["CLASSES"]):
                binary_mask = (pred_mask == cid).astype(np.uint8)
                row[f"class_{cid}"] = rle_encode(binary_mask) if binary_mask.sum() > 0 else "none"
            records.append(row)
            
    # Save CSV
    df = pd.DataFrame(records)
    cols = ["img"] + [f"class_{i}" for i in range(CONFIG["CLASSES"])]
    df = df[cols]
    df.to_csv(CONFIG["SUBMISSION_FILE"], index=False)
    print(f"✅ Submission saved to {CONFIG['SUBMISSION_FILE']}")

# ==========================================
# 8. Main Execution Flow
# ==========================================
def main():
    torch.cuda.empty_cache()
    
    # 1. Setup Data
    full_ds = UAVDataset(CONFIG["TRAIN_IMG_DIR"], CONFIG["TRAIN_MASK_DIR"], augmentation=get_training_augmentation())
    train_sz = int(0.9 * len(full_ds))
    val_sz = len(full_ds) - train_sz
    train_ds, val_ds = torch.utils.data.random_split(full_ds, [train_sz, val_sz])
    
    # Visualization Dataset (Fixed for monitoring)
    viz_ds = UAVDataset(CONFIG["TRAIN_IMG_DIR"], CONFIG["TRAIN_MASK_DIR"], augmentation=get_validation_augmentation())
    viz_subset = torch.utils.data.Subset(viz_ds, [0]) 

    train_loader = DataLoader(train_ds, batch_size=CONFIG["BATCH_SIZE"], shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=CONFIG["BATCH_SIZE"], shuffle=False, num_workers=4, pin_memory=True)
    
    # 2. Setup Model & Optimizer
    print(f"🏗️ Building Model: U-Net (ResNet34) on {CONFIG['DEVICE']}...")
    model = build_model().to(CONFIG["DEVICE"])
    optimizer = optim.AdamW(model.parameters(), lr=CONFIG["LR"], weight_decay=CONFIG["WEIGHT_DECAY"])
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CONFIG["EPOCHS"], eta_min=1e-6)
    
    # 3. Training Loop
    best_iou = 0.0
    log_data = []
    
    print("🚀 Start Training...")
    for epoch in range(CONFIG["EPOCHS"]):
        print(f"\nEpoch {epoch+1}/{CONFIG['EPOCHS']}")
        
        train_loss = train_one_epoch(model, train_loader, optimizer, CONFIG["DEVICE"])
        val_loss, val_iou = validate(model, val_loader, CONFIG["DEVICE"])
        scheduler.step()
        
        # Logging
        current_lr = scheduler.get_last_lr()[0]
        print(f"   [Result] Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val mIoU: {val_iou:.4f}")
        
        log_data.append({"epoch": epoch+1, "train_loss": train_loss, "val_loss": val_loss, "val_iou": val_iou, "lr": current_lr})
        pd.DataFrame(log_data).to_csv(CONFIG["LOG_FILE"], index=False)
        
        # Plotting & Saving
        plot_training_history(CONFIG["LOG_FILE"])
        save_progress_image(model, viz_subset, CONFIG["DEVICE"], epoch, CONFIG["VIS_DIR"])
        
        # Save Best Model
        if val_iou > best_iou:
            best_iou = val_iou
            torch.save(model.state_dict(), "best_model.pth")
            print(f"   🏆 New Best Model Saved! (mIoU: {best_iou:.4f})")
            
    print("🏁 Training Complete!")
    
    # 4. Final Inference
    # Load best weights
    model.load_state_dict(torch.load("best_model.pth"))
    generate_submission(model, CONFIG["DEVICE"])

if __name__ == '__main__':
    main()