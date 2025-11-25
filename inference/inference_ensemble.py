import os
import cv2
import numpy as np
import pandas as pd
import torch
import segmentation_models_pytorch as smp
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# --- Config ---
TEST_IMG_DIR = './UAV_dataset/test/imgs'
OUTPUT_CSV = 'submission_ensemble.csv'
CLASSES = 16
IMG_SIZE = (768, 768)
DEVICE = 'cuda:1'
# 請修改這裡，指向你兩個實驗存下來的 best_model.pth
MODEL_1_PATH = 'checkpoints2/best_model.pth' # 實驗一 (0.53781) 的權重
MODEL_2_PATH = 'checkpoints3/best_model.pth' # 實驗二 (0.54699) 的權重

# --- Model Def ---
def get_model():
    # 兩個都是 ResNet34
    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=3,
        classes=CLASSES,
    )
    return model

def rle_encode(mask):
    pixels = mask.flatten(order='F')
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[:-1:2]
    return ' '.join(str(x) for x in runs)

class TestDataset(Dataset):
    def __init__(self, img_dir):
        self.img_dir = img_dir
        self.img_ids = sorted([f for f in os.listdir(img_dir) if f.endswith('.png')])

    def __len__(self):
        return len(self.img_ids)

    def __getitem__(self, idx):
        img_name = self.img_ids[idx]
        img_path = os.path.join(self.img_dir, img_name)
        image_bgr = cv2.imread(img_path)
        h, w = image_bgr.shape[:2]
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        image_resized = cv2.resize(image_rgb, IMG_SIZE)
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        image_norm = (image_resized / 255.0 - mean) / std
        image_norm = image_norm.astype(np.float32)
        image_norm = image_norm.transpose(2, 0, 1)
        return torch.from_numpy(image_norm), img_name, h, w

def main():
    print(f"Loading models...")
    # Load Model 1
    model1 = get_model().to(DEVICE)
    model1.load_state_dict(torch.load(MODEL_1_PATH, map_location=DEVICE))
    model1.eval()
    
    # Load Model 2
    model2 = get_model().to(DEVICE)
    model2.load_state_dict(torch.load(MODEL_2_PATH, map_location=DEVICE))
    model2.eval()

    test_dataset = TestDataset(TEST_IMG_DIR)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=4)

    records = []
    print("Start Ensemble Inference (Model 1 + Model 2 with TTA)...")

    with torch.no_grad():
        for images, img_names, heights, widths in tqdm(test_loader):
            images = images.to(DEVICE)
            
            # --- Model 1 Prediction (with TTA) ---
            # Original
            p1_raw = torch.softmax(model1(images), dim=1)
            # HFlip
            p1_h = torch.softmax(torch.flip(model1(torch.flip(images, [3])), [3]), dim=1)
            # VFlip
            p1_v = torch.softmax(torch.flip(model1(torch.flip(images, [2])), [2]), dim=1)
            
            avg_p1 = (p1_raw + p1_h + p1_v) / 3.0
            
            # --- Model 2 Prediction (with TTA) ---
            # Original
            p2_raw = torch.softmax(model2(images), dim=1)
            # HFlip
            p2_h = torch.softmax(torch.flip(model2(torch.flip(images, [3])), [3]), dim=1)
            # VFlip
            p2_v = torch.softmax(torch.flip(model2(torch.flip(images, [2])), [2]), dim=1)
            
            avg_p2 = (p2_raw + p2_h + p2_v) / 3.0
            
            # --- Ensemble (Soft Voting) ---
            # 也可以給 Model 2 (0.54) 更高的權重，例如 0.4 * p1 + 0.6 * p2
            final_prob = 0.4 * avg_p1 + 0.6 * avg_p2 
            
            pred_mask = torch.argmax(final_prob, dim=1).squeeze().cpu().numpy().astype(np.uint8)
            
            # Resize Back
            original_h = heights.item()
            original_w = widths.item()
            pred_mask_original = cv2.resize(pred_mask, (original_w, original_h), interpolation=cv2.INTER_NEAREST)
            
            # Save
            img_id = img_names[0]
            row = {"img": img_id}
            for class_id in range(CLASSES):
                class_binary_mask = (pred_mask_original == class_id).astype(np.uint8)
                if class_binary_mask.sum() == 0:
                    row[f"class_{class_id}"] = "none"
                else:
                    row[f"class_{class_id}"] = rle_encode(class_binary_mask)
            records.append(row)

    df = pd.DataFrame(records)
    cols = ["img"] + [f"class_{i}" for i in range(CLASSES)]
    df = df[cols]
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"Ensemble Submission saved to {OUTPUT_CSV}")

if __name__ == '__main__':
    main()