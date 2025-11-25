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
OUTPUT_CSV = './results/submission_tta3.csv' # 輸出檔名改一下
MODEL_PATH = 'checkpoints3/best_model.pth'     # 用你現在訓練出最好的那個
CLASSES = 16
IMG_SIZE = (768, 768)
DEVICE = 'cuda:1' 

# --- Model ---
def get_model():
    # 必須跟訓練時一樣 (ResNet50)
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
    print(f"Loading model for TTA inference...")
    model = get_model()
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()

    test_dataset = TestDataset(TEST_IMG_DIR)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=4)

    records = []
    print("Start TTA Inference (Original + HFlip + VFlip)...")

    with torch.no_grad():
        for images, img_names, heights, widths in tqdm(test_loader):
            images = images.to(DEVICE)
            
            # 1. 預測原圖
            output1 = model(images) # Logits
            prob1 = torch.softmax(output1, dim=1) # 轉成機率
            
            # 2. 預測水平翻轉 (Horizontal Flip)
            images_h = torch.flip(images, dims=[3]) # dim 3 is width
            output_h = model(images_h)
            prob_h = torch.softmax(output_h, dim=1)
            prob_h = torch.flip(prob_h, dims=[3]) # 翻轉回來
            
            # 3. 預測垂直翻轉 (Vertical Flip)
            images_v = torch.flip(images, dims=[2]) # dim 2 is height
            output_v = model(images_v)
            prob_v = torch.softmax(output_v, dim=1)
            prob_v = torch.flip(prob_v, dims=[2]) # 翻轉回來
            
            # --- 平均三個結果 ---
            avg_prob = (prob1 + prob_h + prob_v) / 3.0
            
            pred_mask = torch.argmax(avg_prob, dim=1).squeeze().cpu().numpy().astype(np.uint8)
            
            # Resize 回原圖
            original_h = heights.item()
            original_w = widths.item()
            pred_mask_original = cv2.resize(pred_mask, (original_w, original_h), interpolation=cv2.INTER_NEAREST)
            
            # RLE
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
    print(f"TTA Submission saved to {OUTPUT_CSV}")

if __name__ == '__main__':
    main()