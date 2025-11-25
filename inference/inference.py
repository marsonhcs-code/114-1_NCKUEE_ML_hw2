import os
import cv2
import torch
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader

from train import get_model, UAVDataset
# 記得引入上面定義的 UAVDataset 和 get_model

# --- Config ---
TEST_IMG_DIR = './UAV_dataset/test/imgs' # [cite: 36]
OUTPUT_CSV = './results/submission.csv'
MODEL_PATH = 'best_model.pth'
IMG_SIZE = (512, 512)
ORIGINAL_SIZE = (600, 800) # 重要！要 Resize 回原圖大小 (通常是 720x1280 或 1080x1920，請檢查原圖)
DEVICE = 'cuda' 

# --- RLE Encoding Function (From submit.py) [cite: 95] ---
def rle_encode(mask):
    pixels = mask.flatten(order='F')
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[:-1:2]
    return ' '.join(str(x) for x in runs)

def predict_and_submit():
    # Load Model
    model = get_model()
    model.load_state_dict(torch.load(MODEL_PATH))
    model.to(DEVICE)
    model.eval()

    test_dataset = UAVDataset(TEST_IMG_DIR, transform=None) # Mode without masks
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
    
    records = []
    print("Predicting...")
    
    with torch.no_grad():
        for images, img_name in test_loader:
            images = images.to(DEVICE)
            outputs = model(images) # Output shape: [1, 16, 512, 512]
            
            # 取最大機率的類別
            pred_mask = torch.argmax(outputs, dim=1).squeeze().cpu().numpy().astype(np.uint8)
            
            # Resize back to original size for submission correctness
            # 注意：你需要先讀取一張原圖來確認 ORIGINAL_SIZE，假設原圖是 720x1280
            # pred_mask = cv2.resize(pred_mask, (1280, 720), interpolation=cv2.INTER_NEAREST)
            # 如果原圖大小不一，要在 loop 裡讀取原圖尺寸
            
            # 這裡簡單處理，建議先確認測試集圖片大小。若統一，直接 resize。
            # 若不統一，需動態取得：
            temp_img = cv2.imread(os.path.join(TEST_IMG_DIR, img_name[0]))
            h, w, _ = temp_img.shape
            pred_mask = cv2.resize(pred_mask, (w, h), interpolation=cv2.INTER_NEAREST)

            # Generate RLE
            row = {"img": img_name[0]}
            for class_id in range(16):
                class_mask = (pred_mask == class_id).astype(np.uint8)
                if class_mask.sum() == 0:
                    row[f"class_{class_id}"] = "none" #
                else:
                    row[f"class_{class_id}"] = rle_encode(class_mask)
            records.append(row)
            
            if len(records) % 50 == 0:
                print(f"Processed {len(records)} images...")

    df = pd.DataFrame(records)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"Submission saved to {OUTPUT_CSV}")

if __name__ == '__main__':
    predict_and_submit()