import os
import cv2
import numpy as np
import pandas as pd
import torch
import segmentation_models_pytorch as smp
from torch.utils.data import Dataset, DataLoader

# --- 1. Config (請確認與訓練時一致) ---
TEST_IMG_DIR = './UAV_dataset/test/imgs'  # 測試集路徑 [cite: 36]
OUTPUT_CSV = './results/submission6.csv'        # 輸出檔名 [cite: 110]
MODEL_PATH = 'checkpoints/model_epoch_48.pth'        # 你訓練好的權重檔
CLASSES = 16
IMG_SIZE = (768, 768)                # 模型訓練時的輸入大小
DEVICE = 'cuda:0'

# --- 2. Model Definition (必須與訓練時完全相同) ---
def get_model():
    # 如果你訓練時用的是 ResNet34，這裡也要改 ResNet34
    model = smp.Unet(
        encoder_name="resnet50",
        encoder_weights=None,   # 推理時不需要下載 pre-trained weights，載入 state_dict 即可
        in_channels=3,
        classes=CLASSES,
    )
    return model

# --- 3. RLE Encode Function (來自你的 submit.py) ---
# 絕對不要改動這裡的邏輯，特別是 order='F'
def rle_encode(mask):
    pixels = mask.flatten(order='F')
    pixels = np.concatenate([[0], pixels, [0]])  # padding
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[:-1:2]
    return ' '.join(str(x) for x in runs)

# --- 4. Dataset for Inference ---
class TestDataset(Dataset):
    def __init__(self, img_dir, transform=None):
        self.img_dir = img_dir
        self.img_ids = sorted([f for f in os.listdir(img_dir) if f.endswith('.png')])

    def __len__(self):
        return len(self.img_ids)

    def __getitem__(self, idx):
        img_name = self.img_ids[idx]
        img_path = os.path.join(self.img_dir, img_name)
        
        # 讀取圖片並保留原始尺寸資訊
        image_bgr = cv2.imread(img_path)
        h, w = image_bgr.shape[:2]  # 獲取原圖尺寸
        
        # Preprocessing
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        image_resized = cv2.resize(image_rgb, IMG_SIZE)
        
        # Normalization (要與訓練時一致，例如 /255.0)
        tensor_img = image_resized.astype('float32') / 255.0
        tensor_img = tensor_img.transpose(2, 0, 1) # HWC -> CHW
        
        return torch.from_numpy(tensor_img), img_name, h, w

# --- 5. Main Inference Loop ---
def main():
    print(f"Loading model from {MODEL_PATH}...")
    model = get_model()
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()

    test_dataset = TestDataset(TEST_IMG_DIR)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=2)

    records = []
    print(f"Start inference on {len(test_dataset)} images...")

    with torch.no_grad():
        for i, (images, img_names, heights, widths) in enumerate(test_loader):
            images = images.to(DEVICE)
            
            # Forward pass
            outputs = model(images)  # shape: [1, 16, 512, 512]
            
            # 取得每個 pixel 機率最大的類別 (0-15)
            pred_mask = torch.argmax(outputs, dim=1).squeeze().cpu().numpy().astype(np.uint8)
            
            # --- 關鍵步驟：Resize 回原圖尺寸 ---
            original_h = heights.item()
            original_w = widths.item()
            
            # 使用 Nearest Neighbor 插值以保持類別整數 (0, 1, 2...) 不變
            pred_mask_original = cv2.resize(pred_mask, (original_w, original_h), interpolation=cv2.INTER_NEAREST)
            
            # --- RLE Encoding ---
            img_id = img_names[0]
            row = {"img": img_id}
            
            for class_id in range(CLASSES):
                # 建立該類別的 Binary Mask
                class_binary_mask = (pred_mask_original == class_id).astype(np.uint8)
                
                if class_binary_mask.sum() == 0:
                    row[f"class_{class_id}"] = "" # 或者根據 sample_submission 看是留空還是 "none"
                    # 注意：通常 Kaggle CSV 若無內容則留空，submit.py 寫 "none"，請依照 submit.py
                    row[f"class_{class_id}"] = "none" # Follow submit.py logic
                else:
                    row[f"class_{class_id}"] = rle_encode(class_binary_mask)
            
            records.append(row)
            
            if (i + 1) % 100 == 0:
                print(f"Processed {i + 1} images...")

    # Save to CSV
    df = pd.DataFrame(records)
    # 確保欄位順序正確 (img, class_0, class_1, ... class_15)
    cols = ["img"] + [f"class_{i}" for i in range(CLASSES)]
    df = df[cols] 
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"Done! Submission saved to {OUTPUT_CSV}")

if __name__ == '__main__':
    main()