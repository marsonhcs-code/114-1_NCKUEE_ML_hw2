import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import random

# --- 設定路徑 ---
# 請確保路徑對應到你的資料夾結構
DATA_DIR = '../UAV_dataset'
TRAIN_IMG_DIR = os.path.join(DATA_DIR, 'train/imgs')
TRAIN_MASK_DIR = os.path.join(DATA_DIR, 'train/masks')

def visualize_sample(num_samples=3):
    # 取得所有圖片檔名
    all_files = sorted([f for f in os.listdir(TRAIN_IMG_DIR) if f.endswith('.png')])
    
    # 隨機挑選幾張圖片
    sample_files = random.sample(all_files, num_samples)
    
    for i, file_name in enumerate(sample_files):
        # 1. 讀取圖片 (Original Image)
        img_path = os.path.join(TRAIN_IMG_DIR, file_name)
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) # 轉成 RGB 顯示才正常
        
        # 2. 讀取 Mask (Ground Truth)
        mask_path = os.path.join(TRAIN_MASK_DIR, file_name)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        
        # 3. 畫圖 (Side-by-Side Comparison)
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        
        # 左圖：原始影像
        axes[0].imshow(image)
        axes[0].set_title(f"Original Image: {file_name}")
        axes[0].axis('off')
        
        # 右圖：Segmentation Mask
        # 使用 'tab20' colormap，它有 20 種高對比顏色，非常適合顯示 16 類別
        im = axes[1].imshow(mask, cmap='tab20', vmin=0, vmax=19)
        axes[1].set_title(f"Ground Truth Mask (16 Classes)")
        axes[1].axis('off')
        
        # 加入 Colorbar 方便對照 (Optional)
        cbar = plt.colorbar(im, ax=axes[1], ticks=range(16))
        cbar.ax.set_yticklabels([f'Class {i}' for i in range(16)])
        
        # 存檔或顯示
        output_filename = f"vis_sample_{i}.png"
        plt.tight_layout()
        plt.savefig(output_filename, dpi=150)
        print(f"Saved visualization to {output_filename}")
        plt.show()

if __name__ == "__main__":
    # 檢查路徑是否存在
    if os.path.exists(TRAIN_IMG_DIR) and os.path.exists(TRAIN_MASK_DIR):
        visualize_sample(num_samples=2) # 預設產生 2 組對照圖
    else:
        print("Error: 資料夾路徑錯誤，請確認 UAV_dataset 位置")