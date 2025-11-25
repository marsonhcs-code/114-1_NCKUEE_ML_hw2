import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

# --- Config ---
MASK_DIR = '../UAV_dataset/train/masks' # 請確認路徑
NUM_CLASSES = 16
# 如果你知道類別名稱最好填上去，不知道的話就用 Class 0-15
CLASS_NAMES = [f"Class {i}" for i in range(NUM_CLASSES)] 

def calculate_statistics():
    # 初始化計數器
    pixel_counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    image_counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    
    mask_files = [f for f in os.listdir(MASK_DIR) if f.endswith('.png')]
    print(f"Analyzing {len(mask_files)} masks...")
    
    for mask_file in tqdm(mask_files):
        mask_path = os.path.join(MASK_DIR, mask_file)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        
        # 1. 統計像素量 (Pixel Count)
        # np.bincount 計算每個數值出現的次數
        counts = np.bincount(mask.flatten(), minlength=NUM_CLASSES)
        # 防呆：有些 mask 可能有雜訊 > 15，只取前 16 個
        if len(counts) > NUM_CLASSES:
            counts = counts[:NUM_CLASSES]
        pixel_counts += counts
        
        # 2. 統計出現頻率 (Image Count)
        # np.unique 找出這張圖有哪些類別
        present_classes = np.unique(mask)
        for cls in present_classes:
            if cls < NUM_CLASSES:
                image_counts[cls] += 1
                
    return pixel_counts, image_counts

def plot_charts(pixel_counts, image_counts):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # 圖一：Pixel Distribution (檢查 Imbalance)
    # 取 log 避免大類別把小類別壓扁
    axes[0].bar(CLASS_NAMES, pixel_counts, color='skyblue')
    axes[0].set_title('Pixel Distribution per Class')
    axes[0].set_ylabel('Number of Pixels')
    axes[0].tick_params(axis='x', rotation=45)
    axes[0].set_yscale('log') # 關鍵！使用 Log Scale 才能看清小類別
    
    # 圖二：Class Occurrence (檢查場景覆蓋率)
    axes[1].bar(CLASS_NAMES, image_counts, color='salmon')
    axes[1].set_title('Number of Images Containing Each Class')
    axes[1].set_ylabel('Image Count')
    axes[1].set_ylim(0, 4000) # Max is 4000 images
    axes[1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('dataset_statistics.png')
    print("Chart saved to dataset_statistics.png")
    plt.show()

if __name__ == '__main__':
    if os.path.exists(MASK_DIR):
        p_counts, i_counts = calculate_statistics()
        plot_charts(p_counts, i_counts)
        
        # 印出數據方便你寫報告
        print("\n--- Statistics Summary ---")
        for i in range(NUM_CLASSES):
            print(f"Class {i}: {i_counts[i]} images, {p_counts[i]} pixels")
    else:
        print("Error: Mask directory not found.")