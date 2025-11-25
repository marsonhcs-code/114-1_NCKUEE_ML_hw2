import os
import cv2
from tqdm import tqdm

# --- Config ---
DATA_DIR = './UAV_dataset/train/imgs' # 請確認路徑

def check_sizes():
    widths = set()
    heights = set()
    shapes = set()
    
    files = [f for f in os.listdir(DATA_DIR) if f.endswith('.png')]
    print(f"Checking {len(files)} images...")
    
    for f in tqdm(files):
        path = os.path.join(DATA_DIR, f)
        img = cv2.imread(path)
        if img is not None:
            h, w = img.shape[:2]
            widths.add(w)
            heights.add(h)
            shapes.add((w, h))
            
    print("\n=== Result ===")
    print(f"Unique Widths: {widths}")
    print(f"Unique Heights: {heights}")
    print(f"Unique Shapes (W, H): {shapes}")

if __name__ == '__main__':
    check_sizes()