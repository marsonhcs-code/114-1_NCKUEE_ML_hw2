# 114-1_NCKUEE_ML_hw2 — UAV Semantic Segmentation
https://www.kaggle.com/competitions/2025-ncku-ee-ml-16-classes-segmentation

簡介
----
本專案使用 U-Net（ResNet Backbone）進行無人機航拍影像的語意分割，輸出以 Run-Length Encoding (RLE) 編碼的類別遮罩以供 CSV 提交。

目錄快覽
---------
- `train.py`                 : 訓練入口（編輯檔頂部 CONFIG）。
- `inference/`
  - `inference.py`           : 簡易推論範例。
  - `inference_final.py`     : 最終推論（回復原始尺寸並 RLE）。
  - `inference_tta.py`       : 含 TTA 的推論。
  - `inference_ensemble.py`  : 多模型融合範例。
- `submit_sample.py`         : RLE 編碼與 CSV 範例。
- `data_preprocess/`         : 資料檢查與視覺化工具。
- `results/`                 : 輸出 submission CSVs。
- `checkpoints/`             : 模型權重（執行時產生）。
- `requirements.txt`         : 相依套件。

快速開始
--------
1. 建立環境
   - 建議 Python 3.12（專案中使用 3.12.7）。
   - 建立虛擬環境並安裝套件：
     ```
     python -m venv venv
     source venv/bin/activate
     pip install -r requirements.txt
     ```

2. 放置資料
   - 訓練與測試資料路徑預期：
     ```
     UAV_dataset/train/imgs
     UAV_dataset/train/masks
     UAV_dataset/test/imgs
     ```

3. 訓練
   - 編輯 `train.py` 頂端的 CONFIG（路徑、IMG_SIZE、BATCH_SIZE、CLASSES、DEVICE）。
   - 執行：
     ```
     python train.py
     ```
   - 最佳模型會依程式邏輯儲存（例如 `best_model.pth`）。

4. 推論
   - 選擇 `inference/` 中的腳本，設定 `MODEL_PATH` 或 checkpoint。
   - 範例（TTA）：
     ```
     python inference/inference_tta.py
     ```
   - 輸出 CSV 存於 `./results/`。

5. 前處理 / EDA
   - 檢查影像尺寸：`data_preprocess/check_size.py`
   - 計算 dataset 統計：`data_preprocess/calculate_stats.py`
   - 視覺化：`data_preprocess/visualize_data.py`

注意事項
--------
- 訓練與推論需保持相同的 encoder/backbone 與類別數設定。
- 推論時若影像尺寸不一，會將預測 resize 回原始尺寸（使用 nearest-neighbor 保留類別標籤）。
- TTA 透過翻轉與 softmax 平均降低雜訊，ensemble 則合併多模型預測。
- RLE 編碼實作位於 `submit_sample.py` 與各推論腳本中，請確保一致性。

重要檔案快速連結
------------------
- 訓練：`train.py`
- 推論：`inference/inference.py`, `inference/inference_final.py`, `inference/inference_tta.py`, `inference/inference_ensemble.py`
- 前處理：`data_preprocess/*`
- 相依：`requirements.txt`

小提示
------
- 本地先用小資料集或偽測試集確認流程正確，再跑完整推論。
- 若遇 GPU 設定問題，確認 `DEVICE` 與 CUDA 驅動相容性。