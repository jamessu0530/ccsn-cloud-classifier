# CCSN Cloud Classifier

PyTorch 實作的 **CCSN 雲類別影像分類** 作業專案，對 11 類雲型（Ac, As, Cb, Cc, Ci, Cs, Ct, Cu, Ns, Sc, St）進行深度學習分類。

## 專案結構

```
.
├── part1_pretrained.py      # Part 1：Pretrained Models（DenseNet121 / EfficientNet-B0 / ViT-B/16）
├── part2_custom_cnn.py      # Part 2：自製 ResBlock CNN（from scratch）
├── requirements.txt         # Python 套件依賴
├── REPORT.md                # 完整實驗報告（含所有數據與分析）
├── CCSN_v2/                 # 資料集（需自行放置，見下方說明）
└── outputs/                 # 訓練輸出（執行後自動產生）
    ├── part1/
    │   ├── densenet121/
    │   ├── efficientnet_b0/
    │   └── vit_b_16/
    └── part2/
        └── custom_resnet_cnn/
```

## 環境需求

- Python 3.10+
- macOS（支援 MPS）或 Linux / Windows（CPU）
- PyTorch 2.1+

## 安裝

```bash
# 建立虛擬環境（建議）
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 安裝依賴
pip install -r requirements.txt
```

## 資料集

將 CCSN_v2 資料集放在專案根目錄，結構如下（ImageFolder 格式）：

```
CCSN_v2/
    Ac/  As/  Cb/  Cc/  Ci/  Cs/  Ct/  Cu/  Ns/  Sc/  St/
```

資料切分：Stratified Split → Train 70% / Val 15% / Test 15%

## 執行方式

### Part 1 — Pretrained Models（Transfer Learning）

```bash
# 一次跑三個模型
python part1_pretrained.py

# 只跑指定模型
python part1_pretrained.py --models densenet121
python part1_pretrained.py --models efficientnet_b0
python part1_pretrained.py --models vit_b_16

# 調整超參數
python part1_pretrained.py --epochs 25 --batch-size 32 --lr 1e-3
```

| 模型 | 類型 | 預訓練權重 | 參數量 |
|------|------|-----------|--------|
| DenseNet121 | CNN | ImageNet1K | ~7M |
| EfficientNet-B0 | CNN | ImageNet1K | ~5M |
| ViT-B/16 | Transformer | ImageNet1K | ~86M |

### Part 2 — Custom ResBlock CNN（From Scratch）

```bash
python part2_custom_cnn.py

# 調整超參數
python part2_custom_cnn.py --epochs 40 --batch-size 32 --lr 1e-3 --dropout 0.5
```

自製 CNN 架構：Conv → ResBlock → MaxPool × 3 stages → GAP → Dropout → Linear(128, 11)

## 實驗結果

| 模型 | Test Accuracy | 類型 |
|------|:-------------:|------|
| **DenseNet121** | **44.50%** | Pretrained |
| **EfficientNet-B0** | **43.98%** | Pretrained |
| Custom ResCNN | 38.48% | From Scratch |
| ViT-B/16 | 28.80% | Pretrained |

> 詳細數據、per-class 分析、confusion matrix 請見 [REPORT.md](REPORT.md)

## 輸出檔案

每次訓練會在 `outputs/` 下產生：

- `best_model.pt` — validation loss 最低的模型權重
- `loss_curve.png` — training / validation loss 曲線
- `val_accuracy.png` — validation accuracy 曲線
- `confusion_matrix.png` — 混淆矩陣熱圖
- `summary.json` — 完整實驗結果（accuracy、classification report、history）

## 功能特色

- Transfer learning（ImageNet 預訓練權重）
- Stratified train / val / test split
- Data augmentation（RandomCrop、Flip、Rotation、ColorJitter）
- Early stopping + best model checkpoint
- ReduceLROnPlateau 學習率調整
- tqdm 訓練進度條
- 自動選擇 device（MPS / CPU，不需 CUDA）
- Confusion matrix + classification report

## Device

程式會自動選擇運算裝置：

```python
mps  # Apple Silicon GPU（若可用）
cpu  # 否則使用 CPU
```

若 MPS 遇到不支援的 op，可加上：

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 python part1_pretrained.py
```

## License

本專案為課程作業用途。CCSN 資料集請遵循原始資料集的授權規範。
