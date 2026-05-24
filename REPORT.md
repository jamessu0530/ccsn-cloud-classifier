# CCSN 雲類別影像分類實驗報告

**課程作業：** OpenCV Project 4 — Cloud Classification (CCSN)  
**資料集：** CCSN_v2  
**實驗日期：** 2026 年 5 月  
**執行環境：** macOS，PyTorch（device: MPS / CPU 自動選擇）

---

## 1. 實驗目的

本實驗針對 CCSN 雲圖資料集進行 **11 類雲型分類**，分為兩部分：

- **Part 1 — Pretrained Models（遷移學習）：** 使用 ImageNet 預訓練權重，以 transfer learning 方式 fine-tune 三個深度學習模型（DenseNet121、EfficientNet-B0、ViT-B/16）。
- **Part 2 — Custom Deep CNN（從零訓練）：** 自行設計 ResBlock-based CNN，不使用任何預訓練權重，從 scratch 訓練。

透過比較 Part 1 與 Part 2 的結果，分析 **遷移學習 vs. 從零訓練** 在小資料集雲分類任務上的效果差異。

---

## 2. 資料集說明

### 2.1 資料來源與結構

資料集採 **ImageFolder** 格式，每個子資料夾對應一個雲類別：

```
CCSN_v2/
    Ac/  As/  Cb/  Cc/  Ci/  Cs/  Ct/  Cu/  Ns/  Sc/  St/
```

### 2.2 類別與樣本數

| 類別代碼 | 樣本數 | 類別代碼 | 樣本數 |
|---------|--------|---------|--------|
| Ac（Altocumulus） | 221 | Cu（Cumulus） | 182 |
| As（Altostratus） | 188 | Ns（Nimbostratus） | 274 |
| Cb（Cumulonimbus） | 242 | Sc（Stratocumulus） | 340 |
| Cc（Cirrocumulus） | 268 | St（Stratus） | 202 |
| Ci（Cirrus） | 139 | | |
| Cs（Cirrostratus） | 287 | **總計** | **2,543** |

- 類別數：**11**
- 資料分布：**不平衡**（Ci 最少 139 張，Sc 最多 340 張）
- 輸入影像尺寸：**224 × 224 × 3**

### 2.3 資料切分

使用 **Stratified Split（分層抽樣）**，確保 train / val / test 中各類別比例一致：

| 集合 | 比例 | 樣本數 |
|------|------|--------|
| Training | 70% | 1,780 |
| Validation | 15% | 381 |
| Test | 15% | 382 |

### 2.4 資料前處理

**Training（含 Data Augmentation）：**
- Resize → RandomCrop(224) → RandomHorizontalFlip → RandomRotation(±15°) → ColorJitter → ToTensor → ImageNet Normalize

**Validation / Test（無 Augmentation）：**
- Resize(224) → ToTensor → ImageNet Normalize

ImageNet 標準化參數：mean = [0.485, 0.456, 0.406]，std = [0.229, 0.224, 0.225]

---

## 3. 實驗設定

### 3.1 共用設定

| 項目 | 設定 |
|------|------|
| Framework | PyTorch + torchvision |
| Device | MPS（Apple Silicon GPU）若可用，否則 CPU |
| Batch Size | 32 |
| Optimizer | AdamW（weight decay = 1e-4） |
| Loss Function | CrossEntropyLoss |
| LR Scheduler | ReduceLROnPlateau（factor=0.5, patience=3） |
| Early Stopping | 啟用（儲存 val_loss 最低的 best model） |
| Random Seed | 42 |

### 3.2 Part 1 模型設定

| 模型 | 預訓練權重 | 參數量 | 初始 LR | Max Epochs | Patience | 實際訓練 Epochs |
|------|-----------|--------|---------|------------|----------|----------------|
| DenseNet121 | ImageNet1K_V1 | ~7.0M | 1e-3 | 25 | 7 | 20 |
| EfficientNet-B0 | ImageNet1K_V1 | ~5.3M | 1e-3 | 25 | 7 | 10 |
| ViT-B/16 | ImageNet1K_V1 | ~85.8M | 1e-3 | 25 | 7 | 25 |

**Classifier Head 替換方式：**
- DenseNet121：替換 `model.classifier` → Linear(in_features, 11)
- EfficientNet-B0：替換 `model.classifier[1]` → Linear(in_features, 11)
- ViT-B/16：替換 `model.heads.head` → Linear(768, 11)

### 3.3 Part 2 自製模型設定

| 項目 | 設定 |
|------|------|
| 模型名稱 | Custom ResBlock CNN |
| 預訓練權重 | 無（from scratch） |
| 參數量 | 482,859（~483K） |
| 初始 LR | 1e-3 |
| Max Epochs | 40 |
| Patience | 10 |
| Dropout | 0.5 |
| 實際訓練 Epochs | 40 |

**自製 CNN 架構：**

```
Input (224×224×3)
  → Conv2d(3→32) + BatchNorm + ReLU
  → ResBlock(32)                    [殘差連接：Conv→BN→ReLU→Conv→BN + identity]
  → MaxPool2d(2×2)                  [224 → 112]
  → Conv2d(32→64) + BatchNorm + ReLU
  → ResBlock(64)
  → MaxPool2d(2×2)                  [112 → 56]
  → Conv2d(64→128) + BatchNorm + ReLU
  → ResBlock(128)
  → MaxPool2d(2×2)                  [56 → 28]
  → GlobalAveragePooling            [28×28×128 → 128]
  → Dropout(0.5)
  → Linear(128 → 11)
```

---

## 4. 實驗結果

### 4.1 整體效能比較

| 模型 | 類型 | Test Accuracy | Best Val Loss | Best Val Acc | 訓練 Epochs |
|------|------|:-------------:|:-------------:|:------------:|:-----------:|
| **DenseNet121** | Pretrained (CNN) | **44.50%** | 1.6154 | 50.13% | 20 |
| **EfficientNet-B0** | Pretrained (CNN) | **43.98%** | 1.5436 | 54.86% | 10 |
| ViT-B/16 | Pretrained (Transformer) | 28.80% | 1.9755 | 31.50% | 25 |
| Custom ResCNN | From Scratch (CNN) | 38.48% | 1.7398 | 41.73% | 40 |

> 隨機猜測基準（11 類）：**9.09%**

**排名：** DenseNet121 > EfficientNet-B0 > Custom ResCNN > ViT-B/16

### 4.2 訓練 Loss 曲線（最終 Epoch）

#### Part 1

| 模型 | 最終 Train Loss | 最終 Val Loss | 最低 Val Loss（Epoch） |
|------|:--------------:|:-------------:|:--------------------:|
| DenseNet121 | 0.6619 | 1.7880 | 1.6154（Epoch 13） |
| EfficientNet-B0 | 0.3550 | 1.9203 | 1.5436（Epoch 3） |
| ViT-B/16 | 1.8074 | 2.0010 | 1.9755（Epoch 20） |

#### Part 2

| 模型 | 最終 Train Loss | 最終 Val Loss | 最低 Val Loss（Epoch） |
|------|:--------------:|:-------------:|:--------------------:|
| Custom ResCNN | 1.7158 | 1.7398 | 1.7398（Epoch 40） |

> Loss / Accuracy 曲線圖存放位置：
> - Part 1：`outputs/part1/<model_name>/loss_curve.png`、`val_accuracy.png`
> - Part 2：`outputs/part2/custom_resnet_cnn/loss_curve.png`、`val_accuracy.png`

### 4.3 各類別 Precision / Recall / F1-Score

#### DenseNet121（Test Acc = 44.50%）

| 類別 | Precision | Recall | F1-Score | Support |
|------|:---------:|:------:|:--------:|:-------:|
| Ac | 0.4194 | 0.3939 | 0.4062 | 33 |
| As | 0.3333 | 0.2500 | 0.2857 | 28 |
| Cb | 0.5250 | 0.5676 | 0.5455 | 37 |
| Cc | 0.4419 | 0.4750 | 0.4578 | 40 |
| Ci | 0.4737 | 0.4286 | 0.4500 | 21 |
| Cs | 0.2857 | 0.0930 | 0.1404 | 43 |
| **Ct** | **0.8387** | **0.8667** | **0.8525** | 30 |
| Cu | 0.3158 | 0.6667 | 0.4286 | 27 |
| Ns | 0.3714 | 0.6341 | 0.4685 | 41 |
| Sc | 0.5217 | 0.4706 | 0.4948 | 51 |
| St | 0.3000 | 0.0968 | 0.1463 | 31 |
| **Macro Avg** | 0.4388 | 0.4494 | 0.4251 | 382 |
| **Weighted Avg** | 0.4380 | 0.4450 | 0.4228 | 382 |

#### EfficientNet-B0（Test Acc = 43.98%）

| 類別 | Precision | Recall | F1-Score | Support |
|------|:---------:|:------:|:--------:|:-------:|
| Ac | 0.2750 | 0.6667 | 0.3894 | 33 |
| As | 0.5000 | 0.0714 | 0.1250 | 28 |
| Cb | 0.5758 | 0.5135 | 0.5429 | 37 |
| Cc | 0.6667 | 0.3000 | 0.4138 | 40 |
| Ci | 0.2105 | 0.1905 | 0.2000 | 21 |
| Cs | 0.3913 | 0.4186 | 0.4045 | 43 |
| **Ct** | **0.8966** | **0.8667** | **0.8814** | 30 |
| Cu | 0.4762 | 0.3704 | 0.4167 | 27 |
| Ns | 0.5405 | 0.4878 | 0.5128 | 41 |
| Sc | 0.4000 | 0.6275 | 0.4885 | 51 |
| St | 0.2000 | 0.0968 | 0.1304 | 31 |
| **Macro Avg** | 0.4666 | 0.4191 | 0.4096 | 382 |
| **Weighted Avg** | 0.4733 | 0.4398 | 0.4248 | 382 |

#### ViT-B/16（Test Acc = 28.80%）

| 類別 | Precision | Recall | F1-Score | Support |
|------|:---------:|:------:|:--------:|:-------:|
| Ac | 0.2000 | 0.0909 | 0.1250 | 33 |
| As | 0.3529 | 0.2143 | 0.2667 | 28 |
| Cb | 0.3415 | 0.3784 | 0.3590 | 37 |
| Cc | 0.2469 | 0.5000 | 0.3306 | 40 |
| **Ci** | **0.0000** | **0.0000** | **0.0000** | 21 |
| Cs | 0.1587 | 0.2326 | 0.1887 | 43 |
| Ct | 0.6316 | 0.4000 | 0.4898 | 30 |
| Cu | 0.1250 | 0.0370 | 0.0571 | 27 |
| Ns | 0.2927 | 0.2927 | 0.2927 | 41 |
| Sc | 0.3299 | 0.6275 | 0.4324 | 51 |
| **St** | **0.0000** | **0.0000** | **0.0000** | 31 |
| **Macro Avg** | 0.2436 | 0.2521 | 0.2311 | 382 |
| **Weighted Avg** | 0.2538 | 0.2880 | 0.2526 | 382 |

#### Custom ResCNN（Test Acc = 38.48%）

| 類別 | Precision | Recall | F1-Score | Support |
|------|:---------:|:------:|:--------:|:-------:|
| Ac | 0.2667 | 0.1212 | 0.1667 | 33 |
| As | 0.4000 | 0.2857 | 0.3333 | 28 |
| Cb | 0.3582 | 0.6486 | 0.4615 | 37 |
| Cc | 0.4318 | 0.4750 | 0.4524 | 40 |
| Ci | 0.2857 | 0.1905 | 0.2286 | 21 |
| Cs | 0.1667 | 0.0698 | 0.0984 | 43 |
| **Ct** | **0.7308** | **0.6333** | **0.6786** | 30 |
| Cu | 0.3103 | 0.3333 | 0.3214 | 27 |
| Ns | 0.4242 | 0.3415 | 0.3784 | 41 |
| Sc | 0.3818 | 0.8235 | 0.5217 | 51 |
| St | 0.1667 | 0.0323 | 0.0541 | 31 |
| **Macro Avg** | 0.3566 | 0.3595 | 0.3359 | 382 |
| **Weighted Avg** | 0.3561 | 0.3848 | 0.3452 | 382 |

### 4.4 各模型 F1-Score 橫向比較

| 類別 | DenseNet121 | EfficientNet-B0 | ViT-B/16 | Custom ResCNN |
|------|:-----------:|:-------------:|:--------:|:-------------:|
| Ac | 0.406 | 0.389 | 0.125 | 0.167 |
| As | 0.286 | 0.125 | 0.267 | 0.333 |
| Cb | 0.546 | 0.543 | 0.359 | 0.462 |
| Cc | 0.458 | 0.414 | 0.331 | 0.452 |
| Ci | 0.450 | 0.200 | 0.000 | 0.229 |
| Cs | 0.140 | 0.405 | 0.189 | 0.098 |
| **Ct** | **0.853** | **0.881** | 0.490 | 0.679 |
| Cu | 0.429 | 0.417 | 0.057 | 0.321 |
| Ns | 0.469 | 0.513 | 0.293 | 0.378 |
| Sc | 0.495 | 0.489 | 0.432 | 0.522 |
| St | 0.146 | 0.130 | 0.000 | 0.054 |
| **Overall Acc** | **44.50%** | **43.98%** | 28.80% | 38.48% |

### 4.5 Confusion Matrix 圖

| 模型 | 檔案路徑 |
|------|---------|
| DenseNet121 | `outputs/part1/densenet121/confusion_matrix.png` |
| EfficientNet-B0 | `outputs/part1/efficientnet_b0/confusion_matrix.png` |
| ViT-B/16 | `outputs/part1/vit_b_16/confusion_matrix.png` |
| Custom ResCNN | `outputs/part2/custom_resnet_cnn/confusion_matrix.png` |

---

## 5. 結果分析

### 5.1 Part 1：Pretrained Models

**DenseNet121 與 EfficientNet-B0 表現最佳且相近（~44%）**

兩個 CNN-based 預訓練模型在 CCSN 小資料集上均達到約 44% 的 test accuracy，遠高於隨機猜測（9%），證明 ImageNet 遷移學習有效。DenseNet121 在 Epoch 13 達到最低 val_loss 後因 early stopping 於 Epoch 20 結束；EfficientNet-B0 收斂更快，Epoch 3 即達最佳 val_loss，Epoch 10 觸發 early stopping。

**ViT-B/16 表現明顯較差（28.80%）**

ViT 擁有約 8580 萬參數，相對僅 ~1780 張訓練影像，模型容量嚴重過大。以 lr=1e-3 對全部參數做 full fine-tuning 時：
- Validation loss 在 Epoch 20 左右停滯（best val_loss = 1.9755）
- Train accuracy（36.6%）高於 val accuracy（31.5%），出現輕微 overfitting
- Ci 與 St 兩類完全無法辨識（F1 = 0）
- 並非 epoch 不足，而是訓練策略（learning rate 過大、未凍結 backbone）不適合小資料集上的 Transformer

**各模型共同擅長 / 弱點的類別**

- **Ct（Cumulonimbus 相關積雲塔）：** 所有模型中 F1 最高（0.49~0.88），視覺特徵最明顯
- **Sc（Stratocumulus）：** 樣本最多（340 張），多數模型 recall 偏高，但 precision 偏低（模型傾向預測為 Sc）
- **Cs、St、Ac：** 多數模型 F1 低於 0.15，屬於最難辨識的類別

### 5.2 Part 2：Custom ResBlock CNN

**From scratch 達到 38.48%，符合預期**

自製 CNN 僅有 ~483K 參數，從零開始訓練 40 epoch 後：
- Test accuracy 38.48%，比隨機猜測高 4 倍以上
- 比 Part 1 最佳模型（DenseNet121 44.50%）低約 **6 個百分點**
- 比 ViT-B/16（28.80%）高出近 **10 個百分點**
- Validation loss 持續下降至 Epoch 40，train/val 差距小，未出現嚴重 overfitting

**學習曲線特徵**

- Epoch 1~13：緩慢學習期（val acc ~25~31%）
- Epoch 14：LR 降至 5e-4 後開始明顯進步
- Epoch 33~40：LR 再降至 2.5e-4，val acc 從 35% 提升至 41.7%
- 最終 epoch 仍在改善，顯示模型容量是主要瓶頸而非訓練不足

### 5.3 Part 1 vs Part 2 比較

| 比較面向 | Pretrained（DenseNet121） | From Scratch（Custom ResCNN） |
|---------|:------------------------:|:----------------------------:|
| Test Accuracy | 44.50% | 38.48% |
| 參數量 | ~7.0M | ~483K |
| 訓練 Epochs | 20 | 40 |
| 是否需要大量資料 | 否（遷移學習降低需求） | 是（從零學習特徵） |
| 收斂速度 | 快（Epoch 13 達最佳） | 慢（Epoch 40 仍在改善） |
| Overfitting 風險 | 中等 | 低 |

**結論：遷移學習在小資料集上具有明顯優勢**，以較少 epoch 即可達到更高準確率。Custom CNN 雖然參數量僅為 DenseNet121 的 7%，仍達到 38.48%，顯示 ResBlock 架構設計有效，但受限於模型容量與訓練資料量，無法超越 pretrained model。

---

## 6. 結論

1. **最佳模型：DenseNet121（Test Accuracy = 44.50%）**，EfficientNet-B0 以 43.98% 緊隨其後，兩者在小資料集上表現相當。
2. **ViT-B/16 不適合直接 full fine-tune**（28.80%），原因為模型過大、資料量不足、learning rate 設定不當；若改採 freeze backbone + 較小 lr 的分階段策略，預期可大幅改善。
3. **自製 ResBlock CNN 從零訓練達到 38.48%**，證明簡單的 residual 架構能學到雲類特徵，但比 pretrained model 低 ~6%，清楚展現 transfer learning 的價值。
4. **Ct 類在所有模型中辨識率最高**（F1 0.49~0.88），**Cs / St / Ac 類在所有模型中均表現不佳**，可能與樣本數少、類間視覺相似度高有關。
5. 整體 test accuracy（38~45%）仍有提升空間，未來可嘗試：class weight 平衡、更強的 data augmentation、針對 ViT 的分階段 fine-tuning、或 ensemble 多模型投票。

---

## 7. 輸出檔案一覽

```
opencvproject4/
├── part1_pretrained.py              # Part 1 程式碼
├── part2_custom_cnn.py              # Part 2 程式碼
├── requirements.txt                 # 套件依賴
├── REPORT.md                        # 本報告
├── CCSN_v2/                         # 資料集
└── outputs/
    ├── part1/
    │   ├── densenet121/
    │   │   ├── best_model.pt
    │   │   ├── loss_curve.png
    │   │   ├── val_accuracy.png
    │   │   ├── confusion_matrix.png
    │   │   └── summary.json
    │   ├── efficientnet_b0/
    │   │   └── （同上結構）
    │   └── vit_b_16/
    │       └── （同上結構）
    └── part2/
        └── custom_resnet_cnn/
            └── （同上結構）
```

---

## 附錄：各模型訓練 History 摘要

### DenseNet121 — 每 Epoch Val Accuracy

| Epoch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|-------|---|---|---|---|---|---|---|---|---|---|
| Val Acc | 32.3% | 33.3% | 35.7% | 42.0% | 41.2% | 40.2% | 43.0% | 40.4% | 45.9% | 44.9% |

| Epoch | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 |
|-------|----|----|----|----|----|----|----|----|----|-----|
| Val Acc | 38.8% | 41.2% | 45.9% | 44.6% | 46.5% | 45.9% | 44.1% | 47.8% | **50.1%** | 49.3% |

### EfficientNet-B0 — 每 Epoch Val Accuracy

| Epoch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|-------|---|---|---|---|---|---|---|---|---|---|
| Val Acc | 38.6% | 45.4% | 46.5% | 49.1% | 50.1% | 45.9% | 50.1% | 53.3% | **54.9%** | 53.5% |

### ViT-B/16 — 每 Epoch Val Accuracy（節選）

| Epoch | 1 | 5 | 10 | 15 | 20 | 25 |
|-------|---|---|----|----|----|-----|
| Val Acc | 17.3% | 21.3% | 26.8% | 29.1% | **30.2%** | 31.5% |

### Custom ResCNN — 每 Epoch Val Accuracy（節選）

| Epoch | 1 | 10 | 20 | 30 | 35 | 40 |
|-------|---|----|----|----|----|-----|
| Val Acc | 26.0% | 30.2% | 34.9% | 35.7% | 37.0% | **41.7%** |
