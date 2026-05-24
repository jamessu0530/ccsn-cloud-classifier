"""
CCSN 雲類別影像分類 - Part 1：Pretrained Models
======================================================
使用 transfer learning（遷移學習）搭配三個預訓練模型：
  - DenseNet121          （CNN）
  - EfficientNet-B0      （CNN）
  - ViT-B/16             （Vision Transformer）
對 CCSN_v2 雲圖資料集做 11 類別分類。

資料夾結構（ImageFolder 格式，每個子資料夾 = 一個類別）：
    CCSN_v2/
        Ac/  As/  Cb/  Cc/  Ci/  Cs/  Ct/  Cu/  Ns/  Sc/  St/

程式主要分為 4 大區塊：
    1. 資料準備（stratified train / val / test 切分 + data augmentation）
    2. 模型建立（DenseNet121、EfficientNet-B0）
    3. 訓練函式（early stopping、best model checkpoint、tqdm 進度條）
    4. 評估函式（test accuracy、confusion matrix、classification report）

裝置自動選擇：mps（Apple Silicon GPU） > cpu，完全不需要 CUDA。
"""

from __future__ import annotations

# ---- 標準函式庫 ----
import argparse                              # 解析命令列參數
import copy                                  # 深拷貝模型 state_dict 用
import json                                  # 把實驗結果存成 json
import os
import random                                # 設定隨機亂數種子
from dataclasses import dataclass, field     # 用 dataclass 收納訓練紀錄
from pathlib import Path
from typing import Dict, List, Tuple

# ---- 第三方套件 ----
import matplotlib.pyplot as plt              # 畫 loss / accuracy 曲線
import numpy as np
import seaborn as sns                        # 畫 confusion matrix 的熱圖
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from sklearn.metrics import (                # 評估指標
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split  # 做 stratified split
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms  # 內建 dataset / 預訓練模型 / 影像前處理
from tqdm import tqdm                        # 訓練進度條

# ---------------------------------------------------------------------------
# 可重現性（reproducibility）& 裝置選擇
# ---------------------------------------------------------------------------
# 固定隨機亂數種子，讓每次執行的結果盡量一致（資料切分、權重初始化、augmentation 都會用到）
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.backends.mps.is_available():
    # Mac GPU（MPS）也要單獨設一次種子
    torch.mps.manual_seed(SEED)


def get_device() -> torch.device:
    """自動挑選運算裝置：Mac 有 MPS 就用 GPU，否則退回 CPU（不使用 CUDA）。"""
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return torch.device("mps")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# 1. 資料準備（Dataset preparation）
# ---------------------------------------------------------------------------
# ImageNet 的 RGB 平均/標準差，因為我們用 ImageNet 預訓練權重，
# 輸入也要用同樣的方式做 normalize，特徵分布才一致。
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_transforms(image_size: int = 224) -> Tuple[transforms.Compose, transforms.Compose]:
    """建立影像前處理 pipeline。

    回傳 (train_transform, eval_transform)：
      - train: 含 data augmentation，增加資料多樣性、降低 overfitting。
      - eval:  只做 resize + normalize，確保驗證/測試結果穩定可比較。
    """
    # 訓練用：放大一點再隨機裁切 + 翻轉 + 旋轉 + 色彩抖動
    train_tf = transforms.Compose(
        [
            transforms.Resize((image_size + 32, image_size + 32)),     # 先放大，留空間給 RandomCrop
            transforms.RandomCrop(image_size),                         # 隨機裁切，增加位置變化
            transforms.RandomHorizontalFlip(p=0.5),                    # 50% 機率水平翻轉（雲圖左右對稱是合理的）
            transforms.RandomRotation(degrees=15),                     # 小角度旋轉 ±15°
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),  # 模擬不同光線
            transforms.ToTensor(),                                     # PIL -> Tensor 並把像素縮放到 [0,1]
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),         # 用 ImageNet 統計值做標準化
        ]
    )
    # 驗證/測試用：不做任何隨機 augmentation
    eval_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return train_tf, eval_tf


def stratified_split_indices(
    targets: List[int],
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = SEED,
) -> Tuple[List[int], List[int], List[int]]:
    """用 stratified（分層抽樣）切分 dataset 的索引為 train / val / test。

    stratified 的意思是：切出來的每一份，各類別的比例都會跟原始資料相同，
    對於我們這種類別不平衡的資料（每類 139~340 張）非常重要。
    """
    indices = np.arange(len(targets))
    targets_arr = np.array(targets)

    # 第一刀：先切出 train，剩下的 (val + test) 之後再切
    train_idx, temp_idx = train_test_split(
        indices,
        test_size=val_ratio + test_ratio,
        stratify=targets_arr,           # 依照 label 做分層
        random_state=seed,
    )
    # 第二刀：把剩下的 (val + test) 依比例再分成 val 和 test
    relative_test = test_ratio / (val_ratio + test_ratio)
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=relative_test,
        stratify=targets_arr[temp_idx],
        random_state=seed,
    )
    return train_idx.tolist(), val_idx.tolist(), test_idx.tolist()


def prepare_dataloaders(
    data_dir: str,
    batch_size: int = 32,
    image_size: int = 224,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    num_workers: int = 2,
) -> Tuple[DataLoader, DataLoader, DataLoader, List[str]]:
    """從 ImageFolder 結構的資料夾建立 train / val / test 三個 DataLoader。"""
    train_tf, eval_tf = build_transforms(image_size)

    # 關鍵技巧：建立「同一份資料」的兩個 ImageFolder 物件，
    # 一個套 train 的 transform、一個套 eval 的 transform，
    # 再用 Subset 各自取出對應的索引；這樣 val/test 就不會被隨機 augmentation 污染。
    train_full = datasets.ImageFolder(data_dir, transform=train_tf)
    eval_full = datasets.ImageFolder(data_dir, transform=eval_tf)

    class_names = train_full.classes
    # 用 stratified split 取得三組互不重疊的索引
    train_idx, val_idx, test_idx = stratified_split_indices(
        train_full.targets, val_ratio=val_ratio, test_ratio=test_ratio
    )

    train_set = Subset(train_full, train_idx)   # train 用有 augmentation 的版本
    val_set = Subset(eval_full, val_idx)        # val 用沒 augmentation 的版本
    test_set = Subset(eval_full, test_idx)      # test 同上

    # MPS（Mac GPU）配 multi-worker DataLoader 時，pin_memory 設 False 比較穩
    common = dict(num_workers=num_workers, pin_memory=False)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, **common)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, **common)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, **common)

    print(f"[Dataset] classes ({len(class_names)}): {class_names}")
    print(
        f"[Dataset] total={len(train_full)}  "
        f"train={len(train_set)}  val={len(val_set)}  test={len(test_set)}"
    )
    return train_loader, val_loader, test_loader, class_names


# ---------------------------------------------------------------------------
# 2. 模型建立（Model creation）
# ---------------------------------------------------------------------------
def create_densenet121(num_classes: int) -> nn.Module:
    """建立 DenseNet121：載入 ImageNet 預訓練權重，並把最後分類層換成 11 類。"""
    weights = models.DenseNet121_Weights.IMAGENET1K_V1   # 指定要用 ImageNet1k 的 V1 權重
    model = models.densenet121(weights=weights)
    # DenseNet 的最後分類層名稱叫 `classifier`，是一層 Linear。
    # 把它換成輸出維度 = num_classes（11）的新 Linear，輸入維度保持原本的 1024。
    in_features = model.classifier.in_features
    model.classifier = nn.Linear(in_features, num_classes)
    return model


def create_efficientnet_b0(num_classes: int) -> nn.Module:
    """建立 EfficientNet-B0：載入 ImageNet 預訓練權重，並把最後分類層換成 11 類。"""
    weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
    model = models.efficientnet_b0(weights=weights)
    # EfficientNet 的 classifier 是一個 Sequential：[Dropout, Linear]，
    # 我們要替換的是 index=1 那層 Linear。
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


def create_vit_b_16(num_classes: int) -> nn.Module:
    """建立 Vision Transformer (ViT-B/16)：載入 ImageNet 預訓練權重，並替換 classifier head。

    ViT-B/16 架構重點：
      - 把 224x224 圖片切成 16x16 的 patch（共 14x14 = 196 個 patch）
      - 每個 patch 攤平 + Linear 投影成 768 維 token
      - 前面加一個可學習的 [CLS] token，總共 197 個 token
      - 加上 positional embedding 後丟進 12 層 Transformer encoder
      - 最後取 [CLS] token 對應的輸出，丟進 classification head 做分類

    torchvision 的 ViT 把最後分類層放在 `model.heads.head`，是一層 Linear，
    輸入維度為 768（hidden_dim）。
    """
    weights = models.ViT_B_16_Weights.IMAGENET1K_V1   # ImageNet1k 預訓練權重
    model = models.vit_b_16(weights=weights)
    in_features = model.heads.head.in_features        # = 768
    model.heads.head = nn.Linear(in_features, num_classes)
    return model


# 名稱對應到工廠函式，方便用字串選擇模型
MODEL_FACTORY = {
    "densenet121": create_densenet121,
    "efficientnet_b0": create_efficientnet_b0,
    "vit_b_16": create_vit_b_16,
}


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """計算模型的總參數量與可訓練參數量（trainable）。"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


# ---------------------------------------------------------------------------
# 3. 訓練函式（Training function）
# ---------------------------------------------------------------------------
@dataclass
class TrainHistory:
    """收納每個 epoch 的訓練紀錄，方便之後畫圖與存檔。"""
    train_loss: List[float] = field(default_factory=list)
    val_loss: List[float] = field(default_factory=list)
    val_acc: List[float] = field(default_factory=list)


@dataclass
class EarlyStopper:
    """Early stopping：當 val_loss 連續 `patience` 個 epoch 沒有改善就停止訓練。"""
    patience: int = 7          # 容忍幾個 epoch 沒改善
    min_delta: float = 1e-4    # 「有改善」的最小差距，避免雜訊
    best_loss: float = float("inf")
    counter: int = 0

    def step(self, current_loss: float) -> bool:
        """傳入當前 epoch 的 val_loss；如果應該停就回傳 True。"""
        if current_loss < self.best_loss - self.min_delta:
            # 有顯著進步：更新最佳紀錄、計數器歸零
            self.best_loss = current_loss
            self.counter = 0
            return False
        # 沒進步：計數器 +1
        self.counter += 1
        return self.counter >= self.patience


def _run_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: optim.Optimizer | None = None,
    desc: str = "",
) -> Tuple[float, float]:
    """跑一個 epoch；有給 optimizer = 訓練模式，沒給 = 驗證模式。

    回傳 (平均 loss, 平均 accuracy)。
    """
    is_train = optimizer is not None
    model.train(is_train)        # train mode 會啟用 dropout / batchnorm 統計更新

    running_loss, running_correct, running_total = 0.0, 0, 0
    pbar = tqdm(loader, desc=desc, leave=False)   # tqdm 進度條

    # 訓練要算梯度、驗證不用；用 context manager 一次切換
    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for images, labels in pbar:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad()             # 清掉上一個 batch 的梯度
            outputs = model(images)               # forward
            loss = criterion(outputs, labels)     # 計算 cross-entropy loss
            if is_train:
                loss.backward()                   # 反向傳播算梯度
                optimizer.step()                  # 用梯度更新權重

            # 累加 loss 與正確數，最後一次算平均（比 per-batch 平均更準）
            running_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)         # 取每張圖預測機率最高的類別
            running_correct += (preds == labels).sum().item()
            running_total += images.size(0)
            # 進度條即時顯示當前累積的 loss / acc
            pbar.set_postfix(
                loss=f"{running_loss / running_total:.4f}",
                acc=f"{running_correct / running_total:.4f}",
            )

    avg_loss = running_loss / running_total
    avg_acc = running_correct / running_total
    return avg_loss, avg_acc


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int = 25,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 7,
    checkpoint_path: str | os.PathLike = "best_model.pt",
) -> Tuple[nn.Module, TrainHistory]:
    """完整訓練流程：含 early stopping、最佳模型儲存、學習率動態調整。"""
    model.to(device)
    criterion = nn.CrossEntropyLoss()                     # 多類別分類用 cross-entropy
    # AdamW 比 Adam 多了 decoupled weight decay，搭配遷移學習效果穩定
    optimizer = optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=weight_decay,
    )
    # 學習率排程器：若 val_loss 連續 3 個 epoch 沒進步，就把 lr 砍一半
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    history = TrainHistory()
    stopper = EarlyStopper(patience=patience)
    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())        # 先暫存一份初始權重

    for epoch in range(1, epochs + 1):
        # === 訓練階段 ===
        train_loss, train_acc = _run_one_epoch(
            model, train_loader, criterion, device,
            optimizer=optimizer, desc=f"Epoch {epoch}/{epochs} [train]",
        )
        # === 驗證階段 ===
        val_loss, val_acc = _run_one_epoch(
            model, val_loader, criterion, device,
            optimizer=None, desc=f"Epoch {epoch}/{epochs} [val]  ",
        )
        scheduler.step(val_loss)                          # 根據 val_loss 調整 lr

        # 把這個 epoch 的數值記下來，之後畫圖用
        history.train_loss.append(train_loss)
        history.val_loss.append(val_loss)
        history.val_acc.append(val_acc)

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | "
            f"lr={optimizer.param_groups[0]['lr']:.2e}"
        )

        # 若這個 epoch 的 val_loss 是目前最低，存下模型權重（best checkpoint）
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            torch.save(best_state, checkpoint_path)
            print(f"  -> best model updated (val_loss={best_val_loss:.4f}) saved to {checkpoint_path}")

        # 檢查是否觸發 early stopping
        if stopper.step(val_loss):
            print(f"  -> early stopping triggered at epoch {epoch} (patience={patience})")
            break

    # 訓練結束後，把模型權重「還原」到 val_loss 最低的那一輪，再回傳
    model.load_state_dict(best_state)
    return model, history


# ---------------------------------------------------------------------------
# 4. 評估函式（Evaluation function）
# ---------------------------------------------------------------------------
@torch.no_grad()        # 整個函式都不算梯度，省記憶體
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    class_names: List[str],
) -> Dict:
    """在指定 loader（通常是 test_loader）上跑推論，回傳 accuracy、confusion matrix、報表。"""
    model.eval().to(device)                       # eval mode：關閉 dropout、固定 batchnorm
    all_preds, all_labels = [], []
    for images, labels in tqdm(loader, desc="Test eval", leave=False):
        images = images.to(device)
        outputs = model(images)
        preds = outputs.argmax(dim=1).cpu().numpy()   # 取每張圖預測類別
        all_preds.append(preds)
        all_labels.append(labels.numpy())

    # 把每個 batch 的結果接起來，變成一整個大陣列
    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)

    acc = accuracy_score(y_true, y_pred)
    # confusion matrix：列=真實類別，行=預測類別
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    # classification report：每個類別的 precision / recall / f1 / support
    report = classification_report(
        y_true, y_pred, target_names=class_names, digits=4, zero_division=0
    )
    return {
        "accuracy": acc,
        "confusion_matrix": cm,
        "classification_report": report,
        "y_true": y_true,
        "y_pred": y_pred,
    }


# ---------------------------------------------------------------------------
# 畫圖工具（Plotting helpers）
# ---------------------------------------------------------------------------
def plot_loss_curves(history: TrainHistory, model_name: str, out_path: str) -> None:
    """畫 training loss 與 validation loss 隨 epoch 變化的曲線。"""
    epochs = range(1, len(history.train_loss) + 1)
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history.train_loss, marker="o", label="Train loss")
    plt.plot(epochs, history.val_loss, marker="s", label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"{model_name} - Training / Validation Loss")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[Plot] loss curve saved -> {out_path}")


def plot_val_accuracy(history: TrainHistory, model_name: str, out_path: str) -> None:
    """畫 validation accuracy 曲線。"""
    epochs = range(1, len(history.val_acc) + 1)
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history.val_acc, marker="o", color="green", label="Validation accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title(f"{model_name} - Validation Accuracy")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[Plot] val accuracy saved -> {out_path}")


def plot_confusion_matrix(cm: np.ndarray, class_names: List[str], model_name: str, out_path: str) -> None:
    """把 confusion matrix 畫成熱圖。對角線越深 = 該類別預測越準確。"""
    plt.figure(figsize=(9, 7))
    sns.heatmap(
        cm,
        annot=True,                       # 在每格標數字
        fmt="d",                          # 整數格式
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True,
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(f"{model_name} - Confusion Matrix")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[Plot] confusion matrix saved -> {out_path}")


# ---------------------------------------------------------------------------
# 實驗主流程（Orchestration）
# ---------------------------------------------------------------------------
def run_experiment(
    model_name: str,
    data_dir: str,
    output_dir: str,
    epochs: int,
    batch_size: int,
    lr: float,
    patience: int,
    image_size: int,
    num_workers: int,
) -> Dict:
    """對單一模型跑完整流程：建立資料 -> 建模 -> 訓練 -> 評估 -> 存結果。"""
    print("\n" + "=" * 78)
    print(f"  Experiment: {model_name}")
    print("=" * 78)

    device = get_device()
    print(f"[Device] using {device}")

    # 每個模型有自己的輸出資料夾（checkpoints、圖檔、summary 都會放這）
    out_dir = Path(output_dir) / model_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- 步驟 1：建立 DataLoaders ----
    train_loader, val_loader, test_loader, class_names = prepare_dataloaders(
        data_dir=data_dir,
        batch_size=batch_size,
        image_size=image_size,
        num_workers=num_workers,
    )

    # ---- 步驟 2：建立模型 + 印出架構與參數量 ----
    model = MODEL_FACTORY[model_name](num_classes=len(class_names))
    total, trainable = count_parameters(model)
    print(f"\n[Model] {model_name}")
    print(model)                         # 印出完整 model architecture
    print(f"[Model] total params: {total:,} | trainable: {trainable:,}")

    # ---- 步驟 3：訓練（含 early stopping、best checkpoint） ----
    model, history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=epochs,
        lr=lr,
        patience=patience,
        checkpoint_path=out_dir / "best_model.pt",
    )

    # ---- 步驟 4：畫 loss / accuracy 曲線 ----
    plot_loss_curves(history, model_name, out_dir / "loss_curve.png")
    plot_val_accuracy(history, model_name, out_dir / "val_accuracy.png")

    # ---- 步驟 5：在 test set 上做最終評估 ----
    results = evaluate_model(model, test_loader, device, class_names)
    print(f"\n[Test] {model_name} accuracy = {results['accuracy']:.4f}")
    print("[Test] classification report:")
    print(results["classification_report"])

    # 畫 confusion matrix
    plot_confusion_matrix(
        results["confusion_matrix"], class_names, model_name,
        out_dir / "confusion_matrix.png",
    )

    # ---- 步驟 6：把整個實驗結果序列化成 json，方便日後查閱 / 寫報告 ----
    summary = {
        "model": model_name,
        "test_accuracy": float(results["accuracy"]),
        "best_val_loss": float(min(history.val_loss)),
        "best_val_acc": float(max(history.val_acc)),
        "epochs_run": len(history.train_loss),
        "classification_report": results["classification_report"],
        "confusion_matrix": results["confusion_matrix"].tolist(),
        "class_names": class_names,
        "history": {
            "train_loss": history.train_loss,
            "val_loss": history.val_loss,
            "val_acc": history.val_acc,
        },
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[Save] summary -> {out_dir / 'summary.json'}")
    return summary


def parse_args() -> argparse.Namespace:
    """解析命令列參數，方便不改程式就能調整實驗設定。"""
    parser = argparse.ArgumentParser(description="CCSN Part 1 - Pretrained models")
    parser.add_argument("--data-dir", default="CCSN_v2", help="資料集根目錄（ImageFolder 結構）")
    parser.add_argument("--output-dir", default="outputs/part1", help="checkpoint / 圖檔 / summary 存放位置")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["densenet121", "efficientnet_b0", "vit_b_16"],
        choices=list(MODEL_FACTORY.keys()),
        help="要跑的模型清單（可一次指定多個）",
    )
    parser.add_argument("--epochs", type=int, default=25, help="最大訓練 epoch 數")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3, help="初始學習率")
    parser.add_argument("--patience", type=int, default=7, help="early stopping 容忍 epoch 數")
    parser.add_argument("--image-size", type=int, default=224, help="輸入影像邊長")
    parser.add_argument("--num-workers", type=int, default=2, help="DataLoader 工作執行緒數")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    # 部分 CCSN 圖檔解析度很大，避免 PIL 警告/錯誤
    Image.MAX_IMAGE_PIXELS = None

    # 對每個指定的模型跑一次完整實驗，收集 summary
    all_summaries = []
    for model_name in args.models:
        summary = run_experiment(
            model_name=model_name,
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            patience=args.patience,
            image_size=args.image_size,
            num_workers=args.num_workers,
        )
        all_summaries.append(summary)

    # 最後印出兩個模型的對照表，方便比較
    print("\n" + "=" * 78)
    print("  Final comparison")
    print("=" * 78)
    print(f"{'Model':<20} {'Test Acc':>10} {'Best Val Loss':>16} {'Best Val Acc':>14} {'Epochs':>8}")
    for s in all_summaries:
        print(
            f"{s['model']:<20} {s['test_accuracy']:>10.4f} "
            f"{s['best_val_loss']:>16.4f} {s['best_val_acc']:>14.4f} {s['epochs_run']:>8d}"
        )


if __name__ == "__main__":
    main()
