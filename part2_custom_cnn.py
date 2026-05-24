"""
CCSN 雲類別影像分類 - Part 2：Custom Deep CNN（自製 ResBlock 架構）
====================================================================
不使用 torchvision.models.resnet、也不使用任何 pretrained 權重，
完全從零開始（from scratch）自己設計一個含 residual connection 的 CNN。

指定的網路架構：
    Input (224x224x3)
      -> Conv2d(3, 32)   + BatchNorm + ReLU
      -> ResBlock(32)
      -> MaxPool 2x2
      -> Conv2d(32, 64)  + BatchNorm + ReLU
      -> ResBlock(64)
      -> MaxPool 2x2
      -> Conv2d(64, 128) + BatchNorm + ReLU
      -> ResBlock(128)
      -> MaxPool 2x2
      -> GlobalAveragePooling
      -> Dropout
      -> Linear(128, 11)

特徵圖尺寸推演：
    224 -(stem conv, stride=1, padding=1)-> 224
    224 -(ResBlock 不改尺寸)-> 224 -(MaxPool 2x2)-> 112
    112 -(stem conv)-> 112 -(ResBlock)-> 112 -(MaxPool)-> 56
    56  -(stem conv)-> 56  -(ResBlock)-> 56  -(MaxPool)-> 28
    GAP: 28x28x128 -> 1x1x128 -> Flatten -> 128
    Dropout -> Linear(128, 11) -> 11 類 logits

訓練流程、資料準備、評估、畫圖等工具都直接重用 Part 1 的程式。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

# 重用 Part 1 已經寫好的工具，避免重複程式碼
from part1_pretrained import (
    count_parameters,
    evaluate_model,
    get_device,
    plot_confusion_matrix,
    plot_loss_curves,
    plot_val_accuracy,
    prepare_dataloaders,
    train_model,
)


# ---------------------------------------------------------------------------
# 1. 模型建立（Model creation）：自製 ResBlock CNN
# ---------------------------------------------------------------------------
class ResBlock(nn.Module):
    """基本的 Residual Block：兩層 3x3 Conv + BN，配上 identity shortcut。

    設計重點：
      - 輸入和輸出 channel 數相同，所以 shortcut 是 identity，不需要 1x1 conv 調整維度。
      - 每層 conv 用 padding=1 保持 spatial size 不變，pooling 由外部 MaxPool 控制。
      - conv 設 bias=False，因為後面接 BatchNorm 會把 bias 吸收掉，加 bias 是多餘的。
      - 主路徑與 shortcut 相加之後才做最後一次 ReLU（pre-activation 的相反，是經典 ResNet v1 風格）。
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x                              # shortcut：保留輸入
        out = F.relu(self.bn1(self.conv1(x)))     # 第一層：Conv -> BN -> ReLU
        out = self.bn2(self.conv2(out))           # 第二層：Conv -> BN（先不 ReLU）
        out = out + identity                      # 殘差相加（這就是「Residual」的精神）
        return F.relu(out)                        # 加完之後再 ReLU


class CustomResCNN(nn.Module):
    """自製的 ResBlock-based CNN，三個 stage，每個 stage = Conv+BN+ReLU -> ResBlock -> MaxPool。"""

    def __init__(self, num_classes: int = 11, dropout: float = 0.5) -> None:
        super().__init__()

        # ---- Stage 1：3 -> 32 channel ----
        self.stem1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.res1 = ResBlock(32)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)   # 224 -> 112

        # ---- Stage 2：32 -> 64 channel ----
        self.stem2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.res2 = ResBlock(64)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)   # 112 -> 56

        # ---- Stage 3：64 -> 128 channel ----
        self.stem3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.res3 = ResBlock(128)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)   # 56 -> 28

        # ---- Head：GAP -> Dropout -> Linear ----
        # GlobalAveragePooling：把任意 HxW 的 feature map 平均成 1x1，
        # 等同於 AdaptiveAvgPool2d(1)。好處：參數量少、對輸入尺寸有彈性。
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(128, num_classes)

        self._init_weights()

    def _init_weights(self) -> None:
        """權重初始化：He init 給 Conv、常數初始化給 BN，Linear 用 Xavier。

        從零開始訓練的網路，初始化好不好會直接影響收斂速度與穩定性。
        """
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(self.res1(self.stem1(x)))    # Stage 1
        x = self.pool2(self.res2(self.stem2(x)))    # Stage 2
        x = self.pool3(self.res3(self.stem3(x)))    # Stage 3
        x = self.gap(x)                              # (N, 128, 28, 28) -> (N, 128, 1, 1)
        x = torch.flatten(x, 1)                      # (N, 128, 1, 1) -> (N, 128)
        x = self.dropout(x)
        return self.classifier(x)                    # (N, num_classes)


def create_custom_cnn(num_classes: int, dropout: float = 0.5) -> nn.Module:
    """工廠函式：建立自製 ResBlock CNN。"""
    return CustomResCNN(num_classes=num_classes, dropout=dropout)


# ---------------------------------------------------------------------------
# 2. 實驗主流程（Orchestration）
# ---------------------------------------------------------------------------
def run_experiment(
    data_dir: str,
    output_dir: str,
    epochs: int,
    batch_size: int,
    lr: float,
    patience: int,
    image_size: int,
    num_workers: int,
    dropout: float,
) -> Dict:
    """對自製 CNN 跑完整流程：建立資料 -> 建模 -> 訓練 -> 評估 -> 存結果。"""
    model_name = "custom_resnet_cnn"
    print("\n" + "=" * 78)
    print(f"  Experiment: {model_name} (Part 2 - from scratch)")
    print("=" * 78)

    device = get_device()
    print(f"[Device] using {device}")

    out_dir = Path(output_dir) / model_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- 步驟 1：建立 DataLoaders（直接重用 Part 1 的，含 stratified split + augmentation）----
    train_loader, val_loader, test_loader, class_names = prepare_dataloaders(
        data_dir=data_dir,
        batch_size=batch_size,
        image_size=image_size,
        num_workers=num_workers,
    )

    # ---- 步驟 2：建立自製 CNN + 印出架構與參數量 ----
    model = create_custom_cnn(num_classes=len(class_names), dropout=dropout)
    total, trainable = count_parameters(model)
    print(f"\n[Model] {model_name}")
    print(model)
    print(f"[Model] total params: {total:,} | trainable: {trainable:,}")

    # ---- 步驟 3：訓練（含 early stopping、best checkpoint） ----
    # 從零訓練建議用比 fine-tune 稍大的 lr（1e-3 ~ 3e-3），這裡 default 1e-3。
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

    plot_confusion_matrix(
        results["confusion_matrix"], class_names, model_name,
        out_dir / "confusion_matrix.png",
    )

    # ---- 步驟 6：把實驗結果序列化成 json，方便日後寫報告 ----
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
    parser = argparse.ArgumentParser(description="CCSN Part 2 - Custom ResBlock CNN")
    parser.add_argument("--data-dir", default="CCSN_v2", help="資料集根目錄（ImageFolder 結構）")
    parser.add_argument("--output-dir", default="outputs/part2", help="checkpoint / 圖檔 / summary 存放位置")
    parser.add_argument("--epochs", type=int, default=40, help="最大訓練 epoch 數（from scratch 通常要多一點）")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3, help="初始學習率")
    parser.add_argument("--patience", type=int, default=10, help="early stopping 容忍 epoch 數")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.5, help="GAP 後的 dropout 機率")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    Image.MAX_IMAGE_PIXELS = None

    run_experiment(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        patience=args.patience,
        image_size=args.image_size,
        num_workers=args.num_workers,
        dropout=args.dropout,
    )


if __name__ == "__main__":
    main()
