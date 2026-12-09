"""NEU-DET veri seti üzerinde iki aşamalı MobileNetV2 transfer öğrenme eğitimi."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from mobilenet_model_utils import (
    DEFAULT_CHECKPOINT_PATH,
    PROJECT_ROOT,
    build_mobilenet_v2,
    get_transforms,
    resolve_device,
)

SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
OUTPUTS_DIR = PROJECT_ROOT / "outputs_mobilenet"
HISTORY_PATH = OUTPUTS_DIR / "training_history.json"
CURVES_PATH = OUTPUTS_DIR / "training_curves.png"

SEED = 42
BATCH_SIZE = 32
STAGE1_EPOCHS = 5
STAGE2_EPOCHS = 8


def set_seed(seed: int = SEED) -> None:
    """Tekrarlanabilir sonuçlar için rastgelelik tohumlarını sabitler."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float]:
    """Tek bir eğitim veya doğrulama epoch'unu çalıştırır."""
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.set_grad_enabled(is_train):
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            if is_train:
                loss.backward()
                optimizer.step()

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += batch_size

    return total_loss / total, correct / total


def set_trainable_layers(model: nn.Module, unfreeze_last_blocks: bool) -> None:
    """Transfer öğrenme aşamasına göre eğitilebilir katmanları ayarlar."""
    for param in model.parameters():
        param.requires_grad = False

    if unfreeze_last_blocks:
        for param in model.features[14:].parameters():
            param.requires_grad = True

    for param in model.classifier.parameters():
        param.requires_grad = True


def plot_training_curves(history: list[dict], out_path: Path, stage2_start_epoch: int) -> None:
    """Eğitim ve doğrulama kayıp/doğruluk grafiklerini çizer."""
    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    train_acc = [h["train_acc"] * 100 for h in history]
    val_acc = [h["val_acc"] * 100 for h in history]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=200)

    axes[0].plot(epochs, train_loss, marker="o", label="Eğitim Kaybı (Train Loss)", linewidth=2)
    axes[0].plot(epochs, val_loss, marker="s", label="Doğrulama Kaybı (Val Loss)", linewidth=2)
    axes[0].axvline(
        x=stage2_start_epoch - 0.5,
        color="gray",
        linestyle="--",
        linewidth=1.5,
        label="Aşama 2: İnce Ayar (features[14:] + classifier)",
    )
    axes[0].set_title("Eğitim ve Doğrulama Kayıp Eğrisi", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Kaybı")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, train_acc, marker="o", label="Eğitim Doğruluğu (Train Acc)", linewidth=2)
    axes[1].plot(epochs, val_acc, marker="s", label="Doğrulama Doğruluğu (Val Acc)", linewidth=2)
    axes[1].axvline(
        x=stage2_start_epoch - 0.5,
        color="gray",
        linestyle="--",
        linewidth=1.5,
        label="Aşama 2: İnce Ayar (features[14:] + classifier)",
    )
    axes[1].set_title("Eğitim ve Doğrulama Doğruluk Eğrisi", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Doğruluk (%)")
    axes[1].set_ylim(0, 102)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.suptitle("MobileNetV2 Transfer Learning — NEU-DET Eğitim Süreci", fontsize=14, fontweight="bold")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def train_model() -> None:
    """İki aşamalı MobileNetV2 transfer öğrenme eğitimini yürütür."""
    set_seed(SEED)
    device = resolve_device()
    print(f"[BİLGİ] Kullanılan cihaz: {device}")
    if device.type == "cuda":
        print(f"[BİLGİ] GPU: {torch.cuda.get_device_name(0)}")

    train_dir = SPLITS_DIR / "train"
    val_dir = SPLITS_DIR / "val"
    if not train_dir.exists() or not val_dir.exists():
        raise FileNotFoundError("Bölünmüş veri klasörleri bulunamadı. Önce 'python prepare_dataset.py' çalıştırın.")

    train_dataset = ImageFolder(train_dir, transform=get_transforms(is_train=True))
    val_dataset = ImageFolder(val_dir, transform=get_transforms(is_train=False))
    class_names = train_dataset.classes

    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=pin_memory
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=pin_memory
    )

    print(f"[BİLGİ] Sınıflar ({len(class_names)}): {class_names}")
    print(f"[BİLGİ] Eğitim: {len(train_dataset)} görsel | Doğrulama: {len(val_dataset)} görsel")

    model = build_mobilenet_v2(num_classes=len(class_names), pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()

    history: list[dict] = []
    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = -1

    DEFAULT_CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    def maybe_save_best(epoch: int, val_acc: float, val_loss: float, stage: str) -> bool:
        nonlocal best_val_acc, best_val_loss, best_epoch
        improved = (val_acc > best_val_acc) or (
            abs(val_acc - best_val_acc) < 1e-9 and val_loss < best_val_loss
        )
        if improved:
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_epoch = epoch
            torch.save(
                {
                    "architecture": "mobilenet_v2",
                    "epoch": epoch,
                    "stage": stage,
                    "val_acc": val_acc,
                    "val_loss": val_loss,
                    "class_names": class_names,
                    "model_state_dict": model.state_dict(),
                },
                DEFAULT_CHECKPOINT_PATH,
            )
            return True
        return False

    # Aşama 1: Özellik Çıkarımı (Yalnızca son sınıflandırma katmanı eğitilir)
    print("\n=== AŞAMA 1: Özellik Çıkarımı (Backbone Dondurulmuş, Sadece classifier Eğitiliyor) ===")
    set_trainable_layers(model, unfreeze_last_blocks=False)
    optimizer_s1 = torch.optim.AdamW(model.classifier.parameters(), lr=1e-3, weight_decay=1e-4)

    global_epoch = 0
    for _ in range(STAGE1_EPOCHS):
        global_epoch += 1
        t0 = time.perf_counter()
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer_s1)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device, optimizer=None)
        elapsed = time.perf_counter() - t0
        saved = maybe_save_best(global_epoch, val_acc, val_loss, "stage1_feature_extraction")

        record = {
            "epoch": global_epoch,
            "stage": "stage1_feature_extraction",
            "train_loss": round(train_loss, 5),
            "train_acc": round(train_acc, 5),
            "val_loss": round(val_loss, 5),
            "val_acc": round(val_acc, 5),
            "elapsed_sec": round(elapsed, 2),
        }
        history.append(record)
        mark = " *EN İYİ*" if saved else ""
        print(
            f"Epoch {global_epoch:02d}/{STAGE1_EPOCHS + STAGE2_EPOCHS} [Aşama 1] | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc*100:6.2f}% | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc*100:6.2f}% | {elapsed:.1f}s{mark}"
        )

    # Aşama 2: İnce Ayar (features[14:] + classifier açılır)
    print("\n=== AŞAMA 2: İnce Ayar / Fine-Tuning (features[14:] + classifier Açık) ===")
    set_trainable_layers(model, unfreeze_last_blocks=True)
    optimizer_s2 = torch.optim.AdamW(
        [
            {"params": model.features[14:].parameters(), "lr": 1e-4},
            {"params": model.classifier.parameters(), "lr": 5e-4},
        ],
        weight_decay=1e-4,
    )
    scheduler_s2 = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_s2, T_max=STAGE2_EPOCHS)

    stage2_start = global_epoch + 1
    for _ in range(STAGE2_EPOCHS):
        global_epoch += 1
        t0 = time.perf_counter()
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer_s2)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device, optimizer=None)
        scheduler_s2.step()
        elapsed = time.perf_counter() - t0
        saved = maybe_save_best(global_epoch, val_acc, val_loss, "stage2_fine_tuning")

        record = {
            "epoch": global_epoch,
            "stage": "stage2_fine_tuning",
            "train_loss": round(train_loss, 5),
            "train_acc": round(train_acc, 5),
            "val_loss": round(val_loss, 5),
            "val_acc": round(val_acc, 5),
            "elapsed_sec": round(elapsed, 2),
        }
        history.append(record)
        mark = " *EN İYİ*" if saved else ""
        print(
            f"Epoch {global_epoch:02d}/{STAGE1_EPOCHS + STAGE2_EPOCHS} [Aşama 2] | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc*100:6.2f}% | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc*100:6.2f}% | {elapsed:.1f}s{mark}"
        )

    with HISTORY_PATH.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "architecture": "mobilenet_v2",
                "best_epoch": best_epoch,
                "best_val_acc": best_val_acc,
                "best_val_loss": best_val_loss,
                "class_names": class_names,
                "history": history,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    plot_training_curves(history, CURVES_PATH, stage2_start_epoch=stage2_start)
    print(
        f"\n[BAŞARILI] Eğitim tamamlandı! En iyi doğrulama başarısı: "
        f"{best_val_acc*100:.2f}% (Epoch {best_epoch})."
    )
    print(f"Model kaydedildi: {DEFAULT_CHECKPOINT_PATH}")
    print(f"Eğitim grafiği kaydedildi: {CURVES_PATH}")


if __name__ == "__main__":
    train_model()
