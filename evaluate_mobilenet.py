"""Eğitilmiş MobileNetV2 modelini daha önce görülmemiş test verisi üzerinde değerlendirir."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from mobilenet_model_utils import (
    DEFAULT_CHECKPOINT_PATH,
    PROJECT_ROOT,
    get_transforms,
    load_trained_model,
    resolve_device,
)

SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
MANIFEST_PATH = PROJECT_ROOT / "data" / "split_manifest.csv"
OUTPUTS_DIR = PROJECT_ROOT / "outputs_mobilenet"


def load_xml_label_map(manifest_path: Path) -> dict[str, str]:
    """Manifest CSV dosyasından dosya adı -> XML etiketleri sözlüğünü okur."""
    if not manifest_path.exists():
        return {}
    df = pd.read_csv(manifest_path)
    return dict(zip(df["filename"], df["xml_labels"]))


def plot_confusion_matrix(cm: np.ndarray, class_names: list[str], out_path: Path) -> None:
    """Karışıklık matrisini (Confusion Matrix) yüksek çözünürlüklü PNG olarak kaydeder."""
    fig, ax = plt.subplots(figsize=(8.5, 7), dpi=200)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={"label": "Görsel Sayısı"},
        ax=ax,
    )
    ax.set_title(
        "MobileNetV2 Test Kümesi Karışıklık Matrisi (Unseen Test Set)",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Tahmin Edilen Sınıf", fontsize=11, fontweight="bold")
    ax.set_ylabel("Gerçek Sınıf", fontsize=11, fontweight="bold")
    plt.xticks(rotation=25, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _render_prediction_cell(ax: plt.Axes, record: dict, is_correct: bool) -> None:
    """Tek bir tahmin örneğini matplotlib hücresine çizer."""
    with Image.open(record["path"]) as img:
        ax.imshow(img.convert("RGB"))

    color = "#1b7f37" if is_correct else "#c62828"
    status = "DOĞRU" if is_correct else "YANLIŞ"

    lines = [
        f"[{status}] {record['filename']}",
        f"Gerçek: {record['true_label']}",
        f"Tahmin: {record['pred_label']} (%{record['confidence']*100:.1f})",
    ]
    if not is_correct:
        lines.append(f"Gerçek Sınıf Olas.: %{record['true_label_prob']*100:.1f}")

    ax.set_title("\n".join(lines), fontsize=8.8, fontweight="bold", color=color, pad=6)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor(color)
        spine.set_linewidth(2.5)


def plot_prediction_grid(
    records: list[dict],
    title: str,
    out_path: Path,
    is_correct: bool,
    ncols: int = 3,
) -> None:
    """Doğru veya yanlış tahmin örneklerini ızgara görseli olarak kaydeder."""
    if not records:
        return
    n = len(records)
    actual_cols = min(ncols, n)
    nrows = (n + actual_cols - 1) // actual_cols
    fig, axes = plt.subplots(
        nrows,
        actual_cols,
        figsize=(max(actual_cols * 4.4, 6.6), nrows * 5.2 if nrows == 1 else nrows * 4.8),
        dpi=200,
    )
    axes_flat = np.atleast_1d(axes).ravel()

    for idx, ax in enumerate(axes_flat):
        if idx < n:
            _render_prediction_cell(ax, records[idx], is_correct=is_correct)
        else:
            ax.axis("off")

    fig.suptitle(title, fontsize=13.5, fontweight="bold", y=0.98)
    fig.subplots_adjust(top=0.73 if nrows == 1 else 0.88, hspace=0.42, wspace=0.18)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_combined_summary(
    correct_records: list[dict],
    wrong_records: list[dict],
    out_path: Path,
) -> None:
    """Üst satırda 5 doğru, alt satırda en fazla 5 yanlış tahmini tek görselde sunar."""
    ncols = 5
    fig, axes = plt.subplots(2, ncols, figsize=(21, 10.2), dpi=200)

    for col in range(ncols):
        if col < len(correct_records):
            _render_prediction_cell(axes[0, col], correct_records[col], is_correct=True)
        else:
            axes[0, col].axis("off")

        if wrong_records and col < len(wrong_records):
            _render_prediction_cell(axes[1, col], wrong_records[col], is_correct=False)
        else:
            axes[1, col].axis("off")

    if not wrong_records:
        axes[1, 2].text(
            0.5,
            0.5,
            "Yanlış tahmin bulunamadı (%100 doğruluk)",
            ha="center",
            va="center",
            fontsize=13,
            fontweight="bold",
            color="#1b7f37",
            transform=axes[1, 2].transAxes,
        )

    axes[0, 0].set_ylabel("DOĞRU TAHMİNLER", fontsize=11, fontweight="bold", color="#1b7f37", labelpad=12)
    axes[1, 0].set_ylabel("YANLIŞ TAHMİNLER", fontsize=11, fontweight="bold", color="#c62828", labelpad=12)

    fig.suptitle(
        "MobileNetV2 Görmediği Test Örnekleri Üzerinde Tahmin Özeti (Doğru & Yanlış Örnekler)",
        fontsize=15,
        fontweight="bold",
        y=0.97,
    )
    fig.subplots_adjust(top=0.87, hspace=0.42, wspace=0.18)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def select_diverse_correct(correct_df: pd.DataFrame, class_names: list[str], limit: int = 6) -> list[dict]:
    """Her sınıftan en yüksek güvenli 1 doğru tahmini seçer."""
    selected: list[dict] = []
    for cls in class_names:
        sub = correct_df[correct_df["true_label"] == cls].sort_values("confidence", ascending=False)
        if not sub.empty:
            selected.append(sub.iloc[0].to_dict())
    return selected[:limit]


def select_informative_wrong(wrong_df: pd.DataFrame, limit: int = 6) -> list[dict]:
    """Farklı sınıfları da temsil edecek şekilde bilgilendirici yanlış tahminleri seçer."""
    if wrong_df.empty:
        return []
    sorted_df = wrong_df.sort_values("confidence", ascending=False)
    selected: list[dict] = []
    used_indices: set[int] = set()

    seen_classes: set[str] = set()
    for idx, row in sorted_df.iterrows():
        if row["true_label"] not in seen_classes:
            selected.append(row.to_dict())
            used_indices.add(idx)
            seen_classes.add(row["true_label"])
            if len(selected) == limit:
                return selected

    for idx, row in sorted_df.iterrows():
        if idx not in used_indices:
            selected.append(row.to_dict())
            if len(selected) == limit:
                break
    return selected


def evaluate() -> None:
    """Test seti üzerinde MobileNetV2 modelini değerlendirir ve tüm rapor/görselleri üretir."""
    test_dir = SPLITS_DIR / "test"
    if not test_dir.exists():
        raise FileNotFoundError("Test klasörü bulunamadı. Önce 'python prepare_dataset.py' çalıştırın.")

    device = resolve_device()
    model, class_names, metadata = load_trained_model(DEFAULT_CHECKPOINT_PATH, device=device)

    test_dataset = ImageFolder(test_dir, transform=get_transforms(is_train=False))
    assert test_dataset.classes == class_names, (
        f"Sınıf sıralaması uyuşmuyor! Test: {test_dataset.classes}, Model: {class_names}"
    )

    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0)
    xml_map = load_xml_label_map(MANIFEST_PATH)

    records: list[dict] = []
    y_true: list[int] = []
    y_pred: list[int] = []

    sample_offset = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            logits = model(images)
            probs = torch.softmax(logits, dim=1).cpu()

            batch_size = labels.size(0)
            for i in range(batch_size):
                img_path_str, true_idx = test_dataset.samples[sample_offset + i]
                img_path = Path(img_path_str)
                prob_vec = probs[i]
                top2_probs, top2_idx = torch.topk(prob_vec, k=min(2, len(class_names)))

                pred_idx = int(top2_idx[0].item())
                true_label = class_names[true_idx]
                pred_label = class_names[pred_idx]
                top2_label = class_names[int(top2_idx[1].item())] if len(class_names) > 1 else pred_label
                top2_prob = float(top2_probs[1].item()) if len(class_names) > 1 else 0.0

                y_true.append(true_idx)
                y_pred.append(pred_idx)
                records.append(
                    {
                        "filename": img_path.name,
                        "path": str(img_path),
                        "true_label": true_label,
                        "pred_label": pred_label,
                        "correct": bool(pred_idx == true_idx),
                        "confidence": round(float(top2_probs[0].item()), 6),
                        "true_label_prob": round(float(prob_vec[true_idx].item()), 6),
                        "top2_label": top2_label,
                        "top2_prob": round(top2_prob, 6),
                        "xml_labels": xml_map.get(img_path.name, true_label),
                    }
                )
            sample_offset += batch_size

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(records)
    preds_csv_path = OUTPUTS_DIR / "test_predictions.csv"
    df.to_csv(preds_csv_path, index=False, encoding="utf-8")

    test_acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted"))
    cls_report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0)
    cls_report_text = classification_report(y_true, y_pred, target_names=class_names, digits=4, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)

    plot_confusion_matrix(cm, class_names, OUTPUTS_DIR / "confusion_matrix.png")

    correct_df = df[df["correct"]]
    wrong_df = df[~df["correct"]]

    correct_showcase = select_diverse_correct(correct_df, class_names, limit=6)
    wrong_showcase = select_informative_wrong(wrong_df, limit=6)

    plot_prediction_grid(
        correct_showcase,
        title="MobileNetV2 — Görmediği Test Verisinden Doğru Tahmin Örnekleri (Her Sınıftan 1 Örnek)",
        out_path=OUTPUTS_DIR / "correct_predictions.png",
        is_correct=True,
        ncols=3,
    )
    if wrong_showcase:
        plot_prediction_grid(
            wrong_showcase,
            title="MobileNetV2 — Görmediği Test Verisinden Yanlış Tahmin Örnekleri",
            out_path=OUTPUTS_DIR / "wrong_predictions.png",
            is_correct=False,
            ncols=3,
        )
    plot_combined_summary(
        correct_showcase[:5],
        wrong_showcase[:5],
        OUTPUTS_DIR / "sample_predictions_summary.png",
    )

    report_payload = {
        "architecture": metadata.get("architecture", "mobilenet_v2"),
        "best_val_epoch": metadata.get("epoch"),
        "best_val_acc": metadata.get("val_acc"),
        "test_total": int(len(df)),
        "test_correct": int(len(correct_df)),
        "test_wrong": int(len(wrong_df)),
        "test_accuracy": round(test_acc, 6),
        "macro_f1": round(macro_f1, 6),
        "weighted_f1": round(weighted_f1, 6),
        "class_names": class_names,
        "classification_report": cls_report,
        "correct_examples": correct_showcase,
        "wrong_examples": wrong_showcase,
    }
    report_path = OUTPUTS_DIR / "evaluation_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report_payload, f, indent=2, ensure_ascii=False)

    print("\n================ MOBILENETV2 TEST DEĞERLENDİRME SONUÇLARI (UNSEEN TEST SET) ================")
    print(f"Toplam Test Görseli : {len(df)}")
    print(f"Doğru Tahmin Sayısı : {len(correct_df)}")
    print(f"Yanlış Tahmin Sayısı: {len(wrong_df)}")
    print(f"Test Doğruluğu      : {test_acc*100:.2f}%")
    print(f"Macro F1 / Weighted : {macro_f1*100:.2f}% / {weighted_f1*100:.2f}%")
    print("\nSınıf Bazlı Metrikler:")
    print(cls_report_text)

    print("--- Örnek Doğru Tahminler (Görmediği Test Verisi) ---")
    for r in correct_showcase:
        print(
            f"  [DOĞRU ] {r['filename']:22s} | Gerçek: {r['true_label']:16s} | "
            f"Tahmin: {r['pred_label']:16s} | Güven: {r['confidence']*100:5.2f}%"
        )

    print("\n--- Örnek Yanlış Tahminler (Görmediği Test Verisi) ---")
    if not wrong_showcase:
        print("  (Yanlış tahmin bulunamadı.)")
    else:
        for r in wrong_showcase:
            print(
                f"  [YANLIŞ] {r['filename']:22s} | Gerçek: {r['true_label']:16s} | "
                f"Tahmin: {r['pred_label']:16s} | Güven: {r['confidence']*100:5.2f}% | "
                f"XML Etiketleri: {r['xml_labels']}"
            )
    print(f"\nRapor kaydedildi: {report_path}")


if __name__ == "__main__":
    evaluate()
