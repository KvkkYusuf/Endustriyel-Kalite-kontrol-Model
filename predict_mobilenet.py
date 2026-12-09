"""Eğitilmiş MobileNetV2 modeli ile tekil veya rastgele test görselleri üzerinde tahmin yapar."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from mobilenet_model_utils import (
    DEFAULT_CHECKPOINT_PATH,
    PROJECT_ROOT,
    format_class_name,
    load_trained_model,
    predict_image,
    resolve_device,
)

TEST_DIR = PROJECT_ROOT / "data" / "splits" / "test"


def save_prediction_plot(
    img_path: Path,
    results: list[dict],
    out_path: Path,
    true_label: str | None = None,
) -> None:
    """Tahmin görselini ve olasılık çubuk grafiğini kaydeder."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), dpi=180)
    with Image.open(img_path) as img:
        axes[0].imshow(img.convert("RGB"))

    top1 = results[0]
    title_lines = [f"Dosya: {img_path.name}"]
    if true_label:
        is_ok = top1["class_name"] == true_label
        status = "DOĞRU" if is_ok else "YANLIŞ"
        title_lines.append(f"[{status}] Gerçek: {true_label}")
    title_lines.append(f"Tahmin (MobileNetV2): {top1['class_name']} (%{top1['probability']*100:.2f})")

    axes[0].set_title("\n".join(title_lines), fontsize=10, fontweight="bold")
    axes[0].axis("off")

    labels = [r["class_name"] for r in reversed(results)]
    probs = [r["probability"] * 100 for r in reversed(results)]
    colors = ["#2e7d32" if lbl == top1["class_name"] else "#607d8b" for lbl in labels]
    axes[1].barh(labels, probs, color=colors)
    axes[1].set_xlim(0, 105)
    axes[1].set_xlabel("Olasılık (%)")
    axes[1].set_title("Sınıf Olasılıkları (MobileNetV2)", fontsize=10, fontweight="bold")
    for idx, val in enumerate(probs):
        axes[1].text(val + 1.2, idx, f"%{val:.1f}", va="center", fontsize=8.5)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_cli() -> None:
    parser = argparse.ArgumentParser(
        description="Eğitilmiş MobileNetV2 modeli ile görsel sınıflandırma tahmini yapar."
    )
    parser.add_argument("--image", type=Path, help="Tahmin yapılacak tek bir görsel dosyası")
    parser.add_argument(
        "--random-test",
        type=int,
        default=0,
        help="Modelin görmediği test setinden rastgele N görsel seçip tahmin yapar",
    )
    parser.add_argument("--seed", type=int, default=42, help="Rastgele test seçimi için seed")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT_PATH, help="Model dosyası")
    parser.add_argument("--save-plot", type=Path, help="Tekil tahmin grafiğini kaydedilecek PNG yolu")
    args = parser.parse_args()

    if not args.image and args.random_test <= 0:
        parser.error("--image <dosya_yolu> veya --random-test <N> parametrelerinden birini belirtin.")

    device = resolve_device()
    model, class_names, _ = load_trained_model(args.checkpoint, device=device)

    if args.image:
        if not args.image.exists():
            raise FileNotFoundError(f"Görsel bulunamadı: {args.image}")
        results = predict_image(model, args.image, class_names, device=device, top_k=3)
        print(f"\nGörsel: {args.image}")
        for rank, item in enumerate(results, start=1):
            print(f"  {rank}. {item['display_name']:35s} -> %{item['probability']*100:6.2f}")
        if args.save_plot:
            full_results = predict_image(model, args.image, class_names, device=device, top_k=len(class_names))
            save_prediction_plot(args.image, full_results, args.save_plot)
            print(f"Tahmin grafiği kaydedildi: {args.save_plot}")

    if args.random_test > 0:
        if not TEST_DIR.exists():
            raise FileNotFoundError(f"Test klasörü bulunamadı: {TEST_DIR}")
        all_test_images = sorted(TEST_DIR.rglob("*.jpg"))
        rng = random.Random(args.seed)
        chosen = rng.sample(all_test_images, min(args.random_test, len(all_test_images)))

        print(f"\n=== MobileNetV2 — Görmediği Test Setinden Rastgele {len(chosen)} Tahmin ===")
        correct_count = 0
        for idx, img_path in enumerate(chosen, start=1):
            true_label = img_path.parent.name
            results = predict_image(model, img_path, class_names, device=device, top_k=3)
            top1 = results[0]
            is_ok = top1["class_name"] == true_label
            if is_ok:
                correct_count += 1
            status = "DOĞRU" if is_ok else "YANLIŞ"
            print(
                f"{idx}. [{status}] {img_path.name:22s} | "
                f"Gerçek: {format_class_name(true_label):32s} | "
                f"Tahmin: {top1['display_name']:32s} (%{top1['probability']*100:5.2f})"
            )
            for alt in results[1:]:
                print(f"     -> Alternatif: {alt['class_name']} (%{alt['probability']*100:.2f})")
        print(f"Özet: {correct_count}/{len(chosen)} doğru tahmin.")


if __name__ == "__main__":
    run_cli()
