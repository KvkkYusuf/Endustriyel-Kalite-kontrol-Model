"""MobileNetV2 transfer öğrenme modeli, görüntü dönüşümleri ve çıkarım yardımcıları."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms
from torchvision.models import MobileNet_V2_Weights

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT_PATH = PROJECT_ROOT / "models" / "mobilenet_v2_best.pth"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMG_SIZE = 224

CLASS_DISPLAY_NAMES_TR: dict[str, str] = {
    "crazing": "Çatlama (Crazing)",
    "inclusion": "İnklüzyon / Kalıntı (Inclusion)",
    "patches": "Yamalar / Lekeler (Patches)",
    "pitted_surface": "Çukurlu Yüzey (Pitted Surface)",
    "rolled-in_scale": "Hadde Tufalı (Rolled-in Scale)",
    "scratches": "Çizikler (Scratches)",
}


def format_class_name(class_name: str) -> str:
    """Sınıf adını Türkçe açıklamalı gösterime çevirir."""
    return CLASS_DISPLAY_NAMES_TR.get(class_name, class_name)


def get_transforms(is_train: bool) -> transforms.Compose:
    """Eğitim veya doğrulama/test/çıkarım için görüntü ön işleme hattını döndürür."""
    if is_train:
        return transforms.Compose(
            [
                transforms.Resize((IMG_SIZE, IMG_SIZE)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(degrees=15),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def build_mobilenet_v2(num_classes: int, pretrained: bool = True) -> nn.Module:
    """ImageNet ağırlıklı MobileNetV2 modelini kurar ve sınıflandırma katmanını günceller."""
    weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v2(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, num_classes),
    )
    return model


def resolve_device(device: torch.device | str | None = None) -> torch.device:
    """Kullanılacak hesaplama cihazını (CUDA veya CPU) seçer."""
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_trained_model(
    checkpoint_path: Path | str = DEFAULT_CHECKPOINT_PATH,
    device: torch.device | str | None = None,
) -> tuple[nn.Module, list[str], dict[str, Any]]:
    """Kaydedilmiş MobileNetV2 kontrol noktasını çevrimdışı modda yükler."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Model dosyası bulunamadı: {ckpt_path}. Önce 'python train_mobilenet.py' komutunu çalıştırın."
        )

    target_device = resolve_device(device)
    checkpoint = torch.load(ckpt_path, map_location=target_device, weights_only=False)
    class_names: list[str] = list(checkpoint["class_names"])

    model = build_mobilenet_v2(num_classes=len(class_names), pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(target_device)
    model.eval()

    metadata = {k: v for k, v in checkpoint.items() if k != "model_state_dict"}
    return model, class_names, metadata


def predict_image(
    model: nn.Module,
    image_input: Path | str | Image.Image,
    class_names: list[str],
    device: torch.device | str | None = None,
    top_k: int = 6,
) -> list[dict[str, Any]]:
    """Tek bir görüntü üzerinde tahmin yapar ve olasılığa göre sıralı sınıfları döndürür."""
    target_device = resolve_device(device)
    if isinstance(image_input, Image.Image):
        pil_img = image_input.convert("RGB")
    else:
        with Image.open(Path(image_input)) as img:
            pil_img = img.convert("RGB")

    tensor = get_transforms(is_train=False)(pil_img).unsqueeze(0).to(target_device)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu()

    k = min(top_k, len(class_names))
    top_probs, top_indices = torch.topk(probs, k=k)
    results = []
    for prob, idx in zip(top_probs.tolist(), top_indices.tolist()):
        cls_name = class_names[idx]
        results.append(
            {
                "class_name": cls_name,
                "display_name": format_class_name(cls_name),
                "probability": float(prob),
            }
        )
    return results
