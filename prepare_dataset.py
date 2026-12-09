"""NEU-DET veri setini zip arşivinden çıkarır ve train/val/test olarak ayırır."""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_ZIP_PATH = PROJECT_ROOT / "archive (2).zip"
RAW_DIR = PROJECT_ROOT / "data" / "raw"
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
MANIFEST_PATH = PROJECT_ROOT / "data" / "split_manifest.csv"
SUMMARY_PATH = PROJECT_ROOT / "data" / "split_summary.json"
RANDOM_STATE = 42


def extract_zip(zip_path: Path, raw_dir: Path, force: bool = False) -> Path:
    """Zip arşivini hedef klasöre çıkarır."""
    images_dir = raw_dir / "NEU-DET" / "IMAGES"
    if images_dir.exists() and not force:
        existing_jpgs = list(images_dir.glob("*.jpg"))
        if len(existing_jpgs) == 1800:
            print(f"[BİLGİ] Ham veri zaten çıkarılmış ({len(existing_jpgs)} görsel): {images_dir}")
            return raw_dir / "NEU-DET"

    if not zip_path.exists():
        raise FileNotFoundError(f"Zip arşivi bulunamadı: {zip_path}")

    if raw_dir.exists() and force:
        shutil.rmtree(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    print(f"[BİLGİ] Arşiv çıkarılıyor: {zip_path} -> {raw_dir}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(raw_dir)

    if not images_dir.exists():
        raise FileNotFoundError(f"Beklenen görsel klasörü bulunamadı: {images_dir}")
    return raw_dir / "NEU-DET"


def parse_xml_labels(xml_path: Path) -> list[str]:
    """Pascal VOC XML dosyasındaki tüm nesne sınıfı etiketlerini döndürür."""
    if not xml_path.exists():
        return []
    root = ET.parse(xml_path).getroot()
    labels = sorted({
        obj.findtext("name", default="").strip()
        for obj in root.findall("object")
        if obj.findtext("name")
    })
    return labels


def collect_samples(neu_dir: Path) -> list[dict]:
    """NEU-DET görüntülerinden sınıf ve XML etiket bilgilerini toplar."""
    images_dir = neu_dir / "IMAGES"
    annotations_dir = neu_dir / "ANNOTATIONS"
    image_paths = sorted(images_dir.glob("*.jpg"))

    if not image_paths:
        raise RuntimeError(f"Hiç .jpg dosyası bulunamadı: {images_dir}")

    samples: list[dict] = []
    for img_path in image_paths:
        class_name = re.sub(r"_\d+\.jpg$", "", img_path.name)
        xml_path = annotations_dir / f"{img_path.stem}.xml"
        xml_labels = parse_xml_labels(xml_path)
        samples.append(
            {
                "filename": img_path.name,
                "src_path": img_path,
                "class_name": class_name,
                "xml_labels": ",".join(xml_labels) if xml_labels else class_name,
            }
        )
    return samples


def create_stratified_splits(samples: list[dict], splits_dir: Path, force: bool = False) -> list[dict]:
    """Örnekleri %60 train / %20 val / %20 test olarak tabakalı (stratified) böler."""
    if splits_dir.exists():
        if not force and MANIFEST_PATH.exists() and SUMMARY_PATH.exists():
            print(f"[BİLGİ] Bölünmüş veri seti zaten mevcut: {splits_dir}")
            with SUMMARY_PATH.open("r", encoding="utf-8") as f:
                summary = json.load(f)
            print(json.dumps(summary, indent=2, ensure_ascii=False))
            return []
        shutil.rmtree(splits_dir)

    labels = [s["class_name"] for s in samples]
    train_samples, temp_samples = train_test_split(
        samples,
        test_size=0.40,
        random_state=RANDOM_STATE,
        stratify=labels,
    )
    temp_labels = [s["class_name"] for s in temp_samples]
    val_samples, test_samples = train_test_split(
        temp_samples,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=temp_labels,
    )

    split_map = {
        "train": train_samples,
        "val": val_samples,
        "test": test_samples,
    }

    # Sızıntı (data leakage) kontrolü: hiçbir dosya adı birden fazla sette olmamalı
    train_names = {s["filename"] for s in train_samples}
    val_names = {s["filename"] for s in val_samples}
    test_names = {s["filename"] for s in test_samples}
    assert len(train_names & val_names) == 0, "Train ve Val arasında dosya çakışması var!"
    assert len(train_names & test_names) == 0, "Train ve Test arasında dosya çakışması var!"
    assert len(val_names & test_names) == 0, "Val ve Test arasında dosya çakışması var!"

    manifest_rows: list[dict] = []
    counts_by_split: dict[str, dict[str, int]] = defaultdict(dict)

    for split_name, split_items in split_map.items():
        class_counter: Counter[str] = Counter()
        for item in split_items:
            dest_dir = splits_dir / split_name / item["class_name"]
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest_path = dest_dir / item["filename"]
            shutil.copy2(item["src_path"], dest_path)

            class_counter[item["class_name"]] += 1
            manifest_rows.append(
                {
                    "filename": item["filename"],
                    "split": split_name,
                    "class_name": item["class_name"],
                    "xml_labels": item["xml_labels"],
                    "rel_path": str(dest_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                }
            )
        counts_by_split[split_name] = dict(sorted(class_counter.items()))

    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST_PATH.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["filename", "split", "class_name", "xml_labels", "rel_path"]
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    summary = {
        "total_images": len(samples),
        "random_state": RANDOM_STATE,
        "split_totals": {k: len(v) for k, v in split_map.items()},
        "overlap_count": 0,
        "per_split_class_counts": dict(counts_by_split),
    }
    with SUMMARY_PATH.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("[BAŞARILI] Veri seti hazırlandı:")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return manifest_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="NEU-DET veri setini çıkarır ve train/val/test olarak böler.")
    parser.add_argument("--zip-path", type=Path, default=DEFAULT_ZIP_PATH, help="Zip dosyası yolu")
    parser.add_argument("--force", action="store_true", help="Mevcut çıkarılmış ve bölünmüş dosyaları sıfırdan oluşturur")
    args = parser.parse_args()

    neu_dir = extract_zip(args.zip_path, RAW_DIR, force=args.force)
    samples = collect_samples(neu_dir)
    create_stratified_splits(samples, SPLITS_DIR, force=args.force)


if __name__ == "__main__":
    main()
