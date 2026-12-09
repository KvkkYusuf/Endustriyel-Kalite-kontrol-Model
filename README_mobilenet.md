# MobileNetV2 Transfer Learning ile Çelik Yüzey Kusuru Sınıflandırma (NEU-DET)

Bu doküman, mevcut **ResNet-18** dosyalarına dokunulmadan **ayrı dosyalar** halinde hazırlanan **MobileNetV2** tabanlı görüntü sınıflandırma hattını açıklar.

## Ayrı MobileNetV2 Dosyaları

- `mobilenet_model_utils.py`: ImageNet normalizasyonu, veri artırma (augmentation), MobileNetV2 model kurulumu (`build_mobilenet_v2`) ve çevrimdışı tahmin fonksiyonları.
- `train_mobilenet.py`: ResNet-18 ile aynı `data/splits/` (`%60 train / %20 val / %20 test`) ayrımı üzerinde iki aşamalı MobileNetV2 transfer öğrenme eğitimi uygular:
  1. **Aşama 1 (5 Epoch):** Backbone dondurulur, yalnızca `classifier` katmanı eğitilir.
  2. **Aşama 2 (8 Epoch):** `features[14:]` blokları ve `classifier` ince ayar (fine-tuning) için açılır.
- `evaluate_mobilenet.py`: Ayrılmış test setindeki 360 görseli değerlendirir ve tüm grafik/raporları `outputs_mobilenet/` klasörüne kaydeder.
- `predict_mobilenet.py`: Komut satırından tekil görsel veya rastgele test görselleri üzerinde tahmin yapar.
- `app_mobilenet.py`: MobileNetV2 için ayrı **Streamlit** web arayüzüdür.

## Eğitim ve Test Sonuçları (ResNet-18 vs MobileNetV2)

Her iki model de aynı `data/splits/` (`1.080` train / `360` val / `360` unseen test) ayrımı üzerinde eğitilip değerlendirilmiştir:

| Model | En İyi Val Doğruluğu | Test Doğruluğu (360 Görsel) | Test Doğru / Yanlış | Macro F1 | Model Boyutu |
|---|---:|---:|---:|---:|---:|
| **MobileNetV2** (`models/mobilenet_v2_best.pth`) | %99.17 (Epoch 11) | **%100.00** | **360 / 0** | **%100.00** | **8.75 MB** (`9.170.699` bayt) |
| **ResNet-18** (`models/resnet18_best.pth`) | %100.00 (Epoch 13) | %99.72 | 359 / 1 | %99.72 | 42.72 MB (`44.797.451` bayt) |

### Üretilen Çıktılar (`outputs_mobilenet/`)
- `training_history.json` ve `training_curves.png`
- `evaluation_report.json` ve `test_predictions.csv`
- `confusion_matrix.png`
- `correct_predictions.png`
- `sample_predictions_summary.png` (test kümesinde yanlış tahmin olmadığı için alt satırda `%100 doğruluk` bilgisi gösterilir)

## Çalıştırma Talimatları

### 1. MobileNetV2 Modelini Eğitme
```powershell
python train_mobilenet.py
```

### 2. Görmediği Test Verisi Üzerinde Değerlendirme
```powershell
python evaluate_mobilenet.py
```

### 3. Komut Satırından Yeni Tahmin Yapma (CLI)
```powershell
python predict_mobilenet.py --random-test 5
```
```powershell
python predict_mobilenet.py --image "data/splits/test/scratches/scratches_1.jpg" --save-plot "outputs_mobilenet/tekil_tahmin.png"
```

### 4. Web Arayüzünü Başlatma (Streamlit)
```powershell
streamlit run app_mobilenet.py
```
