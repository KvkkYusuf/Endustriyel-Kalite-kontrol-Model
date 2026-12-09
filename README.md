# ResNet-18 Transfer Learning ile Çelik Yüzey Kusuru Sınıflandırma (NEU-DET)

Bu proje, Kaggle'dan alınan **NEU-DET** çelik yüzey kusuru veri seti (`archive (2).zip`) üzerinde **PyTorch** ve önceden eğitilmiş **ResNet-18** mimarisi kullanılarak geliştirilmiş uçtan uca bir görüntü sınıflandırma uygulamasıdır.

## Veri Seti ve Sınıflar

Veri setinde toplam **1.800** adet `200x200` görsel ve **6** dengeli kusur sınıfı (her sınıftan 300 görsel) bulunmaktadır:

| Sınıf Kodu | Türkçe Açıklama | Eğitim (Train) | Doğrulama (Val) | Test (Unseen) |
|---|---|---:|---:|---:|
| `crazing` | Çatlama | 180 | 60 | 60 |
| `inclusion` | İnklüzyon / Kalıntı | 180 | 60 | 60 |
| `patches` | Yamalar / Lekeler | 180 | 60 | 60 |
| `pitted_surface` | Çukurlu Yüzey | 180 | 60 | 60 |
| `rolled-in_scale` | Hadde Tufalı | 180 | 60 | 60 |
| `scratches` | Çizikler | 180 | 60 | 60 |
| **Toplam** | **6 Sınıf** | **1.080 (%60)** | **360 (%20)** | **360 (%20)** |

> **Veri Sızıntısı Önlemi:** `test` kümesindeki 360 görsel eğitim ve doğrulama aşamalarında kesinlikle kullanılmaz. Modelin daha önce görmediği örnekler üzerindeki başarısı yalnızca bu ayrılmış test kümesi ile ölçülür.

## Proje Dosyaları

- `prepare_dataset.py`: `archive (2).zip` dosyasını `data/raw/` içine çıkarır, XML etiketlerini okur ve tabakalı (stratified) `%60 / %20 / %20` bölme işlemini yapar.
- `model_utils.py`: ImageNet normalizasyonu, veri artırma (augmentation), ResNet-18 model kurulumu ve çevrimdışı tahmin fonksiyonlarını içerir.
- `train.py`: İki aşamalı ResNet-18 transfer learning eğitimi uygular:
  1. **Aşama 1 (5 Epoch):** Backbone dondurulur, yalnızca yeni eklenen sınıflandırma katmanı (`fc`) eğitilir.
  2. **Aşama 2 (8 Epoch):** `layer4` ve `fc` katmanları ince ayar (fine-tuning) için açılır.
- `evaluate.py`: Ayrılmış test setindeki 360 görseli değerlendirir; karışıklık matrisi, doğru tahminler, yanlış tahminler ve özet görsellerini `outputs/` klasörüne kaydeder.
- `predict.py`: Komut satırından tekil görsel veya rastgele test görselleri üzerinde tahmin yapar.
- `app.py`: Tarayıcı üzerinden görsel yükleyip canlı tahmin yapabileceğiniz **Streamlit** web arayüzüdür.

## Kurulum ve Çalıştırma Talimatları

### 1. Veri Setini Hazırlama
```powershell
python prepare_dataset.py
```

### 2. Modeli Eğitme
```powershell
python train.py
```
Eğitim sonunda en iyi model `models/resnet18_best.pth` olarak, eğitim grafiği ise `outputs/training_curves.png` olarak kaydedilir.

### 3. Görmediği Test Verisi Üzerinde Değerlendirme
```powershell
python evaluate.py
```
Bu komut `outputs/` klasöründe şu çıktıları üretir:
- `confusion_matrix.png` (Karışıklık matrisi)
- `correct_predictions.png` (Doğru tahmin örnekleri)
- `wrong_predictions.png` (Yanlış tahmin örnekleri)
- `sample_predictions_summary.png` (5 doğru + yanlış tahmin özeti)
- `test_predictions.csv` ve `evaluation_report.json`

### 4. Komut Satırından Yeni Tahmin Yapma (CLI)
Rastgele 5 görülmemiş test görseli üzerinde tahmin yapmak için:
```powershell
python predict.py --random-test 5
```
Kendi belirlediğiniz bir görsel dosyası üzerinde tahmin yapmak için:
```powershell
python predict.py --image "data/splits/test/scratches/scratches_1.jpg" --save-plot "outputs/tekil_tahmin.png"
```

### 5. Web Arayüzünü Başlatma (Streamlit)
```powershell
streamlit run app.py
```
Tarayıcıda açılan sayfadan kendi görselinizi yükleyebilir, rastgele test örnekleri deneyebilir ve modelin doğru/yanlış tahminlerini inceleyebilirsiniz.
