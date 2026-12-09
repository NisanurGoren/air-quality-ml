# Air Quality ML

Hava Kalitesi Seviyesi Tahmini — BLM4143 Yapay Zeka, 2026–2027 Güz.

Pekin'deki 12 istasyonun saatlik ölçümlerinden PM2.5 konsantrasyonunun tahmin edilmesi ve tahminlerin altı hava kalitesi seviyesine dönüştürülmesi.

## Yöntem

- **Veri:** [Beijing Multi-Site Air Quality — UCI 501](https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data).
- **Modeller:** Linear Regression (Ridge/Lasso), Random Forest, Gradient Boosting, XGBoost.
- **Ayrım:** kronolojik %70 eğitim, %15 doğrulama, %15 test.
- **Senaryolar:** aynı saat ölçümleri (S1); bunlara ek gecikmeli ölçümler (S2).
- **Değerlendirme:** RMSE, MAE, MSE, R²; türetilmiş seviyeler için Accuracy ve F1.
- **Arayüz:** Streamlit; CSV yükleme, manuel girdi ve model seçimi.

## Kurulum

Python 3.12.

```bash
git clone --branch develop https://github.com/NisanurGoren/air-quality-ml.git
cd air-quality-ml
python -m venv .venv
```

Sanal ortamı etkinleştir:

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

```bash
# Linux / macOS
source .venv/bin/activate
```

```bash
python -m pip install -r requirements.txt
```

Notebook ve SHAP çalışmaları için ek paketler:

```bash
python -m pip install -r requirements-dev.txt
```

## Dizinler

| Dizin | İçerik |
| --- | --- |
| `data/` | Ham ve işlenmiş veriler |
| `src/air_quality/data/` | Veri temizleme ve birleştirme |
| `src/air_quality/features/` | Özellik üretimi ve ön işleme |
| `src/air_quality/models/` | Model eğitim kodları |
| `src/air_quality/evaluation/` | Ortak metrikler ve seviye dönüşümü |
| `notebooks/` | EDA ve deneyler |
| `app/` | Streamlit arayüzü |
| `artifacts/` | Kayıtlı modeller |
| `results/` | Metrikler, tahminler ve grafikler |
| `docs/` | Ön rapor, final raporu ve sunum |

## Ekip

| Üye | Görev |
| --- | --- |
| Elif Nur Aydın | Koordinasyon, entegrasyon, rapor ve sunum |
| Hatim Eltaras | Veri birleştirme, EDA, eksik ve aykırı değer analizi |
| Emre Yılmaz | Özellikler, kodlama, ölçekleme ve kronolojik ayrım |
| Bilal Demir | Linear Regression, Ridge/Lasso |
| Nisanur Gören | Random Forest |
| Zeynep Işıl Pelit | Gradient Boosting |
| Beyza Ayan | XGBoost |
| Berke Özbey | Streamlit ve model entegrasyonu |

## Geliştirme

Görev dalları `develop` üzerinden açılır. Tüm PR'larda **base: develop** seçilir. `main` üzerinde değişiklik yapılmaz.

[Katkı rehberi](CONTRIBUTING.md) · [Veri ve deney kuralları](docs/data.md) · [Ön rapor](docs/proje_on_raporu.pdf)

## Durum

Veri denetimi, gözlem katmanı, EDA ve aday eksik değer doldurma yönteminin yeniden üretim adımları [veri ön işleme rehberinde](docs/preprocessing/README.md) yer alır.

Gradient Boosting için eğitim, doğrulama ve sonuç dışa aktarma modülleri mevcuttur.

## Veri lisansı

UCI Beijing Multi-Site Air Quality, DOI: **10.24432/C5RK5G**. Veri lisansı: **CC BY 4.0**.
