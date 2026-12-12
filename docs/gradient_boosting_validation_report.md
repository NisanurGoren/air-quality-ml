# Gradient Boosting doğrulama grafikleri

Model eğitimi yapmadan ve test verisini açmadan kaydedilmiş doğrulama
JSON/CSV dosyalarından rapor üretir. Ortak ön işleme veya CV protokolü
değiştirilmez. Eski koşuların farklı bir protokole uyumlu olduğu iddia edilmez.

## Girdiler

`results/metrics` altında şu dört koşunun validation.json çıktıları:

- gradient_boosting_S1_common_baseline_v1
- gradient_boosting_S1_common_tuned_v1
- gradient_boosting_S2_common_baseline_v1
- gradient_boosting_S2_common_tuned_v1

`results/predictions` altında iki common_tuned_v1 koşusunun validation.csv
çıktıları gerekir. Baseline CSV'leri, model dosyaları, Parquet ve test
çıktıları okunmaz. Mevcut ortam bağımlılıkları kullanılır.

Koşu/split bilgisi, veri ve ön işleme sürümü, başlangıç/arama kaynak hashleri,
özellik sırası ve tahmin satır anahtarları kontrol edilir. Tuned CSV'lerinden
hesaplanan metriklerin JSON'la aynı olması ve S1/S2 gerçek değer/anahtarlarının
eşleşmesi gerekir. Geçersiz girdilerde grafik oluşturulmaz.

## PowerShell

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -p "test_gradient_boosting*.py" -v
python -m air_quality.models.gradient_boosting.validation_report
```

Çıktı klasörü: `results/figures/gradient_boosting_common_validation_v1`.

- Başlangıç ve ayarlanmış modellerin RMSE/MAE/R² grafiği.
- S1/S2 ayarlanmış modeller için gerçek-tahmin saçılımı (sabit tohumla en çok 5000 satır).
- S1/S2 ayarlanmış modellerin hata dağılımı (tüm doğrulama satırları).
- Seçilen istasyonun son 7 doğrulama gününe ait zaman serisi.
- Tam hassasiyetli karşılaştırma CSV'si ve kaynak dosya SHA-256 kayıtları.

Zaman serisinde eksik saatler NaN ile boş bırakılır. İstasyon varsayılan
olarak alfabetik ilk istasyondur; `--station Aotizhongxin` ile seçilebilir.
Grafikler 300 DPI PNG kaydedilir. Mevcut çıktı klasörüne yazılmaz;
gerektiğinde farklı `--output-dir` verin. Grafik etiketleri validation
olduğunu açıkça belirtir. Grafikler nihai test sonucu olarak sunulmaz.

Sınıf dönüşümü, gerçek 24 saatlik değerlendirme, özellik önemi ve nihai test
ayrı aşamalardır. Uyku süresini de içerebilen eğitim süresi performans
karşılaştırmasına eklenmez. Sayısal metrikler hesaplanırken yuvarlanmaz.
