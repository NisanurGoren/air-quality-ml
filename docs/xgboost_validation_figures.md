# XGBoost validation performans grafikleri

Grafikler, Beijing Multi-Site Air Quality veri setinin v5 sözleşmesiyle üretilen dört kayıtlı XGBoost validation deneyine dayanır. Ayrıntı grafikleri saatlik validation RMSE ile seçilen S1 ve S2 tuned modellerini gösterir. [Validation raporu](xgboost_validation_report.md) · [Karşılaştırma CSV’si](../results/metrics/xgboost_validation_comparison.csv) · [Model seçim kaydı](../results/metrics/xgboost_model_selection.json)

## Ortak karşılaştırmalar

| Grafik | Akademik yorum |
|---|---|
| [01 · Saatlik ve 24 saatlik RMSE](../results/figures/xgboost_common_validation_v1/01_rmse.png) | Tuned, iki senaryoda da baseline RMSE’sini düşürür. Saatlik RMSE S1’de 24,22’den 23,70’e, S2’de 15,14’ten 14,13 µg/m³’e iner. 24 saatlik ortalamalarda en düşük hata S2 Tuned’da 4,82 µg/m³’tür. |
| [02 · MAE ve R²](../results/figures/xgboost_common_validation_v1/02_mae_r2.png) | S2 Tuned saatlik MAE’de 6,47 µg/m³ ve R²’de 0,970 ile dört koşunun en iyi değerlerine ulaşır. MAE ve boyutsuz R² için ayrı eksenler kullanılır. |
| [03 · Saatlik ve 24 saatlik doğruluk](../results/figures/xgboost_common_validation_v1/03_accuracy.png) | S2 Tuned’da saatlik doğruluk %82,38, 24 saatlik ortalama sınıflarında %94,26’dır. İki ölçeğin kapsadığı gözlemler ve sınıf dağılımları farklıdır. |
| [04 · Saatlik ve 24 saatlik makro F1](../results/figures/xgboost_common_validation_v1/04_macro_f1.png) | Sınıfların eşit ağırlıklandığı saatlik makro F1, S1 Tuned’da 0,687, S2 Tuned’da 0,819’dur. 24 saatlik ortalama sınıflarında bu değerler 0,732 ve 0,915’tir. |
| [05 · Eğitim, optimizasyon ve tahmin süreleri](../results/figures/xgboost_common_validation_v1/05_times.png) | S1 ve S2 aramaları sırasıyla yaklaşık 332 ve 635 saniye sürdü. Optimizasyon süresi son refit’i içerir. Validation tahmin süreleri ayrı eksendedir ve baseline için arama süresi bulunmaz. |

## Seçilen S1 Tuned modeli

| Grafik | Akademik yorum |
|---|---|
| [Gerçek ve tahmin edilen değerler](../results/figures/xgboost_common_validation_v1/s1_tuned_01_scatter.png) | 61.823 saatlik gözlemin tamamı çizildi. Yüksek konsantrasyonlarda tahminler birebir eşleşme çizgisinin altında daha geniş saçılıyor. |
| [Saatlik tahmin hataları](../results/figures/xgboost_common_validation_v1/s1_tuned_02_residuals.png) | Hatalar sıfır çevresinde yoğunlaşırken negatif kuyruk daha uzağa uzanır. Tam ve yakın görünüm birlikte sunulur. |
| [Saatlik zaman serisi](../results/figures/xgboost_common_validation_v1/s1_tuned_03_hourly.png) | Seçilen haftada model yükseliş ve düşüşleri izler. Gerçek serinin haftalık maksimumu 657 µg/m³, tahmin serisininki yaklaşık 584 µg/m³’tür. |
| [24 saatlik hareketli ortalama](../results/figures/xgboost_common_validation_v1/s1_tuned_04_rolling.png) | Geriye dönük ortalama kısa dalgalanmaları yumuşatır. 25–26 Aralık yükselişi görünür, zirve çevresinde gerçek ve tahmin eğrileri ayrılır. |
| [Saatlik karışıklık matrisi](../results/figures/xgboost_common_validation_v1/s1_tuned_05_confusion_hourly.png) | Gerçek seviye 0 olan 7.310 gözlemin 4.676’sı seviye 1 olarak etiketlenir. Seviye 2 hataları da çoğunlukla komşu seviyelerdedir. |
| [24 saatlik karışıklık matrisi](../results/figures/xgboost_common_validation_v1/s1_tuned_06_confusion_24h.png) | Diyagonal yoğunluğuna rağmen 2.558 seviye 0 penceresinin 1.913’ü seviye 1’e kayar. |
| [Sınıf bazlı Precision, Recall ve F1](../results/figures/xgboost_common_validation_v1/s1_tuned_07_class_scores.png) | Saatlik seviye 0 recall’u 0,353, F1’i 0,464’tür. Seviye 0 recall’u 24 saatlik ortalamalarda 0,252’ye iner. |

## Seçilen S2 Tuned modeli

| Grafik | Akademik yorum |
|---|---|
| [Gerçek ve tahmin edilen değerler](../results/figures/xgboost_common_validation_v1/s2_tuned_01_scatter.png) | S1 ile aynı eksen sınırlarında noktalar birebir çizgisine daha yakın yoğunlaşır. Uç gözlemlerde sapmalar sürer. |
| [Saatlik tahmin hataları](../results/figures/xgboost_common_validation_v1/s2_tuned_02_residuals.png) | S1 ile aynı kutu sınırları ve eksenlerde S2’nin hataları sıfırın daha yakınında toplanır. Tam dağılım seyrek uç hataları da içerir. |
| [Saatlik zaman serisi](../results/figures/xgboost_common_validation_v1/s2_tuned_03_hourly.png) | Aynı istasyon ve haftada tahmin serisinin üst değeri yaklaşık 602 µg/m³’tür. 25 Aralık’taki yüksek konsantrasyon bölümünde sapmalar görülür. |
| [24 saatlik hareketli ortalama](../results/figures/xgboost_common_validation_v1/s2_tuned_04_rolling.png) | Yükseliş ve düşüşler iki seride de benzer seyretse de tepe çevresinde tahmin gerçek ortalamadan ayrılır. |
| [Saatlik karışıklık matrisi](../results/figures/xgboost_common_validation_v1/s2_tuned_05_confusion_hourly.png) | Seviye 0 için 3.970 gözlem doğru, 3.314 gözlem seviye 1 olarak etiketlenir. Düşük seviyeler arasındaki ayrım bir zayıflık olmaya devam eder. |
| [24 saatlik karışıklık matrisi](../results/figures/xgboost_common_validation_v1/s2_tuned_06_confusion_24h.png) | Seviye 0 için 1.655 pencere doğru, 903 pencere seviye 1 olarak etiketlenir. En yoğun hücre seviye 3 diyagonalidir. |
| [Sınıf bazlı Precision, Recall ve F1](../results/figures/xgboost_common_validation_v1/s2_tuned_07_class_scores.png) | Saatlik seviye 5 F1’i 0,943 iken seviye 0 F1’i 0,641’dir. Genel doğruluk sınıflar arasındaki bu farkı tek başına göstermez. |

## İstasyon ve CV karşılaştırmaları

| Grafik | Akademik yorum |
|---|---|
| [06 · İstasyon bazında RMSE ve MAE](../results/figures/xgboost_common_validation_v1/06_station_errors.png) | S2 Tuned, 12 istasyonun tamamında saatlik RMSE ve MAE’yi düşürür. En yüksek RMSE iki modelde de Wanshouxigong’da görülür. S1 için 29,01, S2 için 19,47 µg/m³. [İstasyon metrikleri CSV’si](../results/figures/xgboost_common_validation_v1/station_validation_metrics.csv) |
| [S1 · CV adayları](../results/figures/xgboost_common_validation_v1/s1_cv.png) | 12 aday arasında 3. adayın ortalama CV RMSE’si 25,03 µg/m³ ile en düşüktür. Üç kat arasındaki standart sapması 3,91 µg/m³’tür. |
| [S2 · CV adayları](../results/figures/xgboost_common_validation_v1/s2_cv.png) | 9. aday 13,97 µg/m³ ortalama CV RMSE ile seçilmiştir. Standart sapma 3,82 µg/m³’tür. Grafiklerdeki hata çubukları katlar arasındaki standart sapmayı gösterir. |

## Veri, metrik ve görsel seçim kuralları

- Dört koşunun validation metrik JSON’ları, ortak ve ham tahmin CSV’leri, karşılaştırma CSV’si, model seçim JSON’u ve iki tuned koşunun `cv_results.csv` dosyası okundu. Sayısal CSV okumalarında `float_precision="round_trip"` kullanıldı.
- Dört koşuda aynı 61.823 benzersiz istasyon–saat anahtarı ve gerçek hedef doğrulandı. Saatlik tahminler ham tahminlere `clip_zero` uygulanmasıyla birebir eşleşti. Rolling için aynı anahtar, gerçek ortalama ve geçerlilik maskesi kullanıldı. Dört koşuda da 61.241 geçerli pencere ve %99,0586 kapsama ölçüldü.
- 24 saatlik ortalamalar istasyon ve validation bölümü içinde geriye dönük `(t−24 saat, t]` penceresinden ve en az 18 eşleşmiş saatten hesaplandı. Rolling zaman serileri tam validation üzerinde hesaplandıktan sonra görüntülenecek haftaya kesildi.
- İstasyon adları alfabetik sıralanıp ilk istasyon olan **Aotizhongxin** seçildi. Validation dönemi içinde bütünüyle kalan ilk Pazartesi–Pazar haftası **21 Aralık 2015 00:00–27 Aralık 2015 23:00** kullanıldı. Bu dönemde iki senaryoda aynı 167 saatlik gözlem mevcut. Seçim yalnızca istasyon ve takvim bilgisine dayanır.
- Scatter grafiklerinde bütün gözlemler ve ortak eksen sınırları kullanıldı. Residual histogramlarında iki model aynı tam aralık, kutu sınırları ve eksenleri paylaşır. Ayrıntı paneli ±100 µg/m³ aralığında 5 µg/m³ kutular kullanır. Karışıklık matrisleri aynı zaman ölçeğinde aynı renk aralığını paylaşır.
- `shared_upper_inclusive` sınıf politikası kullanıldı. Sınıf metrikleri ekip onayına kadar geçicidir. Saatlik seviyeler resmi günlük AQI olarak yorumlanmaz.

## Tekrar üretim ve sınırlamalar

Repo kökünde PowerShell ve mevcut Python ortamı kullanılır. `--output-dir` yeni bir dizin adı alır. Çıktı dizini zaten varsa işlem durur.

```powershell
$env:PYTHONPATH = "src"
$env:MPLBACKEND = "Agg"
.\.venv/Scripts/python.exe -B -m air_quality.models.xgboost.validation_figures --output-dir results/figures/xgboost_common_validation_v1_reproduction
```

[Kaynak manifestosu](../results/figures/xgboost_common_validation_v1/figure_sources.json), okunan ve üretilen dosyaların SHA256 değerlerini, model kimliklerini, çizim parametrelerini, CV aday numaralarını ve zaman serisi seçimini saklar. PNG’ler 300 DPI kaydedilir. Üretim scripti mevcut değerlendirme ve Matplotlib grafik yardımcılarını kullanır. [Üretim scripti](../src/air_quality/models/xgboost/validation_figures.py)

Bulgular tek bir kronolojik validation dönemine aittir. 24 saatlik değerlendirme saatlik tahminlerden elde edilen geriye dönük ortalamayı ölçer. S2, geçmiş PM2.5 dahil ek girdilerin tahmin anında kullanılabilirliğine bağlıdır. Zaman serisi bir istasyon ve haftanın örneğidir. CV standart sapmaları üç kat arasındaki değişkenliği gösterir. Bu aşamada model fit veya tuning yapılmadı ve nihai test verisine erişilmedi.
