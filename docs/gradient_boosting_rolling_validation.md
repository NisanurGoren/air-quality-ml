# Gradient Boosting 24 saatlik validation değerlendirmesi

Bu araç S1/S2 common_tuned_v1 kayıtlı validation tahminlerinden 24 saatlik
hareketli ortalama regresyon ve seviye metrikleri üretir. Yeni eğitim, refit,
model yükleme, Parquet veya test okuması yapmaz. Mevcut tahmin CSV'leri ve
metaveriler değiştirilmez.

## Açık analiz ayarları ve kapsam

- İstasyon bazında, aynı validation bölümü içinde `(t-24h,t]` penceresi.
- Varsayılan minimum 18 ortak geçerli saat; son 24 satır kullanılmaz.
- `--class-policy` zorunludur; `shared_upper_inclusive` veya
  `truncate_to_one_decimal` açıkça seçilir. Bunlar farklı sınıf kurallarıdır.
- Tahminler mevcut sıfıra kırpılmış GB validation tahminleridir.
- Aynı saat maskesi gerçek değer ve dahil edilen bütün modeller için,
  ortalamalar hesaplanmadan önce uygulanır.
- Validation başlangıcından önceki train gözlemleri pencereye eklenmez.
- Pencere sonları validation'daki mevcut istasyon-saat anahtarlarıdır.
  Aradaki gözlemsiz saatler yapay gözlemlerle doldurulmaz.
- Sınıflar ortalamalar üzerinden, gerçek ve tahmin için aynı kuralla üretilir.
  Bunlar resmi AQI değerleri değildir. Metrikler hesaplamada yuvarlanmaz.

Bu ayarlar bir validation analizidir; ekipçe onaylanmış nihai test protokolü
olduğu iddia edilmez. Sadece GB ile çalıştırıldığında kapsam
`gb_s1_s2_only` olarak kaydedilir. Başka CSV'ler verilirse kapsam
`gb_plus_supplied_prediction_csvs` olur; tüm ekip modellerinin dahil olduğunu
kanıtlamadığından `team_common_coverage_verified` yine false kalır.

## Çalıştırma

Güncel develop kodunu ve mevcut yerel GB validation CSV/JSON dosyalarını kullanın:

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -p "test_gradient_boosting_rolling_validation.py" -v
python -m air_quality.models.gradient_boosting.rolling_validation_report --class-policy shared_upper_inclusive
```

Varsayılan çıktı dizini:
`results/figures/gradient_boosting_rolling_validation_shared_upper_inclusive_v1/`

Dört çıktı:

- `rolling_comparison.csv`: S1/S2 RMSE, MAE, MSE, R2; accuracy, macro/weighted
  F1, bir seviye içinde doğruluk; pencere sayıları ve kapsam oranı.
- `coverage_by_station.csv`: istasyon başına başlangıç saatleri, ortak sonlu
  saatler ve geçerli 24 saatlik pencere sayısı.
- `01_rolling_confusion_matrices.png`: gerçek seviyeler satır, tahmin sütundur.
- `rolling_metrics.json`: tüm metrikler ve altı sınıflı matrisler, sınıf ve
  pencere kuralları, veri/ön işleme sürümleri, kaynak CSV/JSON ve kullanılan
  değerlendirme modüllerinin SHA-256 değerleri, kapsam sınırlamaları.

Geçerli pencere yoksa metrikler null kalır; accuracy=0 diye sunulmaz.
Tek geçerli pencerede R2 tanımsızdır. Var olan çıktı dizini üzerine yazılmaz;
başka ayarla çalıştırmak için yeni `--output-dir` seçin.

## Diğer modellerin ortak kapsamı

Diğer modelin validation tahmin CSV'si verildiğinde aynı istasyon/saat
anahtarlarının eksiksiz bulunması ve gerçek hedeflerin eşleşmesi gerekir.
Sıra farklı olabilir; anahtarla sıralanır. `station`, `timestamp`, `y_true`,
`y_pred` sütunları zorunludur. `split` varsa bütün satırlar validation olmalıdır.
Bu kapsam dosyalarında eksik tahmin NaN olabilir; negatif ve sonsuz değerler
reddedilir. Sütun isimleri farklıysa çağrıdan önce sözleşmeye dönüştürülmelidir.

Örnek (yolları gerçek ekip CSV dosyalarıyla değiştirin):

```powershell
python -m air_quality.models.gradient_boosting.rolling_validation_report --class-policy shared_upper_inclusive --coverage-csv "LOCAL_RF_validation.csv" --coverage-csv "LOCAL_XGB_validation.csv" --output-dir "results/figures/gb_rolling_supplied_models_v1"
```

Her verilen modelin sonlu tahminlerinin kesişimi kullanılır. Sadece örnekteki
iki dosyanın verilmesi tüm takım modellerinin veya iki senaryonun tamamının
katıldığını göstermez. İlgili bütün karşılaştırma koşularının tahmin dosyaları
paylaşılmalıdır. Pencere içindeki gerçek ve iki GB tahmin ortalaması aynı
saatlerden hesaplanır. Maskesi dışlanan bir saatte dahi önceki 24 saatte
yeterli ortak saat varsa o pencere sonu geçerli olabilir; dahil olan saatlerin
sayısı ortak pencere uygunluğunu belirler.

## Kontroller ve sınırlar

Mevcut `validation_report.load_results` deney/sürüm, satır anahtarı ve hedef
hizalamasını; CSV regresyon metriklerinin JSON metaverisiyle uyumunu denetler.
Saatlik sınıf raporunun girdi doğrulaması ve XGBoost değerlendirme/rolling
fonksiyonları yeniden kullanılır. Başka modelin kodu değiştirilmez.

Sekiz yeni test: 18 saat sınırı ve gece yarısı; gerçek zaman boşlukları;
ortak maskenin hedef ve her iki tahmine uygulanması; istasyon ayrımı;
anahtar/hedef/parametre uyuşmazlıkları; sıfır geçerli pencere; iki sınıf
politikasının farkı; kaynak/kapsam kayıtları ve çıktı koruması.
Testler sentetik validation girdileriyle çalışır. Gerçek GB metrikleri,
Git dışında tutulan validation CSV'lerinin bulunduğu yerel ortamda üretilir.

Mevcut PR11 ön işleme ve gözlenen-saat CV arşiv deneyleri korunur. Bu rapor
farklı eğitim protokollerini eşitlemez. Saatlik validation %80 hedefi ile
24 saatlik oranlar birbirinin yerine kullanılmamalıdır. Nihai test, train/refit
kararı, tüm modellerin ortak test kapsamı ve LR karşılaştırması hâlâ ayrı
nihai işlerdir.
