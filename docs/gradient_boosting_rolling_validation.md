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


## Doğrulanmış gerçek validation sonuçları

Mevcut `shared_pr11_3a1fac5_gb_v1` pipeline'larının arşiv tahminlerinden,
`shared_upper_inclusive` ve minimum 18 ortak saat ayarıyla üretilmiştir.
Kaynak hash'leri önceki saatlik/SHAP validation teslimiyle eşleşmiştir.
Sadece GB S1/S2 dahildir; `team_common_coverage_verified=false`.

| Metrik | S1 tuned | S2 tuned |
|---|---:|---:|
| 24 saatlik RMSE | 14.931505 | 4.701806 |
| 24 saatlik MAE | 9.567104 | 2.642823 |
| 24 saatlik R2 | 0.954280 | 0.995467 |
| 24 saatlik accuracy | 0.801685 | 0.930831 |
| Macro F1 | 0.724517 | 0.890898 |
| Weighted F1 | 0.797142 | 0.928613 |
| Geçerli pencere | 61241 | 61241 |

Toplam 61823 pencere sonunun 582'si yeterli ortak saat bulunmadığı için
kapsam dışında kalmıştır. Kapsama oranı %99.0586'dır. Bunlar birbirleriyle
örtüşen saatlik pencere sonlarıdır; 61241 bağımsız gün değildir.
İstasyon kapsam tablosu 12 istasyonu kapsar ve toplamları doğrulanmıştır.

S1'de 49096, S2'de 57005 pencere doğru seviyeye atanmıştır. S2 hem RMSE
hem accuracy ve macro F1 bakımından bu validation kapsamı üzerinde daha
iyi sonuç vermiştir. En düşük seviyenin recall değeri S1'de yaklaşık
%26.15, S2'de %52.42 olduğundan düşük konsantrasyonların ayrımı sınırlıdır.

Saatlik accuracy S1'de %69.78, S2'de %81.49 iken 24 saatlik sonuçlar
%80.17 ve %93.08'dir. Ortalama almak dalgalanmaları ve sınıf dağılımını
değiştirir; bu iki ölçek ayrı raporlanır. S1'in 24 saatlik oranı,
saatlik %80 hedefini sağlamış olarak sunulamaz. Nihai test veya LR'ye
göre %10 RMSE iyileşmesi hakkında bu sonuçlardan çıkarım yapılmaz.

Kaydedilen dört çıktı
[`results/figures/gradient_boosting_rolling_validation_shared_upper_inclusive_v1/`](../results/figures/gradient_boosting_rolling_validation_shared_upper_inclusive_v1/)
dizinindedir. Karışıklık matrislerinden accuracy, macro/weighted F1 ve
bir seviye içindeki doğruluk yeniden hesaplanarak CSV/JSON ile
eşleştirilmiştir. Model eğitimi ve test erişimi yapılmamıştır.
