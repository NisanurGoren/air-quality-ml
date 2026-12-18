# Gradient Boosting nihai test ve final karşılaştırma teslimi

Bu adım yalnız GB kodunu, kendi yapılandırmasını ve belgelerini ekler.
Mevcut S1/S2 `common_tuned_v1` Pipeline'ları korunur. Eğitim, parametre araması
ve train+validation refit yapılmaz. Model seçimi test sonucuyla değiştirilmez.

## Onaylı protokol ve sabit seçim

Kaynak: Beyza'nın `a7a6ba800b9ee0eed9f56cfccb4bcd61b75e17ce` commit'indeki
[ortak nihai test protokolü](https://github.com/NisanurGoren/air-quality-ml/blob/a7a6ba800b9ee0eed9f56cfccb4bcd61b75e17ce/docs/final_test_protocol.md).
GB'ye ait `configs/gradient_boosting_final_test.json`, bu kuralları ve onaylı
beş test Parquet SHA-256 değerini kullanır. XGBoost'un kendi model seçimi
GB'ye kopyalanmaz; GB'nin daha önce doğrulanmış model/metaveri hash'leri ve
validation RMSE değerleri ayrı sabitlenmiştir.

- Eğitim kapsamı: `keep_outer_train`, mevcut S1/S2 tuned modelleri.
- Negatif tahmin: `clip_zero`; yuvarlamadan değerlendirme.
- Sınıf kuralı: `shared_upper_inclusive`, 0-5 seviyesi.
- Pencere: test içinde istasyon bazında `(t-24h,t]`, en az 18 ortak saat.
- Ana seviye hedefi: ortak saatlik maskede accuracy en az 0.80.
- LR hedefi: aynı senaryonun ortak saatlerinde en az %10 RMSE azalması.
- Eski PR11 ön işleme ve gözlenen-saat CV farkları metaveride korunur.

Sadece güvenilir yerel model ZIP'indeki `pipeline.joblib` ve `metadata.json`
dosyaları kullanılır. Model ve metaveri hash'leri, kayıtlı Python major/minor
ve sklearn/numpy/pandas/joblib sürümleri kontrol edilir. Modeller yeni ortak
ön işlemeciyle değiştirilmez. Kurulum sırasında kütüphane sürümlerini yükseltmeyin.

## Yerel nihai test: tek çalıştırma

Repo kökünde, mevcut model ZIP'i ve v5 veri paketi çıkarılmışken:

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -p "test_gradient_boosting*.py" -v
python -m air_quality.models.gradient_boosting.final_evaluation --mode evaluate
```

Son komut iki senaryoyu da tamamlar. Varsayılan `--mode check` yalnızca
modelleri kontrol eder; test dosyası açmaz. `evaluate` onaylı nihai ölçümdür.
Dosya hash'i veya veri eşleşmesi hatasında kaynak dosyayı düzeltin; test
sonucunu iyileştirmek için model/parametre değiştirmeyin.

Önce model kimlikleri ve eğitim sözleşmesi doğrulanır. Sonra beş test
Parquet dosyasının tamamının hash'i kontrol edilir; bütün hash'ler geçmeden
hiçbir Parquet decode edilmez. X/y/context/anahtar/özellik sırası, test split'i,
time_group ve kronoloji kontrol edilir. Yalnız mevcut fit edilmiş ön işleme
ve modelle tahmin yapılır.

Çıktı: `results/gradient_boosting_final_test_v1/` (9 dosya):

- Senaryo başına `gradient_boosting_S1_test_predictions.csv` ve S2 eşdeğeri:
  station, timestamp, y_true, y_pred, true_level, predicted_level, split.
- Senaryo başına `*_test_24h.csv`: pencere ortalamaları, ortak saat sayısı ve uygunluk.
- Senaryo başına `*_test_error_groups.csv`: istasyon/saat/yıl-ay hata tablosu.
- `final_test_metrics.json`: saatlik/24 saatlik tüm metrikler, altı sınıf
  precision/recall/F1 ve matrisler; model/veri/protokol kimlikleri.
- `final_test_figures.png`: gerçek-tahmin ve karışıklık matrisi görselleri.
- `final_test_report.md`: gerçek test sonuçlarından otomatik üretilen GB özeti.

Mevcut çıktı dizini üzerine yazılmaz. Aynı test sonuçlarına bakarak arama
veya model seçimi açılmaz. GB çıktıları sonradan değişirse ortak karşılaştırma
arşiv CSV hash'i üzerinden reddedilir.

## Ekip tahminleri gelince ortak karşılaştırma

Diğer modellere ait kodları değiştirmeden, seçilmiş LR/RF/XGBoost modellerinin
S1/S2 test CSV'leri alınır. Dosyalar `station,timestamp,y_true,y_pred` içermeli;
GB'nin bütün onaylı test anahtarları ve gerçek hedefleriyle eşleşmelidir.
Ek `split` varsa yalnız test olmalıdır. Eksik tahmin NaN olabilir; sonsuz
reddedilir, sonlu negatif tahmin sıfıra kırpılır. Model-aile eşlemesi dosyayı
sağlayan kişiden doğrulanmalıdır; başka modellerin artifact kimliğini bu
araç bağımsız doğruladığını iddia etmez.

```powershell
python -m air_quality.models.gradient_boosting.final_evaluation --mode compare --lr-s1 "LR_S1_TEST.csv" --lr-s2 "LR_S2_TEST.csv" --rf-s1 "RF_S1_TEST.csv" --rf-s2 "RF_S2_TEST.csv" --xgb-s1 "XGB_S1_TEST.csv" --xgb-s2 "XGB_S2_TEST.csv"
```

Örnek yolları gerçek dosyalarla değiştirin. Her senaryoda dört ailenin tek
ortak sonlu saat maskesi kullanılır. Saatlik metrikler ve bütün gerçek/tahmin
24 saatlik ortalamaları aynı ortak saatlerden hesaplanır. Aynı pencere sonları,
ortak saat sayıları, uygunluk ve gerçek ortalamalar bütün modellerde eşit
olmalıdır. Eksik saatlerin model bazında sayıları raporlanır.

`results/gradient_boosting_team_test_v1/` içinde `team_test_comparison.csv`
ve `team_test_metrics.json` üretilir. %80 saatlik hedefi ve LR'ye göre
%10 RMSE azalması tam hassasiyetli değerlerle ölçülür; düşük sonuç aynen
raporlanır. LR RMSE=0 ise göreli azalma tanımsız bırakılır.
Bu işlem testten yeni bir model seçmez, eğitim/refit yapmaz.

## Tamamlanma sınırı

Kodun merge edilmesi gerçek testin çalıştırıldığı anlamına gelmez. Gerçek
model/veri dosyaları Git dışında kullanıcının bilgisayarındadır. İlk çalıştırma
sonrası GB final raporu ve çıktılar kontrol edilip teslim edilir. Tek başına
GB raporu tüm modellerin ortak maskesini veya LR karşılaştırmasını tamamlamaz.
Ekip CSV'leriyle son karşılaştırma, Berke'nin gerçek ekran bağlantı kontrolü
ve final rapor/sunum derlemesi kalan ekip teslimleridir.


## Gerçek nihai test tamamlandı

S1 ve S2'nin 61837'şer test gözleminde gerçek değerlendirmesi tamamlanmış
ve çıktıların metrikleri yeniden hesaplanarak doğrulanmıştır.
[Sabit GB nihai test sonuçları](gradient_boosting_final_results.md) raporunda
saatlik/24 saatlik sonuçlar ve yorumlar yer alır. Büyük tahmin/pencere CSV'leri
ayrı ZIP tesliminde, özet sonuçlar PR'da tutulur. Bu durum önceki gerçek
çalıştırmanın yerelde yapılacağı açıklamasını tamamlar.
Yeni model eğitimi veya refit yapılmamıştır. Ortak dört-model karşılaştırması
ilgili test CSV'leri gelene kadar açık kalır.
