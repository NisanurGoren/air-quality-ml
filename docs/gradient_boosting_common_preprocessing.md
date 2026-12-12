# Gradient Boosting: PR #11 ortak ön işleme uyumu

Bu değişiklik yalnızca Gradient Boosting modelinin ön işleme bağlantısını
günceller. Ortak notebook'a, veri dosyalarına veya diğer modellere dokunmaz.

Kaynak: PR #11, commit `3a1fac5ca5b65a0780bf934e8da36b54c019d754`,
`notebooks/Beijing_Air_Quality_S1_S2_Analysis.ipynb` içindeki FoldPreprocessor.
Yeni yerel sınıf CommonFoldPreprocessor aynı dönüşüm mantığını uygular.
Constructor parametrelerini kopyalamadan saklar; böylece sklearn.clone ve
RandomizedSearchCV çalışır. Numeric predictor sabitleri açıkça tanımlıdır.

## Değişen davranış

RH, TEMP_DEWP_DIFF ve rüzgar özellikleri ham ölçümlerden türetilir; eksik
sayısal değerler fold eğitim istasyon medyanı, genel medyan ve gerekirse
ortak sınıftaki sıfır yedeğiyle tamamlanır. Öğrenilen durum validation'a fit
edilmez. Ağaç modeli için scale=False kullanılır. CV puanlaması negatifleri
sıfıra kırpan, yuvarlanmamış RMSE olarak kalır; yalnızca sunumda yuvarlanır.

Eski data_integration.FoldPreprocessor değiştirilmez. Önceki joblib modelleri
aynı sınıfla yüklenmeye devam eder. Mevcut baseline_v1 JSON/CSV/model dosyaları
silinmez veya değiştirilmez; eski ön işleme deneyini temsil ederler.
Yeni koşuların metaverisinde preprocessing_version ve kaynak commit bulunur.

## Kontrol ve yeni başlangıç eğitimleri

```powershell
$env:PYTHONPATH = "src"
python -W error::DeprecationWarning -m unittest discover -s tests -p "test_gradient_boosting*.py" -v
python -m air_quality.models.gradient_boosting.run_real_data --scenario S1
python -m air_quality.models.gradient_boosting.run_real_data --scenario S2
```

Kontroller geçince aynı ön işlemeyle başlangıç ve arama karşılaştırması için
yeni koşu kimlikleri kullanılır:

```powershell
python -m air_quality.models.gradient_boosting.run_real_data --scenario S1 --mode baseline --run-id gradient_boosting_S1_common_baseline_v1
python -m air_quality.models.gradient_boosting.run_real_data --scenario S2 --mode baseline --run-id gradient_boosting_S2_common_baseline_v1
```

Başlangıç sonuçlarından sonra arama:

```powershell
python -m air_quality.models.gradient_boosting.run_real_data --scenario S1 --mode tune --n-iter 12 --run-id gradient_boosting_S1_common_tuned_v1
python -m air_quality.models.gradient_boosting.run_real_data --scenario S2 --mode tune --n-iter 12 --run-id gradient_boosting_S2_common_tuned_v1
```

Arama 12 aday x 3 CV katı ve en iyi modelin yeniden eğitimini içerir;
başlangıç eğitiminden uzun sürer. Test Parquet dosyaları açılmaz.
Önceki entegrasyon belgesindeki eski sınıf açıklaması baseline_v1 deneyleri
için geçerlidir; yeni deneylerde bu belge esas alınır.

Bu uyarlama kaynak commit'e sabittir. Ortak notebook değişirse eşitlik
kontrolü yeniden yapılmalıdır. Eğitim verisindeki yalnızca geçmişten
türetilmiş lag/rolling sütunları ve mevcut S1/S2 veri sözleşmesi korunur.
