# Gradient Boosting gerçek veri entegrasyonu

Yalnızca Gradient Boosting kapsamındaki yeni dosyaları ekler. Ortak veri
dosyaları ve diğer modeller değiştirilmez. Bağımlılıklar: mevcut sklearn,
numpy, pandas, joblib ve yerel Parquet okuyucusu pyarrow.

## Veri sözleşmesi

`artifacts/s1_s2_modeling/02_preprocessed_data` altında
`air_quality_s1_s2_v5_unimputed_pretransform_contract` sürümü beklenir.
Train ve validation için X, y, keys ve full_context okunur. Özellik sırası,
özellik özeti, hedef eşleşmesi, bağlam eşleşmesi ve split manifesti kontrol
edilir. Sonra X/y/keys birlikte datetime/station sırasına getirilir.
Test Parquet dosyaları bu araçta hiç okunmaz. Manifestin test dönemi bilgisi
yalnızca kronolojik ayrımı doğrulamak için kullanılır.

## Ön işleme ve arama

FoldPreprocessor, PR #5'in 9b356dc7 sürümündeki fit_transform_fold
fonksiyonunun ölçeklemesiz fit/transform uyarlamasıdır. Aynı gerçek S1/S2
satırlarında ortak fonksiyonla sayısal çıktı eşitliği doğrulanmıştır.
Sayısal ölçümler ve ek özellikler fold eğitim istasyon medyanları/genel
medyanıyla doldurulur. RH ve güncel rüzgar özellikleri yeniden hesaplanır;
ham nedensel geçmiş sütunları korunur ve boşlukları eğitim medyanıyla
doldurulur. Kodlayıcı yalnızca fit girdisinden öğrenir. Tümü eksik bir
eğitim özelliği varsa keyfi sıfır atamak yerine hata verir.

Ortak notebook yordamı doğrudan import edilemediği için uyarlama bu modelin
klasöründedir. Ortak ön işleme değişirse bu uyarlamanın eşitlik kontrolü
yenilenmelidir. Gecikmelerin geçmiş gerçek PM2.5 ölçümlerine erişilebildiği
varsayımı manifestten gelir. Bu, geçmiş ölçümlerin her saat elde olduğu
senaryodur; çok adımlı, kendi tahminleriyle ilerleyen tahmin değildir.

Var olan tuning.py değiştirilmez; onun hourly_time_splits yordamı kullanılır.
Gerçek veri komutunda RandomizedSearchCV pipeline içinde çalışır ve hem CV
puanında hem doğrulama çıktısında ortak sıfıra kırpma politikasını uygular.
CV ortalama fold RMSE'siyle seçilir; test verisiyle seçim yapılmaz.

## PowerShell

Önce yalnızca kontrol (eğitim yapmaz):

```powershell
$env:PYTHONPATH = "src"
python -W error::DeprecationWarning -m unittest discover -s tests -p "test_gradient_boosting*.py" -v
python -m air_quality.models.gradient_boosting.run_real_data --scenario S1
python -m air_quality.models.gradient_boosting.run_real_data --scenario S2
```

Sonra başlangıç eğitimi (varsayılan 100 ağaç, tam eğitim verisi):

```powershell
python -m air_quality.models.gradient_boosting.run_real_data --scenario S1 --mode baseline --run-id gradient_boosting_S1_baseline_v1
python -m air_quality.models.gradient_boosting.run_real_data --scenario S2 --mode baseline --run-id gradient_boosting_S2_baseline_v1
```

Arama, başlangıç çıktıları kontrol edildikten sonra:

```powershell
python -m air_quality.models.gradient_boosting.run_real_data --scenario S1 --mode tune --n-iter 12 --run-id gradient_boosting_S1_tuned_v1
python -m air_quality.models.gradient_boosting.run_real_data --scenario S2 --mode tune --n-iter 12 --run-id gradient_boosting_S2_tuned_v1
```

Arama 12 aday x 3 kat + yeniden fit nedeniyle uzun sürebilir. `--gap-hours`
varsayılan 0'dır; yalnızca ortak protokol kararıyla değiştirin. Çıktılar
üzerine yazılmaz; yeniden deney için yeni run-id verin.

## Çıktılar ve doğrulama sınırı

- `artifacts/<run_id>/pipeline.joblib`: ön işleme + model.
- Aynı klasörde metadata.json, arama yapıldıysa cv_results.csv.
- `results/metrics/<run_id>_validation.json`: metrikler, veri sürümü,
  özellik sırası, parametreler, kaynak dosya hashleri ve ortam sürümleri.
- `results/predictions/<run_id>_validation.csv`: satır anahtarlarıyla y_true/y_pred.

Arama modu training_seconds değeri CV ve yeniden eğitimin toplam süresidir;
baseline modunda tek eğitim süresidir. Seviye etiketleri/grafikler bu adımın
kapsamında değildir. Veriler ve eğitilmiş modeller commit edilmez.

Kontrol ortamında 21 Gradient Boosting testi ve gerçek train/validation
sözleşme kontrolleri geçti. Kontrol ortamı sklearn 1.8.0; ekibin sabitlenmiş
sürümünde yerel kontroller de çalıştırılmalıdır. Tam veri modeli ve nihai
test değerlendirmesi bu paketin hazırlanması sırasında çalıştırılmadı.
