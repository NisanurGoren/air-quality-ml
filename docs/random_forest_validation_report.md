# Random Forest doğrulama karşılaştırması

Bu rapor, kaydedilmiş dört Random Forest deneyinin validation tahminlerini
doğrular, her senaryoda tam hassasiyetli validation RMSE'si en düşük modeli
seçer ve grafik/karşılaştırma dosyaları üretir. Eğitim, yeniden tahmin, model
yükleme ve test verisine erişim yapılmaz. Kaydedilmiş deney çıktıları girdi
olarak korunur.

## Sonuçlar

| Senaryo | Mod | Validation RMSE | MAE | R² | Arama CV RMSE |
|---|---|---:|---:|---:|---:|
| S1 | Baseline | 23.148891825682306 | 12.48711892403608 | 0.9199180348174 | — |
| S1 | Tuned | 23.50296298457875 | 12.536752385314331 | 0.9174495311381465 | 24.72139724577947 |
| S2 | Baseline | 14.517135370213616 | 5.812766859450608 | 0.9685053951192066 | — |
| S2 | Tuned | 14.501225581765972 | 5.818013307359839 | 0.96857438916211 | 13.530542477624772 |

Seçim, dış validation kümesindeki yuvarlanmamış RMSE'nin en küçüğüne göre
yapılır; eşitlikte baseline tercih edilir. Buna göre S1 baseline, S2 tuned
seçilmiştir. S1 tuning sonucu baseline'dan 0.3540711588964456 RMSE daha
kötüdür. S2 tuned sonucu baseline'dan 0.01590978844764379 RMSE daha iyidir;
bu küçük fark istatistiksel anlamlılık kanıtı değildir. Validation sonuçları
nihai test performansı olarak yorumlanmamalıdır.

## Tuning kayıtları

İki tuning koşusu da `RandomizedSearchCV` ile 12 adayı, tam train saat
manifestosu üzerinde `TimeSeriesSplit(n_splits=3, gap=0)` kullanarak
değerlendirdi: her aramada 36 CV fit ve bir refit. Arama `n_jobs=2`, Random
Forest iç paralelliği `n_jobs=1`, seed `42`; aday optimizasyon metriği clipped
RMSE'nin negatifidir. CV katlarında ön işleme yalnızca ilgili fold train
bölümüne fit edilir. Validation/test verisi aday seçimine girmez.

Baseline modellerinin ikisinde de kullanılan parametreler: `n_estimators=120`,
`max_depth=18`, `min_samples_leaf=5`, `min_samples_split=2`,
`max_features=0.7`, `max_samples=None`, `random_state=42`, `n_jobs=1`;
diğer estimator seçenekleri scikit-learn varsayılanlarıdır.

Tuning arama uzayı:
`n_estimators=[80, 120, 160]`, `max_depth=[12, 18, 24]`,
`min_samples_leaf=[2, 5, 10]`, `min_samples_split=[2, 5, 10]`,
`max_features=[0.5, 0.7, 1.0]`, `max_samples=[0.7, 0.85, None]`.

| Senaryo | En iyi parametreler |
|---|---|
| S1 | `n_estimators=160`, `max_depth=18`, `min_samples_leaf=10`, `min_samples_split=2`, `max_features=0.7`, `max_samples=0.7` |
| S2 | `n_estimators=80`, `max_depth=18`, `min_samples_leaf=5`, `min_samples_split=2`, `max_features=1.0`, `max_samples=None` |

Arama süresi `RandomizedSearchCV.fit` çağrısının tamamını kapsar; dolayısıyla
refit de dahildir. S1 toplam arama süresi **2536.756507699989 saniye**, S2
toplamı **4434.870669700002 saniyedir**. Baseline parametre birleşimi 12
tuning adayı arasında yoktur; dolayısıyla bu aramalardan baseline'ın CV
performansı hakkında çıkarım yapılamaz.

## S2 kullanım koşulu

S2, istasyon bazında geçmiş ölçümlerden üretilen lag/rolling özelliklerini
kullanır. S2 yalnızca bu geçmiş gözlemlerin tahmin anında mevcut olduğu
kullanımda seçilmelidir; gerekli geçmiş yoksa S2 tahmini uygun değildir.
Buradaki validation seçimi, bu operasyonel erişilebilirlik varsayımını
doğrulamaz.

Bir sonraki aşama, ortak değerlendirme protokolü kesinleştirildikten sonra
seçilen pipeline'larla nihai test değerlendirmesidir.

## Üretilen dosyalar

Varsayılan çıktı klasörü `results/figures/random_forest_common_validation_v1`
olup beş adet 300 DPI PNG, `validation_comparison.csv`,
`model_selection.json` ve giriş dosyalarının SHA-256/byte boyutu kaydını içeren
`report_sources.json` üretir. Harici giriş yolları raporda yerel mutlak yol
olarak yazılmaz. Mevcut çıktı klasörünün üzerine yazılmaz.

Repo kökünde PowerShell:

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -B -m air_quality.models.random_forest.validation_report `
    --results-dir results `
    --artifacts-dir artifacts `
    --output-dir results/figures/random_forest_common_validation_v1 `
    --station Aotizhongxin
```

Komut yalnızca kayıtlı metadata, validation metrikleri/tahminleri, CV
sonuçları, kaynak dosyalarının hash/boyutlarını ve ön işleyici kaynak kodunu
okur. Pipeline'ları deserialize etmez; yeniden eğitim/tahmin yapmaz ve
Parquet, test verisi veya hedeflerini açmaz. Başka bir istasyon için
`--station` kullanılabilir.
