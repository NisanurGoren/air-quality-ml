# Gradient Boosting özellik önemi

Yalnızca yerelde üretilen güvenilir iki arama pipeline'ını okur:
`artifacts/gradient_boosting_S1_common_tuned_v1/pipeline.joblib` ve S2
karşılığı; aynı klasörlerdeki metadata.json kayıtlarıyla eşleştirir.
Eğitim, tahmin veya test verisi okuması yapmaz. Protokol değişikliklerini
beklemeden mevcut deneylerin analizine olanak verir.

## Çalıştırma

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -p "test_gradient_boosting*.py" -v
python -m air_quality.models.gradient_boosting.feature_importance
```

Çıktı: `results/figures/gradient_boosting_common_importance_v1`.

- S1/S2 dönüştürülmüş özelliklerin önem CSV'leri.
- S1/S2 ham değişkenlere gruplanmış önem CSV'leri.
- Her senaryoda en önemli 15 grubun 300 DPI PNG grafiği.
- Kaynak model/metadata hashleri ve veri/ön işleme sürümleri (JSON).

Çıktı klasörü zaten varsa üzerine yazılmaz. Yeni `--output-dir` verilebilir.
Kayıtlı modeller değiştirilmez; kullanılan ön işleme sınıfları korunmalıdır.

## Yorumlama sınırı

Bu, GradientBoostingRegressor.feature_importances_ üzerinden hesaplanan
eğitim içi impurity azaltımıdır. Değişkenin neden-sonuç etkisini veya
bağımsız doğrulama katkısını kanıtlamaz. Korelasyonlu değişkenler önemi
paylaşabilir; çok sayıda bölünme seçeneği olan değişkenlere eğilim olabilir.
Permütasyon önemi ve SHAP ile aynı analiz değildir; bunlar ayrı adımlardır.

station ve wd için one-hot sütunları kendi ham değişkenlerine toplanır.
wd_missing, wd grubuna yanlışlıkla dahil edilmez. Ham sayısal özellikler,
lag'ler ve rolling özellikler ayrı tutulur. Grafik sonuçları mevcut kayıtlı
protokolün modellerini açıklar; yeni ortak protokolle eşdeğerlik iddiası yoktur.
