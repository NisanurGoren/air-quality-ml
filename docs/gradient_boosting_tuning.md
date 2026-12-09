# Gradient Boosting parametre araması

Bu değişiklik yalnızca Gradient Boosting sorumlusunun kapsamındadır.
Ortak veri ayrımını veya diğer modelleri değiştirmez.

## Kullanım

Ortak manifestteki eğitim dönemi için X_train, y_train ve timestamp_train
aynı satır sırasında hazırlanmalıdır. Satırlar zamana göre sıralanmalı;
aynı saatin tüm istasyonları birlikte kalmalıdır. S1 ve S2 ayrı çalıştırılır.

```python
from air_quality.models.gradient_boosting.tuning import tune_model
from air_quality.models.gradient_boosting.exports import save_validation_outputs
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

search = tune_model(
    X_train, y_train, timestamp_train,
    preprocessor=unfitted_preprocessor,
    n_iter=12, n_splits=3, n_jobs=1,
)
model = search.best_estimator_
predictions = model.predict(X_val)
mse = float(mean_squared_error(y_val, predictions))
metrics = {
    "rmse": mse ** 0.5,
    "mse": mse,
    "mae": float(mean_absolute_error(y_val, predictions)),
    "r2": float(r2_score(y_val, predictions)),
}
save_validation_outputs(
    run_id="gradient_boosting_S1_tuned_v1",
    metrics=metrics, metadata=validation_metadata,
    y_true=y_val, y_pred=predictions,
)
print(search.best_params_)
print("CV RMSE:", -search.best_score_)
```

`unfitted_preprocessor`, veri ekibinin henüz fit edilmemiş sklearn uyumlu
dönüştürücüsüdür. Hiçbir öğrenilen dönüşüm gerekmeyen, sonlu sayısal
girdilerde `preprocessor=None` kullanılabilir. Tüm eğitim dönemine fit
edilmiş doldurma/ölçekleme çıktıları CV'ye verilmez. Her CV katı kendi
ön işlemesini öğrenir. Çağıranın X/y/zaman sıra eşleşmesini ve gecikmeli
özelliklerin yalnızca geçmişten üretilmesini sağlaması gerekir.

Arama eğitim dönemi içinde negatif RMSE ile seçim yapar. `best_estimator_`
tüm eğitim dönemine yeniden fit edilmiş Pipeline'dır. Doğrulama performansı
ayrıca raporlanır; test verisi yalnızca nihai değerlendirmede açılır.
`best_params_` anahtarları `model__` öneki taşır. Özel arama uzayı verilirken
öneksiz model parametreleri kullanılır.

Varsayılan 12 aday × 3 kat ve son yeniden eğitim toplam 37 fit çalıştırır.
420 bin satırda uzun sürebilir; ilk entegrasyonda daha küçük bir arama
uzayı kullanılabilir. `gap_hours` isteğe bağlı gerçek saat boşluğudur;
ortak deney protokolü kesinleşince seçilir, otomatik olarak gecikme
uzunluğuna eşitlenmez.

Pipeline'ı `joblib.dump` ile ön işlemesiyle birlikte kaydedin. Mevcut
`save_model`/`load_model` yardımcıları yalnızca çıplak GradientBoostingRegressor
içindir. Veri sürümü, özellik sırası, senaryo, en iyi parametreler ve
bağımlılık sürümleri gerçek veri deneyinde ayrıca kaydedilmelidir.

## Kontrol

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v
```

Sentetik testler altyapıyı doğrular; gerçek PM2.5 başarısını göstermez.
