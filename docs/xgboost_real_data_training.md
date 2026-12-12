# XGBoost gerçek veri eğitimi

S1 aynı saate ait ölçümleri ve takvim özelliklerini kullanır. S2 bunlara geçmiş saatlerden üretilen özellikleri ekler. Çalıştırıcı, varsayılan olarak `artifacts/s1_s2_modeling/02_preprocessed_data` altındaki ortak v5 Parquet paketini okur. S1 ve S2 için sırasıyla 35 ve 73 ham sütun bekler. Eğitim ve doğrulama sırasıyla 288.369 ve 61.823 satırdır.

Python 3.12 ve projenin `.venv` ortamını kullanın. Mevcut kurulum için README'deki bağımlılık yönergelerini izleyin. Parquet okuma için ayrıca PyArrow gerekir. Denetlenen yerel sürüm `26.0.1`; ortak requirements dosyalarında henüz tanımlı değil. Ortamı `./.venv/Scripts/python.exe -m pip check` ile denetleyin.

## Git Bash komutları

Komutları repo kökünden çalıştırın. Önce iki veri kontrolünü tamamlayın. Baseline ve tuning komutlarını sırayla, her biri için ayrı run ID ile çalıştırın. Run ID, senaryoyla eşleşen `xgboost_S1_` veya `xgboost_S2_` ön ekiyle başlamalı ve ardından harf, rakam, alt çizgi veya kısa çizgi içeren bir kimlik gelmelidir. Kimlik son ekinin ilk karakteri harf veya rakam olmalıdır.

```bash
PYTHONPATH=src ./.venv/Scripts/python.exe -B -m air_quality.models.xgboost.run_real_data --scenario S1 --mode check
PYTHONPATH=src ./.venv/Scripts/python.exe -B -m air_quality.models.xgboost.run_real_data --scenario S2 --mode check
```

```bash
PYTHONPATH=src ./.venv/Scripts/python.exe -B -m air_quality.models.xgboost.run_real_data --scenario S1 --mode baseline --run-id xgboost_S1_common_baseline_v1 --random-state 42 --n-jobs 1
PYTHONPATH=src ./.venv/Scripts/python.exe -B -m air_quality.models.xgboost.run_real_data --scenario S2 --mode baseline --run-id xgboost_S2_common_baseline_v1 --random-state 42 --n-jobs 1
PYTHONPATH=src ./.venv/Scripts/python.exe -B -m air_quality.models.xgboost.run_real_data --scenario S1 --mode tune --run-id xgboost_S1_common_tuned_v1 --n-iter 12 --n-splits 3 --random-state 42 --n-jobs 1 --verbose 2
PYTHONPATH=src ./.venv/Scripts/python.exe -B -m air_quality.models.xgboost.run_real_data --scenario S2 --mode tune --run-id xgboost_S2_common_tuned_v1 --n-iter 12 --n-splits 3 --random-state 42 --n-jobs 1 --verbose 2
```

`check` model veya ön işleyici fit etmeden sözleşmeyi ve CV katlarını doğrular. Baseline dış train üzerinde çalışır. Tuning, 12 aday ve üç katla 36 kat eğitimi ve dış train üzerinde bir son fit planlar. Ortak `FoldPreprocessor` her CV katında yalnızca ilgili eğitim verisinden öğrenir ve `scale=False` kullanır. Dış validation, aday seçimi veya early stopping için kullanılmaz. Model CPU kullanır. CV paralelliği ve XGBoost iç iş parçacığı sayısı 1'dir. S1 ve S2 dönüşümleri CV sırasında kopyalar ve XGBoost çalışma belleği gerektirdiğinden seri çalıştırın, başlangıçta baseline kaynak kullanımını ölçün. RandomizedSearchCV kesildiğinde otomatik devam etmez.

## Çıktılar ve model teslimi

- `artifacts/<run_id>/model.joblib` ve `metadata.json` fit edilmiş tam Pipeline'ı ve deney kimliğini saklar.
- `artifacts/<run_id>/cv_results.csv` yalnızca tuning içindir.
- `results/metrics/<run_id>_validation.json` saatlik metrikleri içerir.
- `results/predictions/<run_id>_validation.csv` ortak `station,timestamp,y_true,y_pred,level_true,level_pred` şemasını kullanır. Yanındaki `<run_id>_validation_raw.csv` ham tahminleri saklar.

Mevcut çıktıların üzerine yazılmaz. Veri, artifact ve loglar yerel kalır. `results/` altındaki büyük tahminleri Git'e eklemeyin.

Streamlit, eğitimde saklanan senaryo ve ham kolon sırasına tam uyan, benzersiz alan adları olan bir DataFrame hazırlamalı. Hedef, satır anahtarları ve kalite metadata'sı girdiden ayrılmalı. İstasyon ve rüzgâr yönü kategorik, ölçümler ve türev girdileri sayısal olmalı. S2 için gereken geçmiş mevcut değilse tahmin üretilmemeli. Yalnızca güvenilen joblib artifact'i yüklenmeli. Pipeline'ın `predict()` çıktısı hamdır; arayüz değerlendirme ve seviye dönüşümünden önce `clip_zero` uygulamalı.

Saatlik RMSE, MAE, MSE ve R² kırpılmış tahminlerden, tam hassasiyetle hesaplanır. XGBoost'un geçici bir ondalığa kesme kuralıyla üretilen saatlik sınıflar resmi günlük AQI sayılmaz. Ortak 18/24 kapsama kararı beklenirken yerel rolling API'si bir bölümde 24 eşleşmiş saat arar. İstasyon ve saat metrikleri ile 24 saatlik değerlendirme, saklanan validation CSV'sinden sırasıyla `evaluate_by_station_and_hour()` ve `evaluate_rolling_averages()` ile daha sonra hesaplanabilir.

Önce baseline ve tuned modelleri validation ile karşılaştırın. Nihai test açılmadan önce model ve parametreleri sabitleyin ve varsa yeniden fit protokolünü ekiple kararlaştırın. Validation veya test üzerinde Transformer fit etmeyin. Bu CLI nihai test bölümünü yüklemez. Nihai değerlendirme sonrasında hiperparametre seçimini yeniden açmayın.
