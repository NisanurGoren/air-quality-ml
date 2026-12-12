# XGBoost gerçek veri eğitimi

S1 aynı saate ait ölçümleri ve takvim özelliklerini kullanır. S2 bunlara geçmiş saatlerden üretilen özellikleri ekler. Çalıştırıcı, varsayılan olarak `artifacts/s1_s2_modeling/02_preprocessed_data` altındaki ortak v5 Parquet paketini okur. S1 ve S2 için sırasıyla 35 ve 73 ham sütun bekler. Eğitim ve doğrulama sırasıyla 288.369 ve 61.823 satırdır.

Python 3.12 ve projenin `.venv` ortamını kullanın. Mevcut kurulum için README'deki bağımlılık yönergelerini izleyin. Parquet okuma için ayrıca PyArrow gerekir. Denetlenen yerel sürüm `26.0.1`; ortak requirements dosyalarında henüz tanımlı değil. Ortamı `./.venv/Scripts/python.exe -m pip check` ile denetleyin.

## Git Bash komutları

Komutları repo kökünden çalıştırın. Önce iki veri kontrolünü tamamlayın. Baseline ve tuning komutlarını sırayla, her biri için ayrı run ID ile çalıştırın. Run ID, senaryoyla eşleşen `xgboost_S1_` veya `xgboost_S2_` ön ekiyle başlamalı ve ardından harf, rakam, alt çizgi veya kısa çizgi içeren bir kimlik gelmelidir. Kimlik son ekinin ilk karakteri harf veya rakam olmalıdır.

Aşağıdaki dört eğitim komutu PR #15 notebook'uyla uyumlu sınıf eşiklerini ve 18/24 kapsamayı açıkça seçer. Bu seçenekler eğitimi ve CV skorunu etkilemez. Ekip karşılaştırması için sınıf ve ortak kapsama politikaları ayrıca onaylanmalıdır.

```bash
PYTHONPATH=src ./.venv/Scripts/python.exe -B -m air_quality.models.xgboost.run_real_data --scenario S1 --mode check
PYTHONPATH=src ./.venv/Scripts/python.exe -B -m air_quality.models.xgboost.run_real_data --scenario S2 --mode check
```

```bash
PYTHONPATH=src ./.venv/Scripts/python.exe -B -m air_quality.models.xgboost.run_real_data --scenario S1 --mode baseline --run-id xgboost_S1_common_baseline_v1 --random-state 42 --n-jobs 1 --class-policy shared_upper_inclusive --rolling-min-periods 18
PYTHONPATH=src ./.venv/Scripts/python.exe -B -m air_quality.models.xgboost.run_real_data --scenario S2 --mode baseline --run-id xgboost_S2_common_baseline_v1 --random-state 42 --n-jobs 1 --class-policy shared_upper_inclusive --rolling-min-periods 18
PYTHONPATH=src ./.venv/Scripts/python.exe -B -m air_quality.models.xgboost.run_real_data --scenario S1 --mode tune --run-id xgboost_S1_common_tuned_v1 --n-iter 12 --n-splits 3 --random-state 42 --n-jobs 1 --verbose 2 --class-policy shared_upper_inclusive --rolling-min-periods 18
PYTHONPATH=src ./.venv/Scripts/python.exe -B -m air_quality.models.xgboost.run_real_data --scenario S2 --mode tune --run-id xgboost_S2_common_tuned_v1 --n-iter 12 --n-splits 3 --random-state 42 --n-jobs 1 --verbose 2 --class-policy shared_upper_inclusive --rolling-min-periods 18
```

`check` model veya ön işleyici fit etmeden sözleşmeyi ve CV katlarını doğrular. Baseline dış train üzerinde çalışır. Tuning, 12 aday ve üç katla 36 kat eğitimi ve dış train üzerinde bir son fit planlar. Ortak `FoldPreprocessor` her CV katında yalnızca ilgili eğitim verisinden öğrenir ve `scale=False` kullanır. Dış validation, aday seçimi veya early stopping için kullanılmaz. Model CPU kullanır. CV paralelliği ve XGBoost iç iş parçacığı sayısı 1'dir. S1 ve S2 dönüşümleri CV sırasında kopyalar ve XGBoost çalışma belleği gerektirdiğinden seri çalıştırın, başlangıçta baseline kaynak kullanımını ölçün. RandomizedSearchCV kesildiğinde otomatik devam etmez.

## Çıktılar ve model teslimi

- `artifacts/<run_id>/model.joblib` ve `metadata.json` fit edilmiş tam Pipeline'ı ve deney kimliğini saklar.
- `artifacts/<run_id>/cv_results.csv` yalnızca tuning içindir.
- `results/metrics/<run_id>_validation.json` saatlik metrikleri ve seçildiyse 24 saatlik metrikleri içerir.
- `results/predictions/<run_id>_validation.csv` ortak `station,timestamp,y_true,y_pred,level_true,level_pred` şemasını kullanır. Yanındaki `<run_id>_validation_raw.csv` ham tahminleri saklar.

Mevcut çıktıların üzerine yazılmaz. Veri, artifact ve loglar yerel kalır. `results/` altındaki büyük tahminleri Git'e eklemeyin.

Streamlit, eğitimde saklanan senaryo ve ham kolon sırasına tam uyan, benzersiz alan adları olan bir DataFrame hazırlamalı. Hedef, satır anahtarları ve kalite metadata'sı girdiden ayrılmalı. İstasyon ve rüzgâr yönü kategorik, ölçümler ve türev girdileri sayısal olmalı. S2 için gereken geçmiş mevcut değilse tahmin üretilmemeli. Yalnızca güvenilen joblib artifact'i yüklenmeli. Pipeline'ın `predict()` çıktısı hamdır; arayüz değerlendirme ve seviye dönüşümünden önce `clip_zero` uygulamalı.

## Değerlendirme politikaları

Saatlik RMSE, MAE, MSE ve R² kırpılmış tahminlerden, tam hassasiyetle hesaplanır. Varsayılan `truncate_to_one_decimal`, bir ondalığa kesmeye eşdeğer `9.1, 35.5, 55.5, 125.5, 225.5` alt eşiklerini kullanır. `shared_upper_inclusive`, notebook gibi ondalık dönüşüm yapmadan `np.digitize(..., right=True)` ile `9.0, 35.4, 55.4, 125.4, 225.4` üst sınırlarını uygular. Örneğin `9.05` sırasıyla seviye 0 ve 1 olur. Saatlik PM2.5 seviyeleri resmi günlük AQI sayılmaz.

Ortak politika float64 eşikleriyle karşılaştırır. Float32 olarak saklanan `35.4`, `55.4` ve `125.4` değerleri temsil farkı nedeniyle ilgili float64 eşiklerini aşar. `225.4` değeri float32'de eşiğin altında kalır. Bu davranış notebook ile aynıdır. Ortak politika CSV'ye değerin hassasiyetini koruyan gösterim yazar. Yeniden okurken Pandas'ta `float_precision="round_trip"` kullanılabilir.

Rolling API'sinin varsayılanı 24/24'tür. CLI'da `--rolling-min-periods 18` veya `24` açıkça verilirse hesaplama açılır. Pencere istasyon ve aynı bölüm içinde `(t−24 saat, t]` aralığını kapsar. Her iki ortalama aynı eşleşmiş saatlerden hesaplanır ve negatif tahminler ortalama öncesinde sıfıra kırpılır. JSON geçerli pencere sayısını, toplam gözlemi ve kapsama oranını içerir. Seçenek verilmediğinde sonuç alanı `null` kalır. Kullanılan politikalar metrik JSON'una ve model metadata'sına yazılır. Sınıf karşılaştırması geçici olarak işaretlenir.

İstasyon ve saat metrikleri, sınıflar ve 24 saatlik metrikler saklanan saatlik CSV'den yeniden hesaplanabilir. Modeli yeniden fit etmek gerekmez. XGBoost eğitimi v5 doldurulmamış paket ve tam saat manifestolu CV kullanır. PR #15 notebook'unun `v6.6_locked_derived_order_audit` ön işleme sürümü, satır bazlı CV denetimi ve önceden doldurulmuş lag girdileri bu eğitim akışına taşınmadı. Zeynep'in tamamlanmış Gradient Boosting deneyleri kendi ön işleme ve CV sürümüyle korunur.

### Modeller arası ortak kapsama

Final karşılaştırmada her modelin saatlik tahminlerini aynı bölüm ve gerçek hedefle `station,timestamp` üzerinden birebir eşleştirin. Her modelde benzersiz ve aynı anahtar kümesini doğrulayın. Eksik tahminleri hizalanmış satırda eksik değerle temsil edin. Sıralamadan bağımsız olarak önce gerçek ölçümün ve tüm karşılaştırılan model tahminlerinin birlikte sonlu olduğu saatleri belirleyin. Aralık ortalamalarını bu ortak saatlerden hesaplayın. Sonra pencere geçerlilik maskelerini kesiştirin ve ortak geçerli pencere sayısı ile bölüm gözlem sayısına oranını raporlayın. Ayrı saatlerden hesaplanmış ortalamalara sonradan yalnızca ortak pencere maskesi uygulamak aynı örnek kapsamını sağlamaz. Modeller arası uygulama final değerlendirmeye bırakıldı.

Önce baseline ve tuned modelleri validation ile karşılaştırın. Nihai test açılmadan önce model ve parametreleri sabitleyin ve varsa yeniden fit protokolünü ekiple kararlaştırın. Validation veya test üzerinde Transformer fit etmeyin. Bu CLI nihai test bölümünü yüklemez. Nihai değerlendirme sonrasında hiperparametre seçimini yeniden açmayın.
