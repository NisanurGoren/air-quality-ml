# 07 — S1 / S2 Ön İşleme Hattı ve Devir-Teslim Özeti

Bu doküman, `notebooks/Beijing_Air_Quality_S1_S2_Analysis_v5_HatimCompliant_5.ipynb` kapsamında tamamlanan ön işleme adımlarını, üretilen veri çıktılarını ve mevcut proje durumunu özetler[cite: 7].

## 1. Uygulanan Ön İşleme Adımları

* **Gözlem Katmanı ve Kalite Bayrakları:** `data/interim/observations.csv` ve `data/interim/quality_flags.csv` okundu, saat formatında `datetime` parse edildi, `(station, datetime)` sırasına alındı ve anahtar uyumu doğrulandı. `quality_flags.csv` sütunları ile `target_observed` model girdilerinden hariç tutuldu[cite: 7].
* **Kronolojik Bölme ve Hedef Uygunluğu:** Tüm zaman kesimleri `train` (24.544 saat), `validation` (5.260 saat) ve `test` (5.260 saat) olarak kronolojik bölündü (`split_manifest.csv`). Uygunluk filtresi (`target_observed == 1` / `PM2.5` gözlenen satırlar) bölmeden **sonra** uygulanarak hedef değişken olan `PM2.5` yapay olarak doldurulmadan korundu[cite: 7].
* **Eğitime İzole Eksik Doldurma (`StationMedianImputer`):** Sayısal tahmin ediciler (`PM10`, `SO2`, `NO2`, `CO`, `O3`, `TEMP`, `PRES`, `DEWP`, `RAIN`, `WSPM`) yalnızca `train` bölmesinden öğrenilen istasyon medyanları (ve genel yedek medyan) ile dolduruldu; eksik `wd` değerleri `__MISSING__` kategorisine atandı ve `<column>_missing` göstergeleri korundu[cite: 7].
* **Takvim ve Fiziksel Özellikler:** Döngüsel saat/ay (`hour_sin`, `hour_cos`, `month_sin`, `month_cos`), `dayofweek`, `is_weekend`, `TEMP_DEWP_DIFF`, Magnus formülüyle bağıl nem (`RH`) ve rüzgar yönü/hızından `wind_u`, `wind_v` (`__MISSING__` için `0.0` vektör + `wd_missing` bayrağı) üretildi[cite: 7].
* **S1 ve S2 Senaryoları:**
  * **S1 (Anlık):** Aynı saate ($t$) ait istasyon, `wd`, doldurulmuş sayısal tahmin ediciler, eksiklik bayrakları ve takvim/fiziksel özellikleri içerir[cite: 7].
  * **S2 (Anlık + Nedensel Geçmiş):** S1 özelliklerine ek olarak aynı istasyonun kesinlikle daha erken saatlerinden ($t-k$) üretilen `lag_1`, `lag_3`, `PM2.5_lag_1..24` (ve `*_missing`), kayan pencere (`PM2.5_roll_mean_*`, `PM2.5_roll_std_*` for 3/6/12/24 saat) ve `PM2.5_diff_1_2` özelliklerini içerir; gecikme boşlukları yalnızca eğitim medyanlarıyla tamamlanır[cite: 7].
* **Kodlama ve Ölçekleme:** `station` ve `wd` için `OneHotEncoder` (`handle_unknown='ignore'`) ile `StandardScaler` yalnızca `train` üzerinde `fit` edilip `validation` ve `test` setlerine uygulandı[cite: 7].

## 2. Üretilen Çıktılar (`artifacts/s1_s2_modeling/02_preprocessed_data/`)

* **Bölme ve Kapsam CSV'leri:** `split_manifest.csv`, `split_coverage_summary.csv`, `station_split_coverage.csv`[cite: 7]
* **Doldurma Denetim Kayıtları:** `fitted_station_medians_train.csv`, `imputation_provenance.json`[cite: 7]
* **Hedefler:** `y_train.parquet`, `y_val.parquet`, `y_test.parquet`[cite: 7]
* **S1 ve S2 Özellik Matrisleri:** `S1_X_train.parquet`, `S1_X_val.parquet`, `S1_X_test.parquet` ve `*_scaled.parquet` sürümleri ile `S2_*` karşılıkları[cite: 7]
* **Ön İşleyici Nesneleri:** `S1_preprocessors.joblib`, `S2_preprocessors.joblib`[cite: 7]

## 3. Mevcut Durum ve Sonraki Adım

* **Ön işleme kapsamı tamamlandı:** Sızıntısız veri hazırlığı ve `02_preprocessed_data/` çıktıları hazır[cite: 7].
* **Sonraki aşama:** Model eğitimi/değerlendirme (`03_model_results/` altındaki referans çıktılar ve model defteri/scriptleri) ve arayüz entegrasyonu[cite: 7].