# Random Forest Streamlit Inference Integration

## Selected models

| Senaryo | Run ID | Pipeline | Metadata |
|---|---|---|---|
| S1 | `random_forest_S1_common_baseline_v1` | `artifacts/random_forest_S1_common_baseline_v1/pipeline.joblib` | `artifacts/random_forest_S1_common_baseline_v1/metadata.json` |
| S2 | `random_forest_S2_common_tuned_v1` | `artifacts/random_forest_S2_common_tuned_v1/pipeline.joblib` | `artifacts/random_forest_S2_common_tuned_v1/metadata.json` |

Required four artifacts:

| Dosya | Boyut (bayt) | SHA-256 |
|---|---:|---|
| `artifacts/random_forest_S1_common_baseline_v1/pipeline.joblib` | 310198991 | `9f73ff1d8f42976e9d4a69bbcbb5dce08f42d0731ba47bf7441b6f4a21f04b54` |
| `artifacts/random_forest_S1_common_baseline_v1/metadata.json` | 4814 | `1232c9f74b876ec39eb6c7ae11f23191147245c15862a0d0d23182b558686d9c` |
| `artifacts/random_forest_S2_common_tuned_v1/pipeline.joblib` | 160652495 | `53825bebcf7eaad7d06745fb8acc4cc85c9bb9dd378e917695e96d7f67454058` |
| `artifacts/random_forest_S2_common_tuned_v1/metadata.json` | 10966 | `a6e64461aca732f8ef07f695c794e89665bd471dd9399eb8ad0ab132c91b5565` |

Kayıtlı sürümler: Python `3.12.10`, numpy `2.5.5`, pandas `2.3.3`,
scikit-learn `1.9.1`, joblib `1.6.0`, pyarrow `26.0.1`.

## Feature contracts

`required_features("S1", repository_root=...)` 35 sıra korunmuş ham sütun
döndürür. Metadata SHA-256 ve seçim kaydı doğrulanır; büyük pipeline okunmaz:

```text
station, wd, PM10, SO2, NO2, CO, O3, TEMP, PRES, DEWP, RAIN, WSPM,
PM10_missing, SO2_missing, NO2_missing, CO_missing, O3_missing,
TEMP_missing, PRES_missing, DEWP_missing, RAIN_missing, WSPM_missing,
month, hour, dayofweek, is_weekend, hour_sin, hour_cos, month_sin,
month_cos, TEMP_DEWP_DIFF, RH, wd_missing, wind_u, wind_v
```

`required_features("S2", repository_root=...)` 73 sıra korunmuş ham sütun
döndürür:

```text
station, wd, PM10, SO2, NO2, CO, O3, TEMP, PRES, DEWP, RAIN, WSPM,
PM10_missing, SO2_missing, NO2_missing, CO_missing, O3_missing,
TEMP_missing, PRES_missing, DEWP_missing, RAIN_missing, WSPM_missing,
month, hour, dayofweek, is_weekend, hour_sin, hour_cos, month_sin,
month_cos, TEMP_DEWP_DIFF, RH, wd_missing, wind_u, wind_v,
PM10_lag_1, PM10_lag_3, SO2_lag_1, NO2_lag_1, NO2_lag_3,
CO_lag_1, CO_lag_3, O3_lag_1, TEMP_lag_1, PRES_lag_1, DEWP_lag_1,
RAIN_lag_1, WSPM_lag_1, WSPM_lag_3, wind_u_lag_1, wind_v_lag_1,
RH_lag_1, PM2.5_lag_1, PM2.5_lag_1_missing, PM2.5_lag_2,
PM2.5_lag_2_missing, PM2.5_lag_3, PM2.5_lag_3_missing,
PM2.5_lag_6, PM2.5_lag_6_missing, PM2.5_lag_12,
PM2.5_lag_12_missing, PM2.5_lag_24, PM2.5_lag_24_missing,
PM2.5_roll_mean_3, PM2.5_roll_std_3, PM2.5_roll_mean_6,
PM2.5_roll_std_6, PM2.5_roll_mean_12, PM2.5_roll_std_12,
PM2.5_roll_mean_24, PM2.5_roll_std_24, PM2.5_diff_1_2
```

S2 geçmiş PM2.5 ölçümleri v5 sözleşmesiyle arayüz tarafından hazırlanmalıdır.
Modül geçmişi tahminlerden oluşturmaz, sıfırlamaz veya otomatik uydurmaz.
Hazırlanmış özelliklerden gerçek geçmiş gözlemlerin mevcut olması bağımsız olarak
doğrulanamaz; bu nedenle veri kaynağının geçmişi sağlayabildiği açıkça
belgelendirilmelidir.

## Streamlit use

```python
import streamlit as st
from air_quality.models.random_forest.inference import load_predictor

@st.cache_resource
def get_predictor(scenario):
    return load_predictor(scenario, repository_root=".")

scenario = st.selectbox("Senaryo", ["S1", "S2"])
try:
    predictor = get_predictor(scenario)
    features = predictor.required_features
except (ValueError, TypeError, FileNotFoundError) as error:
    st.error(f"Model yüklenemedi: {error}")
    st.stop()
```

Tekil tahmin:

```python
row = {name: ... for name in predictor.required_features}
try:
    result = predictor.predict_one(row)
except (ValueError, TypeError) as error:
    st.error(f"Tahmin üretilemedi: {error}")
    st.stop()
# {"scenario": "S1", "run_id": "...", "pm25_raw": float,
#  "pm25_clip_zero": float, "unit": "µg/m³"}
```

Toplu tahmin:

```python
import pandas as pd

frame = pd.DataFrame(rows, columns=predictor.required_features)
# DataFrame sütun sırası zorunlu değildir; predict_batch metadata sırasını korur.
try:
    output = predictor.predict_batch(frame)
except (ValueError, TypeError) as error:
    st.error(f"Tahmin üretilemedi: {error}")
    st.stop()
# index korunur; pm25_raw ve pm25_clip_zero alanları vardır.
```

Tahmin yükleme hataları `ValueError`, `TypeError` veya `FileNotFoundError`
olarak görünür. Joblib deserializasyonu yalnızca doğrulama tamamlandıktan sonra
`artifacts/` altındaki güvenilir proje dosyaları için yapılır. Streamlit'e
yüklenen model dosyasını deserialize etmeyin.

Teslim ZIP'ini proje köküne çıkarın; mevcut `artifacts/` yapısını koruyarak dört
dosyayı güncelleyin. Artifact değişiminden sonra Streamlit resource cache'ini
`get_predictor.clear()` ile temizleyin veya uygulamayı yeniden başlatın.

Model yüklemeden önce sabit S1/S2 run ID ve artifact SHA-256 değerleri,
provenance kaydı, seçim metadata'sının metadata ile tutarlılığı, çalışma
ortamının sürümleri ve import edilen FoldPreprocessor kaynak hash'i doğrulanır.
Validation kontrolü ayrıca CSV provenance hash'ini, tam girdi hash kümesini,
anahtar bütünlüğünü, hedefleri ve kırpılmış tahminleri denetler.

## Output and limitations

- `pm25_raw`: kayıtlı pipeline'ın ham tahmini.
- `pm25_clip_zero`: yalnızca `np.clip(y_pred, 0.0, None)` uygulamasıdır.
- Birim: `µg/m³`.
- Model sınıf veya AQI üretmez.
- Saatlik tahmin resmi günlük AQI değildir.
- Ortak hava kalitesi sınıfı ve 24 saatlik değerlendirme politikası henüz belirli
  değildir; bu modüle eklenmemiştir.

## Validation integrity

Çalışma ortamındaki gerçek doğrulamada 61.823 validation satırının tamamı eşleşti:

| Senaryo | RMSE | MAE | MSE | R² | Maksimum CSV farkı |
|---|---:|---:|---:|---:|---:|
| S1 | 23.148891825682306 | 12.48711892403608 | 535.871192757141 | 0.9199180348174 | 0.0 |
| S2 | 14.501225581765972 | 5.818013307359839 | 210.28554337326383 | 0.96857438916211 | 0.0 |

Gerçek kontrol:

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -B -m air_quality.models.random_forest.inference --scenario S1 --check-validation
.\.venv\Scripts\python.exe -B -m air_quality.models.random_forest.inference --scenario S2 --check-validation
```

## Delivery ZIP

Yerel teslim paketi:
`artifacts/delivery/random_forest_selected_models.zip`

- Boyut: 129408662 bayt
- SHA-256: `c37b2f608c148bb2c9831d429b2f598d51707b11dab3ea5f62f9de235533e255`

ZIP yalnızca seçili dört artifact dosyasını, depo köküne göre `artifacts/`
yapısında içerir.
