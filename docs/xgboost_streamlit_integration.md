# Berke için XGBoost Streamlit entegrasyonu

[`inference.py`](../src/air_quality/models/xgboost/inference.py), seçilen S1 ve S2 Pipeline'larıyla her satır için **saatlik PM2.5 konsantrasyon tahmini** üretir. Girdi, v5 sözleşmesine uygun hazırlanmış ham özelliklerdir. Model yüklenirken yerel artifact'ler doğrulanır. Tahmin sırasında kaydedilmiş ön işlemci ve model birlikte çalışır.

## Ortam ve dosya teslimi

Doğrulanan ortam Python **3.12.16**, `numpy==2.5.5`, `pandas==2.3.3`, `scipy==1.18.1`, `scikit-learn==1.9.1`, `xgboost==3.4.1` ve `joblib==1.6.0` kullanıyor. Streamlit tarafında `streamlit==1.68.0` kullan. Sürümler [requirements.txt](../requirements.txt) içinde sabitlenmiştir. Yerel validation Parquet'leriyle örnek doğrulama ayrıca `pyarrow==26.0.1` gerektirir. Inference, hazırlanmış bir DataFrame veya sözlükten tahmin yaparken Parquet'e erişmez.

İki model için [model seçim kaydı](../results/metrics/xgboost_model_selection.json) ve ilgili [S1 validation JSON'u](../results/metrics/xgboost_S1_common_tuned_v1_validation.json) ile [S2 validation JSON'u](../results/metrics/xgboost_S2_common_tuned_v1_validation.json) depoda bulunur. Aşağıdaki dosyalar [Git ignore kuralları](../.gitignore) nedeniyle yerel olarak teslim edilmelidir.

| Yerel dosya | Bayt | SHA256 |
|---|---:|---|
| `artifacts/xgboost_S1_common_tuned_v1/model.joblib` | 1.412.108 | `30a8f608700891711b9bbd014143a5e6cc0c2d203ace7c211bcf3936972847b2` |
| `artifacts/xgboost_S1_common_tuned_v1/metadata.json` | 9.674 | `df6cb5aedd09e48079c4172b8b1d61c796e563c8e5599e844ee188f621021047` |
| `artifacts/xgboost_S1_common_tuned_v1/cv_results.csv` | 5.514 | `78fed9a9c58df4f22398f8d26c1bdf168a0dbe2983da28083f93b4833480f946` |
| `artifacts/xgboost_S2_common_tuned_v1/model.joblib` | 558.207 | `96f31ca0aff06dadcfff8f06b3cab95a78c7d7057b672e87f813127bf25c9e78` |
| `artifacts/xgboost_S2_common_tuned_v1/metadata.json` | 13.402 | `894f94e6c0ba9b7f83e4b4b5aba511bfbd2eec2948f10b69ca676dc584bf2fe7` |
| `artifacts/xgboost_S2_common_tuned_v1/cv_results.csv` | 5.499 | `3323c207c278e251076cdc2acf4aeb3725e12fcce815d09de6560ff59c972e29` |

Ekipten doğrulanmış bir gönderici, bu altı dosyayı dizin yapısını koruyan bir ZIP içinde erişimi sınırlı ekip kanalı üzerinden iletebilir. Model tesliminde validation tahmin CSV'lerine ve veri paketine ihtiyaç yoktur. Alıcı, içeriği proje kökünde belirtilen konumlara özgün baytlarıyla kopyalamalı ve `Get-FileHash -Algorithm SHA256 -LiteralPath <dosya>` ile seçim kaydındaki değerleri karşılaştırmalıdır. Dosyaları düzenleyicide yeniden kaydetmek satır sonlarını ve hash'i değiştirebilir.

Yükleyici seçim JSON'unun hash'ini uygulama kodundaki sabit değerle eşleştirir. Model, metadata, CV ve validation JSON'larının içeriğini seçim kaydına göre doğrular. Ortak [FoldPreprocessor kaynağının](../src/air_quality/features/fold_preprocessor.py) SHA256 değeri `f6601f93808038afa6844b952aef13db4c8679119c27387f042385e585afa975`. Kimliği doğrulanamayan dosyalarla tahmin yapılmaz. `repository_root` değerini uygulama yapılandırmasından ver. Kullanıcı yüklemelerini yalnız veri girdisi olarak kabul et. Kullanıcıdan model dosyası, seçim kaydı veya model kök dizini alma.

## Ham girdiler

`required_features(scenario)`, DataFrame için doğru sırada sütunların tamamını döndürür. DataFrame benzersiz sütun adlarına ve en az bir satıra sahip olmalı. İstasyon–saat anahtarlarını çıktı satırlarıyla eşlemek için `datetime` ve diğer metadata'yı çağıran tarafta ayrı tut. `station` özelliği model girdisinin parçasıdır. Hedef `PM2.5` ile `target_observed` ve kalite metadata'sını modele geçirme.

| Alan | Tür ve eksiklik |
|---|---|
| `station`, `wd` | Metin. `station` ortak v5 kapsamındaki 12 istasyon adından biri olmalı. `wd` ortak `WIND_DIR_MAP` içindeki 16 yönden biri olmalı. Null, boş metin, `NA` veya `__MISSING__` için `wd_missing=1` gerekir. Bilinmeyen istasyon ve yön adları `ValueError` üretir. |
| Ölçümler ve türetilmiş sayısal özellikler | Gerçek sayılar veya sözleşmenin izin verdiği ölçüm boşlukları için `NaN`/`None`/`pd.NA`. Sayısal metin ve sonsuz değer hata üretir. |
| Takvim özellikleri, `is_weekend`, `*_missing` | Takvim alanları dolu sayılar olmalı. `is_weekend` ve eksiklik bayrakları sayısal 0 veya 1 olmalı. Eksiklik bayrağı ilgili ham ölçümün veya lag değerinin boş olup olmadığıyla eşleşmeli. |

### S1 (35 sütun)

```text
station, wd, PM10, SO2, NO2, CO, O3, TEMP, PRES, DEWP, RAIN, WSPM,
PM10_missing, SO2_missing, NO2_missing, CO_missing, O3_missing,
TEMP_missing, PRES_missing, DEWP_missing, RAIN_missing, WSPM_missing,
month, hour, dayofweek, is_weekend, hour_sin, hour_cos, month_sin, month_cos,
TEMP_DEWP_DIFF, RH, wd_missing, wind_u, wind_v
```

### S2 (73 sütun)

Yukarıdaki **35 S1 sütunu aynı sırayla**, ardından aşağıdaki 38 sütun.

```text
PM10_lag_1, PM10_lag_3, SO2_lag_1, NO2_lag_1, NO2_lag_3,
CO_lag_1, CO_lag_3, O3_lag_1, TEMP_lag_1, PRES_lag_1, DEWP_lag_1,
RAIN_lag_1, WSPM_lag_1, WSPM_lag_3, wind_u_lag_1, wind_v_lag_1, RH_lag_1,
PM2.5_lag_1, PM2.5_lag_1_missing, PM2.5_lag_2, PM2.5_lag_2_missing,
PM2.5_lag_3, PM2.5_lag_3_missing, PM2.5_lag_6, PM2.5_lag_6_missing,
PM2.5_lag_12, PM2.5_lag_12_missing, PM2.5_lag_24, PM2.5_lag_24_missing,
PM2.5_roll_mean_3, PM2.5_roll_std_3, PM2.5_roll_mean_6, PM2.5_roll_std_6,
PM2.5_roll_mean_12, PM2.5_roll_std_12, PM2.5_roll_mean_24, PM2.5_roll_std_24,
PM2.5_diff_1_2
```

S2 sütunlarını [ortak özellik hazırlama kurallarına](preprocessing/07_s1_s2_feature_pipeline.md) göre aynı istasyonun gerçek geçmiş ölçümlerinden hazırla. Bir lag, önceki dolu satırı değil, saatlik ızgaradaki `t-k` saatini temsil eder. Rolling girdileri yalnız `t` öncesindeki gerçek ölçümlerden hesaplanır. `PM2.5_diff_1_2`, `t-1` ve `t-2` PM2.5 ölçümlerinin farkıdır. Geçmiş akışında ölçümü eksik olan bir saat sözleşmedeki null ve bayrakla temsil edilir. Kayıtlı Pipeline bu boşluklara eğitimde öğrenilmiş ön işlemeyi uygular. Geçmiş verinin kaynağı ve zaman uyumu inference çağrısına hazırlanan sütunlardan doğrulanamaz. Gerekli tarihçe hiç sağlanamıyorsa uygulama S2 tahmini üretmeden önce bunu kullanıcıya bildirmeli. Uygun eşzamanlı ölçümler mevcutsa S1 seçilebilir.

## Model yükleme ve tahmin örneği

Depo kökünden `PYTHONPATH=src` ile çalıştır. Gösterimdeki `load_split` yalnız **validation** örneği üretmek için kullanılır. Uygulama canlı girdileri v5 şemasına uygun hazırladıktan sonra doğrudan `predict_one` veya `predict_batch` çağırabilir.

```python
from air_quality.models.xgboost.data_integration import load_split
from air_quality.models.xgboost.inference import load_predictor, required_features

for scenario in ("S1", "S2"):
    predictor = load_predictor(scenario)
    validation = load_split(scenario, "validation")
    names = required_features(scenario)
    frame = validation.X.loc[:, list(names)].iloc[:3]
    one = predictor.predict_one(frame.iloc[0].to_dict())
    batch = predictor.predict_batch(frame)
    print(one)
    print(batch[["pm25_raw", "pm25_clip_zero", "air_quality_level"]])
```

`predict_one`, özellik adı → değer eşlemesi alır ve JSON uyumlu bir `dict` döndürür. Anahtarların eklenme sırası serbesttir. `predict_batch`, sözleşmedeki sırada bir `pandas.DataFrame` alır ve özgün indeks ile satır sırasını koruyan bir DataFrame döndürür.

| Çıktı alanı | Tür ve anlam |
|---|---|
| `pm25_raw`, `pm25_clip_zero` | Kayan noktalı PM2.5 tahmini. İlki Pipeline çıktısı, ikincisi `max(0, pm25_raw)`. |
| `air_quality_level` | Tamsayı 0–5. `pm25_clip_zero` üzerinden hesaplanan geçici saatlik seviye. |
| `class_policy`, `class_policy_provisional` | Metin `shared_upper_inclusive` ve boolean `True`. Ekip onayı bekleniyor. |
| `scenario`, `run_id`, `unit`, `time_scale`, `prediction_policy` | Metin değerler. Senaryo ve model kimliği ile `µg/m³`, `hourly`, `clip_zero` bilgilerini taşır. |

`FileNotFoundError` veya `PermissionError` durumunda uygulama model teslimini ve dosya erişimini kontrol etmeli. Hash veya kimlik uyuşmazlığını bildiren `ValueError` durumunda tahmini devre dışı bırakmalı. Girdi biçimiyle ilgili `TypeError` ve `ValueError` mesajları eksik sütun, sıra veya alan türü gibi düzeltilebilir sorunları bildirir.

### Streamlit önbelleği

Aşağıdaki örnek `app/` altında çalışan bir modülde kullanılabilir. Proje kökü uygulama tarafından belirlenir. Önbellek senaryo başına bir doğrulanmış Pipeline saklar.

```python
from pathlib import Path

import streamlit as st

from air_quality.models.xgboost.inference import load_predictor

REPO_ROOT = Path(__file__).resolve().parents[1]

@st.cache_resource
def get_xgboost(scenario: str):
    return load_predictor(scenario, repository_root=REPO_ROOT)

def predict_hourly(scenario, prepared_frame):
    try:
        predictor = get_xgboost(scenario)
    except (OSError, ValueError) as error:
        st.error(f"XGBoost modeli yüklenemedi. Yerel model teslimini kontrol edin. {error}")
        return None
    try:
        return predictor.predict_batch(prepared_frame)
    except (TypeError, ValueError) as error:
        st.error(str(error))
        return None
```

Güvenilir bir model teslimi güncellendiğinde uygulamayı yeniden başlat veya `get_xgboost.clear()` ile önbelleği temizle. Yeni model seçim kaydına geçiş, sabitlenen SHA256 değerinin de kontrollü biçimde güncellenmesini gerektirir.

## Saatlik çıktı ve 24 saatlik rapor

Arayüzde tahmini **Saatlik PM2.5 (µg/m³)**, sınıfı **Geçici saatlik PM2.5 seviyesi** olarak etiketle. Projenin [validation raporundaki](xgboost_validation_report.md) 24 saatlik değerlendirme, aynı istasyon için `(t−24 saat, t]` geçmiş penceresinde en az 18 eşleşmiş saatle hesaplanan hareketli ortalamadır. Bu hesap ayrı bir zaman serisi değerlendirmesidir. Tek gözlemden 24 saatlik ortalama, 24 saat ileri tahmin veya resmi AQI sunma.

## Validation doğrulaması ve görseller

Her iki modelde 61.823 validation satırının ham ve kırpılmış tahminleri kayıtlı CSV'lerle birebir eşleşti. S1'de 5, S2'de 7 tekil çağrı ayrıca karşılaştırıldı. Bunlar eksik eşzamanlı ölçüm, eksik rüzgâr, S2'de eksik geçmiş ölçüm ve negatif ham S2 örneklerini kapsıyor.

| Senaryo | İstasyon ve saat | Ham PM2.5 | Kırpılmış PM2.5 | Geçici seviye |
|---|---|---:|---:|---:|
| S1 | Aotizhongxin, 2015-12-18 16.00 | 21,793402 | 21,793402 | 1 |
| S2 | Aotizhongxin, 2015-12-18 16.00 | 26,222364 | 26,222364 | 1 |
| S2 | Guanyuan, 2016-01-06 13.00 | −0,280217 | 0,000000 | 0 |

| Analiz | Belge | Grafik ve tablo dizini |
|---|---|---|
| Validation performansı | [Grafik rehberi](xgboost_validation_figures.md) | [Performans grafikleri](../results/figures/xgboost_common_validation_v1/) |
| Gain | [Yorum](xgboost_gain_importance.md) | [Gain çıktıları](../results/figures/xgboost_gain_importance_v1/) |
| Permutation Importance | [Yorum](xgboost_permutation_importance.md) | [Permutation çıktıları](../results/figures/xgboost_permutation_importance_v1/) |
| SHAP | [Yorum](xgboost_shap_analysis.md) | [SHAP çıktıları](../results/figures/xgboost_shap_v1/) |
