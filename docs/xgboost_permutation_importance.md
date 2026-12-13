# XGBoost validation permütasyon önemi

Analiz, validation RMSE ile seçilmiş `xgboost_S1_common_tuned_v1` ve `xgboost_S2_common_tuned_v1` Pipeline’larına dayanır. Ham bir sütun her tekrarda tek başına satırlar arasında karıştırıldı ve kayıtlı Pipeline yeniden tahmin üretti. Önem, karıştırma sonrasındaki `clip_zero` RMSE ile aynı örneklemin başlangıç RMSE’si arasındaki farktır. [Model seçim kaydı](../results/metrics/xgboost_model_selection.json) · [Gain analizi](xgboost_gain_importance.md)

| Model | Ham özellik | Örneklem RMSE (µg/m³) | Kayıtlı CSV’den RMSE | Negatif / sıfır önem | Analiz süresi | Çıktılar |
|---|---:|---:|---:|---:|---:|---|
| S1 Tuned | 35 | 30,132285324593 | 30,132285324593 | 5 / 11 | 4,845 sn | [Tüm özellikler CSV](../results/figures/xgboost_permutation_importance_v1/s1_tuned_permutation_importance.csv) · [İlk 15 PNG](../results/figures/xgboost_permutation_importance_v1/s1_tuned_permutation_top15.png) |
| S2 Tuned | 73 | 17,287417022142 | 17,287417022142 | 22 / 16 | 15,223 sn | [Tüm özellikler CSV](../results/figures/xgboost_permutation_importance_v1/s2_tuned_permutation_importance.csv) · [İlk 15 PNG](../results/figures/xgboost_permutation_importance_v1/s2_tuned_permutation_top15.png) |

## Ortak örneklem ve doğrulamalar

- S1 ve S2’de 61.823 validation satırının istasyon–saat anahtarları ve gerçek PM2.5 hedefleri birebir eşleşti. Ham özellik sırası ve validation dosya SHA256 değerleri eğitim metadata’sıyla karşılaştırıldı. Model, metadata, validation metrik JSON’u, CV sonuçları ve `FoldPreprocessor` kaynak SHA256 değerleri seçime karşı doğrulandı.
- Gradient Boosting’in yayımladığı 2.000 satır, v5 veri sürümü ve ortak girdi hash’leriyle uyumluydu. Anahtarlar ve sıfır tabanlı validation konumları eşleşti. `np.random.default_rng(42).choice(61823, 2000, replace=False)` çıktısı sıralandığında yayımlanan konumlar birebir yeniden üretildi. Her iki XGBoost modeli bu aynı 2.000 satırı kullandı. Pipeline helper’ına ikinci bir örneklem boyutu verilmedi. [Ortak örneklem CSV’si](../results/figures/xgboost_permutation_importance_v1/sample_keys.csv) · [GB örnekleme ve yöntem belgesi](gradient_boosting_permutation_importance.md)
- Validation ve sonuç CSV’leri `float_precision="round_trip"` ile okundu. Aynı anahtarlara karşılık gelen kayıtlı kırpılmış tahminlerden bağımsız hesaplanan RMSE, iki modelde de başlangıç skoruyla birebir eşleşti. Bu değerler 2.000 satırlık örnekleme aittir.
- Her özellik için 5 tekrar, `random_state=42`, `n_jobs=1` ve `prediction_policy="clip_zero"` kullanıldı. Süreler permütasyon fonksiyonunu kapsar. Hata çubukları tekrarlar arasındaki standart sapmadır. Güven aralığı olarak yorumlanmaz.

## İlk 10 ham özellik

Ortalama farklar ve standart sapmalar µg/m³ birimindedir. CSV’ler tüm özellikleri, negatif ve sıfır değerler dahil, tam sayısal hassasiyetle saklar.

| Sıra | S1 özellik | Ortalama ΔRMSE | Std. sapma | S2 özellik | Ortalama ΔRMSE | Std. sapma |
|---:|---|---:|---:|---|---:|---:|
| 1 | `PM10` | 48,6005 | 0,4723 | `PM2.5_lag_1` | 47,3919 | 0,2880 |
| 2 | `CO` | 12,3078 | 0,2013 | `PM10` | 36,2009 | 0,4751 |
| 3 | `DEWP` | 11,9581 | 1,6491 | `PM2.5_roll_mean_3` | 7,7704 | 0,1494 |
| 4 | `TEMP` | 10,8780 | 0,6500 | `CO` | 5,6519 | 0,3021 |
| 5 | `SO2` | 2,7028 | 0,1486 | `PM10_lag_1` | 5,5456 | 0,1622 |
| 6 | `month_cos` | 1,8902 | 0,2669 | `PM10_missing` | 3,5566 | 0,0094 |
| 7 | `PM10_missing` | 1,2781 | 0,0328 | `SO2` | 1,1692 | 0,0645 |
| 8 | `month_sin` | 0,8870 | 0,3512 | `CO_lag_1` | 1,1043 | 0,0858 |
| 9 | `month` | 0,8230 | 0,0610 | `TEMP` | 0,8435 | 0,2034 |
| 10 | `O3` | 0,7019 | 0,1494 | `PM2.5_roll_std_12` | 0,8357 | 0,0814 |

## Gain ile karşılaştırma

**S1.** `PM10` ve `CO` iki sıralamada da birinci ve ikinci. `PM10` karıştırıldığında ortalama RMSE 48,60 µg/m³ artıyor. `DEWP` Gain’de 10. sıradayken ham permütasyonda 3. sırada. `TEMP` ham permütasyonda 4. sıraya çıkıyor. Bu iki ham ölçüm, Transformer tarafından yeniden hesaplanan meteorolojik girdileri de etkiliyor. `CO_missing` Gain’de 4. sırada olmasına rağmen ham permütasyon farkı −0,0196 µg/m³. Bunlar farklı önem tanımlarının aynı etkiyi ölçtüğü varsayımını desteklemez.

**S2.** `PM2.5_lag_1` iki yöntemde de birinci. Ham permütasyonda `PM10` ikinci ve `PM2.5_roll_mean_3` üçüncü. Gain’de bu ikisinin sırası ters. `PM2.5_roll_std_12` Gain’de 32. sıradayken ham permütasyonda 10. sırada. `PM2.5_roll_mean_6` ve `PM2.5_roll_mean_24` Gain’de 4. ve 8. sıradayken ham permütasyonda 27. ve 31. sırada. Bu sonuçlar, kayıtlı modelin özellikle kısa PM2.5 geçmişine dayandığını gösterir. Bir gecikmenin diğerinden bağımsız nedensel etkisini ölçmez.

**Yeniden hesaplanan dönüşümler.** Ortak Transformer, `TEMP_DEWP_DIFF` ve `RH` değerlerini doldurulmuş TEMP ve DEWP’den, `wind_u` ve `wind_v` değerlerini rüzgâr hızı ve yönünden yeniden hesaplar. Aynı örneklemin ilk 32 satırında sadece bu dört ham sütun değiştirildiğinde kayıtlı Transformer’ın çıktısı iki modelde de birebir aynı kaldı. Dört sütunun permütasyon önemi sıfırdır. Bu, dönüştürülmüş bir sütunun Booster bölünmelerine girmesine engel değildir. Örneğin dönüştürülmüş `TEMP_DEWP_DIFF`, S1 Gain sıralamasında üçüncüdür. [Ortak Transformer kodu](../src/air_quality/features/fold_preprocessor.py)

## Yöntem sınırları

- Gain, eğitilmiş ağaçların **dönüştürülmüş** sütunlarıyla yaptığı bölünmelerdeki ortalama kazancı ölçer. Buradaki permütasyon, **ham** validation girdilerinden birini değiştirir ve tüm kayıtlı ön işleme hattından yeniden geçirir. Bu nedenle ham `station` sütunu ile Gain’deki tek bir one-hot istasyon sütunu doğrudan eşdeğer değildir.
- Negatif değer, bu örneklemde karıştırma sonrası ortalama RMSE’nin başlangıcın altında kaldığı anlamına gelir. Örneğin S1’de `dayofweek` farkı −0,373 µg/m³’tür. Bu sonuç özelliğin çıkarılmasının başka bir veri döneminde iyileşme sağlayacağını göstermez.
- Korelasyonlu sütunlar birbirinin sinyalini taşıyabilir ve tekil önemi maskeleyebilir. Bağımsız karıştırma istasyona, zamana ve PM2.5 lag/rolling ilişkilerine aykırı satırlar oluşturabilir. Sonuçlar eğitimden özellik çıkarma, zaman bloklu müdahale veya nedensellik deneyi olarak yorumlanmaz.
- Gradient Boosting, aynı satırlarda fitted ön işleme **sonrasında** permütasyon yapar ve `station` ile `wd` one-hot sütunlarını kendi gruplarında birlikte karıştırır. Örneklem ortak olsa da müdahale edilen girdiler ve ön işleme yolu farklıdır. İki önem tablosu eşdeğer yöntemler gibi karşılaştırılmaz.

## Tekrar üretim

300 DPI PNG’ler ve üç SHA256 korumalı CSV, mevcut XGBoost yardımcılarıyla üretildi. Manifesto örneklem politikasını, model ve veri hash’lerini, başlangıç RMSE’lerini, parametreleri, süreleri ve çıktı SHA256 değerlerini içerir. [Kaynak manifestosu](../results/figures/xgboost_permutation_importance_v1/permutation_sources.json) · [Üretim scripti](../src/air_quality/models/xgboost/permutation_figures.py)

Repo kökünde PowerShell ve mevcut Python ortamı kullanılabilir. Çıktı dizini zaten varsa script durur.

```powershell
$env:PYTHONPATH = "src"
$env:MPLBACKEND = "Agg"
.\.venv/Scripts/python.exe -B -m air_quality.models.xgboost.permutation_figures --output-dir results/figures/xgboost_permutation_importance_v1_reproduction
```
