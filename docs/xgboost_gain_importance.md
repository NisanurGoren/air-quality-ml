# XGBoost Gain özellik önemi

Analiz, validation RMSE ile seçilen `xgboost_S1_common_tuned_v1` ve `xgboost_S2_common_tuned_v1` modellerinin eğitilmiş Booster bölünmelerine dayanır. Validation metrik kaydı ve CV tablosu kaynak kimliği doğrulamasında kullanıldı. Gain hesabına gözlem, hedef veya tahmin satırı girmedi. [Model seçim kaydı](../results/metrics/xgboost_model_selection.json) · [Kaynak manifestosu](../results/figures/xgboost_gain_importance_v1/gain_sources.json)

| Senaryo | Dönüştürülmüş özellik | Bölünmede kullanılan | Kullanılmayan / sıfır Gain | Normalize Gain toplamı | Çıktılar |
|---|---:|---:|---:|---:|---|
| S1 Tuned | 62 | 54 | 8 | 1,0000000000000000 | [Tüm özellikler CSV](../results/figures/xgboost_gain_importance_v1/s1_tuned_gain_importance.csv) · [İlk 15 PNG](../results/figures/xgboost_gain_importance_v1/s1_tuned_gain_top15.png) |
| S2 Tuned | 100 | 74 | 26 | 1,0000000000000002 | [Tüm özellikler CSV](../results/figures/xgboost_gain_importance_v1/s2_tuned_gain_importance.csv) · [İlk 15 PNG](../results/figures/xgboost_gain_importance_v1/s2_tuned_gain_top15.png) |

S2 toplamındaki yaklaşık 2,2 × 10⁻¹⁶ fark kayan nokta aritmetiğinden kaynaklanır. Her iki toplam da 10⁻¹² mutlak tolerans içinde 1’e eşittir.

## İlk 10 dönüştürülmüş özellik

| Sıra | S1 özellik | S1 Gain | S1 model içi pay (%) | S2 özellik | S2 Gain | S2 model içi pay (%) |
|---:|---|---:|---:|---|---:|---:|
| 1 | `PM10` | 6.834.816,50 | 52,67 | `PM2.5_lag_1` | 13.427.733,00 | 51,08 |
| 2 | `CO` | 1.362.680,63 | 10,50 | `PM2.5_roll_mean_3` | 8.347.196,00 | 31,75 |
| 3 | `TEMP_DEWP_DIFF` | 920.569,19 | 7,09 | `PM10` | 1.142.315,38 | 4,35 |
| 4 | `CO_missing` | 391.774,34 | 3,02 | `PM2.5_roll_mean_6` | 268.813,88 | 1,02 |
| 5 | `month_cos` | 383.241,63 | 2,95 | `PM2.5_roll_mean_12` | 259.986,06 | 0,99 |
| 6 | `RH` | 339.287,78 | 2,61 | `PM2.5_diff_1_2` | 216.704,48 | 0,82 |
| 7 | `SO2` | 259.107,19 | 2,00 | `CO` | 187.801,03 | 0,71 |
| 8 | `hour_cos` | 199.855,42 | 1,54 | `PM2.5_roll_mean_24` | 141.845,34 | 0,54 |
| 9 | `station_Dingling` | 182.784,63 | 1,41 | `TEMP_DEWP_DIFF` | 127.813,92 | 0,49 |
| 10 | `DEWP` | 149.061,19 | 1,15 | `O3_missing` | 98.579,03 | 0,37 |

## Akademik yorum

**S1.** `PM10` tek başına normalize Gain’in %52,67’sini oluşturur. Ardından `CO` (%10,50) ve sıcaklık ile çiy noktası farkı `TEMP_DEWP_DIFF` (%7,09) gelir. İlk 10 özellik toplam payın %84,94’ünü toplar. `CO_missing` bir eksiklik göstergesi, `station_Dingling` ise istasyonun one-hot sütunudur. Bunlar kendi adlarıyla değerlendirildi. `station_Dingling` için verilen pay ham `station` alanının toplam payını temsil etmez.

**S2.** Bir saat önceki PM2.5 (`PM2.5_lag_1`, %51,08) ve üç saatlik geçmiş ortalama (`PM2.5_roll_mean_3`, %31,75) toplam payın **%82,83**’ünü oluşturur. 6, 12 ve 24 saatlik ortalamalar sırasıyla 4., 5. ve 8. sıradadır. Son iki gecikme arasındaki fark `PM2.5_diff_1_2` 6. sırada, `PM2.5_lag_2` 21. sıradadır. PM2.5 gecikme değerleri birlikte %51,61, hareketli ortalama ve standart sapma sütunları birlikte %34,66 pay alır. `PM10_lag_1`, PM2.5 dışındaki en yüksek sıralı gecikmeli özellik olarak 12. sıradadır. İlk 10 özellik toplam payın %92,13’ünü toplar. Bu sıralama, geçmiş girdilerin modelin kayıtlı bölünmelerindeki yerini gösterir. S2’nin uygulamada kullanılabilmesi için bu ölçümlerin tahmin anında erişilebilir olması gerekir.

**Yöntemin sınırı.** XGBoost `gain`, bir özelliği kullanan bölünmelerde eğitim amaç fonksiyonunun ortalama azalmasıdır. `normalized_gain`, her sütunun bu ortalamasını aynı modeldeki özellik Gain’lerinin toplamına böler. Bu değerler bölünme sayısı, açıklanan varyans, nedensel etki veya bir özelliğin çıkarılmasının validation hatasına etkisi olarak yorumlanmaz. Örneğin PM2.5 gecikmeleri ve hareketli ortalamalar örtüşen geçmiş gözlemleri içerir. Benzer bilgiyi sunan sütunlar arasında kazanç bölünebilir veya seçilen bölünme ve eşiğe bağlı olarak bir sütunda yoğunlaşabilir. Sıfır Gain, bu ağaçlarda ilgili sütunun kullanılmadığını gösterir. Paydalar ve ağaç yapıları modele özgüdür. S1 ve S2 ‘Gain’ değerleri doğrudan mutlak önem farkı olarak karşılaştırılamaz.

## Kimlik, sıralama ve tekrar üretim

- Seçilmiş model, metadata, validation metrikleri ve CV tablosu SHA256 değerleri model seçim kaydıyla doğrulandı. Ortak `FoldPreprocessor` kaynak dosyası SHA256 değeri, model metadata’sı ve seçim kaydıyla eşleşti.
- Dönüştürülmüş adlar ve sıra, metadata, Transformer ve Booster arasında doğrulandı. CSV’de `rank` 1 tabanlı Gain sırası, `booster_index` ise dönüştürülmüş model girdisinin 0 tabanlı konumudur. Eşit Gain değerlerinde Booster sırası korunur. Kullanılmayan tüm sütunlar CSV’de sıfır ile tutulur.
- Grafikler mevcut `plot_gain_importance()` ve 300 DPI ile üretildi. CSV’lerin UTF-8 ve LF baytları, dosyaya özel `.gitattributes` kurallarıyla korunur. Manifestoda her iki modelin özgün özellik sırası, kaynak ve çıktı SHA256 değerleri, yöntem ve üretim parametreleri saklanır.

Repo kökünde PowerShell ve mevcut Python ortamı kullanılır. Çıktı dizini yeni bir yol olmalı.

```powershell
$env:PYTHONPATH = "src"
$env:MPLBACKEND = "Agg"
.\.venv/Scripts/python.exe -B -m air_quality.models.xgboost.gain_figures --output-dir results/figures/xgboost_gain_importance_v1_reproduction
```

[Üretim scripti](../src/air_quality/models/xgboost/gain_figures.py)
