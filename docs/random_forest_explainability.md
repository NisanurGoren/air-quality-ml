# Random Forest açıklanabilirlik analizi

Seçili S1 `random_forest_S1_common_baseline_v1` ve S2
`random_forest_S2_common_tuned_v1` modellerinin açıklamaları kayıtlı modeller
ve validation verisiyle üretildi. Fit, refit ve test verisi kullanılmadı.
`load_predictor` ve `check_validation` model, provenance ve kayıtlı tahmin
bütünlüğünü doğrular.

## Yöntem ve karşılaştırılabilirlik

- **MDI:** Eğitimde öğrenilen `feature_importances_` değerleri fitted
  `FoldPreprocessor` ve one-hot encoder kategorileriyle ham kaynak özelliğe
  gruplanır. Değerler toplamı 1 olan boyutsuz önem paylarıdır. MDI sürekli ve
  yüksek kardinaliteli değişkenlere yanlılık gösterebilir; bu nedenle tek
  başına özellik etkisi veya validation performansı değildir.
- **Gruplu permutation:** Ortak, seed 42 ile seçilmiş 2.000 validation
  satırında her kaynak özelliğin dönüştürülmüş sütunları birlikte karıştırılır.
  Station ve wd one-hot sütunları bölünmez. Ölçü, beş tekrardaki
  `karıştırılmış clipped RMSE - başlangıç clipped RMSE` farkıdır; birimi
  µg/m³ RMSE artışıdır. Standart sapma tekrarlardaki değişkenliği gösterir,
  güven aralığı değildir.
- **Tree SHAP:** `tree_path_dependent`, `model_output="raw"` ile aynı ortak
  2.000 satırdan seed 42 ile seçilen 300 validation satırı açıklanır.
  `mean_abs_shap` ortalama mutlak katkıyı, `mean_signed_shap` ortalama işaretli
  katkıyı ölçer; birimleri µg/m³'tür. Değerler kırpılmamış ham çıktıyı açıklar.

Bu üç yöntemin sayısal büyüklükleri birbirleriyle eşdeğer değildir: MDI payı
boyutsuzdur, permutation örneklem RMSE artışıdır, SHAP ise tahmine atfedilen
katkıdır. Aynı özelliğin sıralaması da yöntemler arasında farklı olabilir.
Korelasyonlu özellikler önem/katkıyı paylaşabilir; marjinal permutation
zaman ve fiziksel ilişkileri bozabilir ve negatif farkı sıfıra kırpmaz.
Negatif değer, karıştırmanın o örneklemde RMSE'yi az miktarda düşürdüğünü
gösterir; bu, özelliğin nedensel olarak zararlı olduğunu kanıtlamaz. Örneğin
S1 `dayofweek` için ortalama fark -0.090954, S2 `RH` için -0.108758 µg/m³
RMSE'dir.

Gradient Boosting permutation analizi ham özellikleri karıştırırken RF
analizi dönüştürülmüş sütunları kaynak özellik grupları halinde karıştırır.
One-hot kategorileri beraber korunur; lag ve rolling sütunları ayrı gruplardır.
Bu fark ve metrik uygulaması nedeniyle RF ve XGBoost sonuçları sayısal olarak
doğrudan karşılaştırılamaz.

Seçili modellerin ortak önemli ayarları `max_depth=18`, `min_samples_leaf=5`,
`bootstrap=true`, `random_state=42`'dir. S1'de 120 ağaç ve
`max_features=0.7`; S2'de 80 ağaç ve `max_features=1.0` kullanılmıştır.
S2 ayrıca lag ve rolling özellikleri içerir. Ağaç sayısı ve her split'te
denenen özellik sayısı öğrenilen split dağılımını, dolayısıyla MDI sıralamasını
ve fitted modelden elde edilen permutation/SHAP önemlerini etkileyebilir.
Senaryolar farklı özellik kümeleri ve modeller kullandığından sıralama
farklarını yalnızca tek bir hiperparametreye atfetmek mümkün değildir.

## Örneklem ve doğrulama

Kayıtlı Gradient Boosting ortak örneklem anahtarları permutation için
2.000/2.000 satır eşleşti. Başlangıç sample RMSE S1 için **29.638432**,
S2 için **17.755893** µg/m³ idi; bunlar tüm validation RMSE'leri değildir.
SHAP matrisleri S1 için **300 × 62**, S2 için **300 × 100** boyutundadır.
SHAP toplamının ham tahmini yeniden kurmasındaki maksimum ve ortalama mutlak
hatalar:

| Senaryo | Maksimum hata (µg/m³) | Ortalama mutlak hata (µg/m³) | Pilot maksimum hata (µg/m³) |
|---|---:|---:|---:|
| S1 | 1.0061285e-11 | 1.3362704e-12 | 4.1495696e-12 |
| S2 | 1.6768809e-11 | 1.5695859e-12 | 6.0254024e-12 |

Her iki senaryo da `atol=1e-3`, `rtol=1e-5` additivite toleranslarını geçti.
Analiz toplam süreleri provenance kayıtlarından: MDI **1.132 s**,
permutation **27.091 s**, SHAP **227.800 s**. SHAP pilot süreleri terminal
kaydından S1 **2.577 s**, S2 **1.001 s** olarak doğrulandı. Geçmiş tam SHAP
senaryo hesaplama süreleri ayrı kaydedilmediğinden kaynak JSON'da
`scenario_analysis.*.analysis_seconds` alanları `null` ve açıklama alanı ile
işaretlidir; top-level SHAP toplam süresi değiştirilmemiştir.

Analizler önceki çalıştırmada `.venv\Scripts\python.exe` ile yürütülmüştür.
Aynı `.venv`'de doğrulanan raporlama ortamı: Python 3.12.10, NumPy 2.5.5,
pandas 2.3.3, scikit-learn 1.9.1, joblib 1.6.0 ve SHAP 0.54.1.
Bu analizler nedensellik veya fiziksel müdahale etkisi ölçmez; ayrıca S2'nin
lag özellikleri tahmin anında gerçek geçmiş ölçümlerin erişilebilir olmasını
gerektirir.

## İlk 10 özellik

MDI değerleri normalize edilmiş önem paylarıdır. Permutation değerleri beş
tekrarın ortalama RMSE artışıdır. SHAP tabloları ortalama mutlak ve işaretli
katkıları gösterir.

### S1

| Sıra | MDI özellik | MDI payı |
|---:|---|---:|
| 1 | PM10 | 0.657836 |
| 2 | CO | 0.190782 |
| 3 | NO2 | 0.033205 |
| 4 | TEMP_DEWP_DIFF | 0.019721 |
| 5 | SO2 | 0.013776 |
| 6 | RH | 0.012994 |
| 7 | DEWP | 0.011106 |
| 8 | month_cos | 0.008102 |
| 9 | PRES | 0.006154 |
| 10 | O3 | 0.005901 |

| Sıra | Permutation özellik | Ortalama RMSE artışı (µg/m³) |
|---:|---|---:|
| 1 | PM10 | 47.348066 |
| 2 | CO | 15.024802 |
| 3 | month_cos | 2.515315 |
| 4 | TEMP_DEWP_DIFF | 2.408751 |
| 5 | SO2 | 2.320011 |
| 6 | RH | 1.531091 |
| 7 | TEMP | 1.005877 |
| 8 | month | 0.859232 |
| 9 | DEWP | 0.802001 |
| 10 | O3 | 0.490629 |

| Sıra | SHAP özellik | Ortalama mutlak SHAP (µg/m³) | Ortalama işaretli SHAP (µg/m³) |
|---:|---|---:|---:|
| 1 | PM10 | 35.881476 | 0.588595 |
| 2 | CO | 19.826139 | -5.145019 |
| 3 | TEMP_DEWP_DIFF | 4.292786 | -2.147141 |
| 4 | RH | 3.958174 | -1.915927 |
| 5 | DEWP | 2.831996 | -1.320558 |
| 6 | SO2 | 2.212190 | -1.253374 |
| 7 | O3 | 1.566686 | 0.397920 |
| 8 | NO2 | 1.442716 | 0.182920 |
| 9 | month_cos | 1.240732 | -0.529304 |
| 10 | month | 1.151269 | 0.591567 |

### S2

| Sıra | MDI özellik | MDI payı |
|---:|---|---:|
| 1 | PM2.5_lag_1 | 0.923525 |
| 2 | PM10 | 0.046163 |
| 3 | PM10_lag_1 | 0.005417 |
| 4 | CO | 0.002919 |
| 5 | PM2.5_roll_mean_12 | 0.002511 |
| 6 | PM2.5_roll_mean_3 | 0.001727 |
| 7 | PM10_lag_3 | 0.001607 |
| 8 | PM2.5_roll_mean_24 | 0.001393 |
| 9 | PM2.5_roll_mean_6 | 0.000816 |
| 10 | SO2 | 0.000664 |

| Sıra | Permutation özellik | Ortalama RMSE artışı (µg/m³) |
|---:|---|---:|
| 1 | PM2.5_lag_1 | 51.254019 |
| 2 | PM10 | 33.696528 |
| 3 | PM10_lag_1 | 1.865656 |
| 4 | PM2.5_roll_mean_3 | 1.742443 |
| 5 | CO | 1.434200 |
| 6 | PM2.5_roll_mean_24 | 0.782309 |
| 7 | SO2 | 0.525919 |
| 8 | PM2.5_roll_mean_12 | 0.525458 |
| 9 | SO2_lag_1 | 0.299779 |
| 10 | PM10_lag_3 | 0.274315 |

| Sıra | SHAP özellik | Ortalama mutlak SHAP (µg/m³) | Ortalama işaretli SHAP (µg/m³) |
|---:|---|---:|---:|
| 1 | PM2.5_lag_1 | 45.236980 | -3.199313 |
| 2 | PM10 | 13.777765 | -6.985613 |
| 3 | CO | 3.001317 | -0.694958 |
| 4 | PM10_lag_1 | 2.574595 | 1.159381 |
| 5 | PM10_lag_3 | 1.229444 | 0.316340 |
| 6 | PM2.5_roll_mean_3 | 1.101221 | 0.684251 |
| 7 | PM2.5_roll_mean_12 | 0.616982 | 0.520486 |
| 8 | wind_v_lag_1 | 0.351624 | -0.094805 |
| 9 | RH_lag_1 | 0.351408 | -0.216305 |
| 10 | PM2.5_roll_mean_24 | 0.326742 | 0.217521 |

İlk 10 kümelerinin ortak bulguları S1'de PM10 ve CO'nun üç yöntemde de ilk
iki sırada olması; ayrıca TEMP_DEWP_DIFF, RH, DEWP, SO2, O3 ve month_cos'un
üç listenin de ilk 10'unda bulunmasıdır. S2'de PM2.5_lag_1 ve PM10 her üç
yöntemde ilk iki sıradadır. PM10_lag_1, CO, PM10_lag_3 ve PM2.5 rolling
ortalamaları da yöntemlerin ilk 10'unda tekrarlanır.

## Yerel SHAP örneği

`local_explanations.csv` ve satır 331'deki gerçek SHAP değerleri aynı gözlemi
doğrular: Wanliu, 2015-12-19 19:00; gerçek PM2.5 **130 µg/m³**. S1 ham tahmini
**113.774458 µg/m³**, S2 ham tahmini **126.041549 µg/m³**. İlgili yerel katkılar
S1'de CO için **+25.632722 µg/m³**, S2'de PM2.5_lag_1 için
**+41.334308 µg/m³**'tür. Bunlar ilgili tahminin tekil SHAP ayrıştırmasındaki
özellik katkılarıdır, tüm tahmini tek başlarına açıklamaz. Tek validation
gözlemi genel model performansını veya genellenebilirliği kanıtlamaz.

## Grafikler ve çıktılar

- [Gruplanmış MDI](../results/figures/random_forest_mdi_importance_v1/01_grouped_mdi_importance.png)
- [Gruplanmış permutation](../results/figures/random_forest_permutation_importance_v1/01_grouped_permutation_importance.png)
- [Gruplanmış SHAP](../results/figures/random_forest_shap_v1/01_grouped_shap_importance.png)
- [S1 SHAP beeswarm](../results/figures/random_forest_shap_v1/S1_shap_beeswarm.png)
- [S1 yerel SHAP waterfall](../results/figures/random_forest_shap_v1/S1_shap_waterfall.png)
- [S2 SHAP beeswarm](../results/figures/random_forest_shap_v1/S2_shap_beeswarm.png)
- [S2 yerel SHAP waterfall](../results/figures/random_forest_shap_v1/S2_shap_waterfall.png)

CSV'ler, kaynak provenance ve analiz çıktılarının hashleri şu dizinlerdedir:

- `results/figures/random_forest_mdi_importance_v1/`
- `results/figures/random_forest_permutation_importance_v1/`
- `results/figures/random_forest_shap_v1/`

Sentetik birim testleri:

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_random_forest_explainability.py" -v
```
