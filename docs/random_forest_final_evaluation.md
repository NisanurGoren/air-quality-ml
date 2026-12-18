# Random Forest nihai test değerlendirmesi

**S2 Tuned**, RF'nin 61.837 istasyon-saatinde 11,979 µg/m³ saatlik RMSE ve %86,99 seviye doğruluğu verdi. **S1 Baseline** için aynı ölçümler 21,643 µg/m³ ve %75,67 oldu. RF kapsamındaki %80 eşiğini yalnızca S2 geçti. Dört modelin ortak saatleri ve her senaryonun Linear Regression (LR) referansı doğrulanana kadar iki proje hedefi de `pending` kalır.

## Protokol ve test izolasyonu

[Onaylı protokol](https://github.com/NisanurGoren/air-quality-ml/blob/a7a6ba800b9ee0eed9f56cfccb4bcd61b75e17ce/docs/final_test_protocol.md) ve [RF yapılandırması](../configs/random_forest_final_test.json) uyarınca dış eğitim modelleri korundu (`keep_outer_train`). [Validation seçim kaydı](../results/figures/random_forest_common_validation_v1/model_selection.json) aşağıdaki iki modeli sabitledi.

| Senaryo | run_id | Ham → dönüştürülmüş özellik | Validation RMSE |
|---|---|---:|---:|
| S1 | random_forest_S1_common_baseline_v1 | 35 → 62 | 23,148891825682306 |
| S2 | random_forest_S2_common_tuned_v1 | 73 → 100 | 14,501225581765972 |

`inference.load_predictor` her iki modelin pipeline, metadata, özellik sırası ve FoldPreprocessor SHA-256 değerlerini denetledi. Sürüm, eğitilmiş durum, dönüşüm sırası ve model parametreleri kontrol edildi. Sözleşme ve saat manifestosu, her iki modelin train ve validation kaynak özetleriyle eşleşti. Beş test dosyasının onaylı GB ve XGBoost referansları aynıydı. Tüm hash'ler eşleşince bellekteki doğrulanmış baytlar açıldı. [Kaynak kaydı](../results/figures/random_forest_final_test_v1/figure_sources.json) dosya kimliklerini, model parametrelerini, tarihsel eğitim bilgilerini ve çalışma ortamını içerir.

Veri sürümü `air_quality_s1_s2_v5_unimputed_pretransform_contract`. 12 istasyon için 24 Temmuz 2016 saat 20.00 ile 28 Şubat 2017 saat 23.00 arasındaki 5.260 takvim saati test bölümüne aittir. Yalnızca gözlenmiş, sonlu ve negatif olmayan PM2.5 hedefleri kullanıldı. Kaynak konumu, zaman, istasyon, X ve hedef eşleştikten sonra zaman ve istasyona göre sıralandı. Context yalnızca doğrulamaya ayrıldı. Eksikler fitted ön işlemeye kadar korundu. Testte eğitim, refit, arama veya yeniden seçim yapılmadı.

RF ve XGBoost güncel ortak FoldPreprocessor ve tam train saat manifestosunu kullanır. RF'nin tarihsel S2 aramasında üç kat ve sıfır saat boşluk vardı. S1 baseline için arama yapılmadı. Kayıtlı GB deneyleri `shared_pr11_3a1fac5_gb_v1` sürümünü ve yalnızca gözlenen eğitim saatlerinden kurulan katları kullandı. Bu deneyler aynı ön işleme ve CV koşullarında yapılmış kabul edilemez.

## Sonuçlar

RMSE ve MAE birimi µg/m³, MSE birimi (µg/m³)². R² belirleme katsayısıdır. Sonlu negatif tahminler seviye ve hata hesabından önce sıfıra kırpılır. İki modelde de kırpılan tahmin sayısı sıfırdı. Saatlik seviyeler proje kategorileridir. Resmî günlük AQI anlamına gelmez. `shared_upper_inclusive` kuralında 0–4 seviyelerinin dahil üst sınırları 9,0 / 35,4 / 55,4 / 125,4 / 225,4'tür. Daha yüksek değerler 5 olur. Dönüşümde yuvarlama yoktur.

| Ölçek | Model | Bölüm | RMSE | MAE | MSE | R² | Accuracy % | Makro F1 | Ağırlıklı F1 | ±1 seviye % |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Saatlik | S1 | Validation | 23,149 | 12,487 | 535,871 | 0,9199 | 72,75 | 0,7053 | 0,7201 | 98,94 |
| Saatlik | S1 | Test | 21,643 | 12,669 | 468,415 | 0,9455 | 75,67 | 0,7349 | 0,7539 | 99,17 |
| Saatlik | S2 | Validation | 14,501 | 5,818 | 210,286 | 0,9686 | 84,14 | 0,8400 | 0,8394 | 99,66 |
| Saatlik | S2 | Test | 11,979 | 5,643 | 143,493 | 0,9833 | 86,99 | 0,8603 | 0,8684 | 99,73 |
| 24 saat | S1 | Validation | 14,491 | 9,036 | 209,995 | 0,9569 | 81,78 | 0,7535 | 0,8137 | 99,84 |
| 24 saat | S1 | Test | 12,958 | 8,627 | 167,918 | 0,9742 | 83,66 | 0,7763 | 0,8336 | 99,97 |
| 24 saat | S2 | Validation | 3,921 | 2,097 | 15,372 | 0,9968 | 95,04 | 0,9362 | 0,9500 | 100,00 |
| 24 saat | S2 | Test | 3,011 | 1,821 | 9,065 | 0,9986 | 96,20 | 0,9439 | 0,9614 | 100,00 |

S2 validation 24 saatlik ±1 oranı yuvarlamadan önce %99,9967 idi. [Tam hassasiyetli karşılaştırma](../results/figures/random_forest_final_test_v1/final_test_comparison.csv) hash'i doğrulanan kayıtlı validation tahminleriyle hesaplandı.

| Test eksi validation | Δ RMSE | RMSE değişimi | Δ Accuracy (yüzde puan) |
|---|---:|---:|---:|
| S1 saatlik | −1,506 | −%6,51 | +2,91 |
| S2 saatlik | −2,522 | −%17,39 | +2,85 |
| S1 24 saat | −1,533 | −%10,58 | +1,87 |
| S2 24 saat | −0,910 | −%23,21 | +1,16 |

S1 saatlik RMSE düşerken MAE 0,181 arttı. Bu iki ölçüt hataların büyüklüğüne farklı ağırlık verir. S2'nin saatlik RMSE'si S1'den %44,65 düşük, doğruluğu 11,32 yüzde puan yüksekti. 24 saatlik RMSE farkı %76,77 oldu. S2 geçmiş gerçek PM2.5 ölçümlerini tahmin anında erişilebilir varsayar. Paketteki geçmiş özellikler yeniden hesaplanmadı. Bu tek adımlı senaryonun sonuçları recursive 24 saat ileri tahmine genellenemez. Özellikler ve model ayarları birlikte değiştiğinden farkın ne kadarının ayarlardan kaynaklandığı belirlenemez.

Her istasyonun aynı bölümü içinde (t−24 saat, t] aralığındaki en az 18 eşleşmiş saat kullanıldı. Validation için 61.823 uç noktadan 61.241'i, test için 61.837 uç noktadan 60.871'i geçerliydi (%98,4378). Testte 966 geçersiz pencerenin ortalamaları boş bırakıldı. S1 ve S2 maskeleri aynıydı. Örtüşen pencereler bağımsız günler değildir. Proje kararında aynı senaryonun ortak saatleri üzerinde %80 saatlik doğruluk ve 100 × (RMSE_LR − RMSE_model) / RMSE_LR ≥ %10 ayrı ayrı sınanacak.

## Sınıflar ve hata dağılımı

| Saatlik seviye | Destek | S1 precision | S1 recall | S1 F1 | S2 precision | S2 recall | S2 F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 7404 | 0,8323 | 0,5113 | 0,6335 | 0,8547 | 0,6619 | 0,7461 |
| 1 | 17733 | 0,7605 | 0,8380 | 0,7974 | 0,8359 | 0,8975 | 0,8656 |
| 2 | 6567 | 0,5312 | 0,5733 | 0,5514 | 0,7537 | 0,7797 | 0,7665 |
| 3 | 15627 | 0,7732 | 0,8355 | 0,8031 | 0,9107 | 0,9211 | 0,9159 |
| 4 | 9517 | 0,7927 | 0,7603 | 0,7762 | 0,9212 | 0,9174 | 0,9193 |
| 5 | 4989 | 0,8794 | 0,8188 | 0,8480 | 0,9485 | 0,9479 | 0,9482 |

En düşük saatlik F1 S1'de seviye 2, S2'de seviye 0 için görüldü. 24 saatlik ortalamada seviye 0 recall değeri S1'de 0,3565 ve S2'de 0,7450 oldu. Genel doğruluk tek başına bu farkı göstermez. [Tüm sınıf skorları ve karışıklık matrisleri](../results/figures/random_forest_final_test_v1/final_test_metrics.json).

| Saatlik RMSE grubu | En düşük (S1 / S2) | En yüksek (S1 / S2) |
|---|---|---|
| İstasyon | Dingling 16,114 / 9,589 | Tiantan 25,065 / 14,630 |
| Günün saati | 07.00 17,552 / 8,462 | 01.00 29,625 / 18,223 |
| Yıl ve ay | Ağustos 2016 11,719 / 5,137 | Ocak 2017 32,764 / 20,389 |

Temmuz kısmi bir aydır. Dönem farkları nedensellik göstermez. [S1](../results/figures/random_forest_final_test_v1/random_forest_S1_test_error_groups.csv) ve [S2](../results/figures/random_forest_final_test_v1/random_forest_S2_test_error_groups.csv) tablolarında işaretli hata tahmin eksi gerçektir. Her gruplamada gözlem sayıları ve ağırlıklı MAE ile MSE tüm test değerleriyle uyuştu.

## Süreler ve grafikler

| Model | Metadata eğitim süresi (s) | Test predict_batch (s) | Ortalama (µs/gözlem) |
|---|---:|---:|---:|
| S1 | 192,326 | 2,087 | 33,75 |
| S2 | 485,509 | 3,568 | 57,70 |

Ölçümler tek toplu çağrıya aittir. Donanım ve sistem yükü süreleri etkileyebilir.

- [RMSE karşılaştırması](../results/figures/random_forest_final_test_v1/01_validation_test_rmse.png)
- [Doğruluk ve saatlik %80 eşiği](../results/figures/random_forest_final_test_v1/02_validation_test_accuracy.png)
- [Saatlik karışıklık matrisleri](../results/figures/random_forest_final_test_v1/03_hourly_confusion_matrices.png)
- [24 saatlik karışıklık matrisleri](../results/figures/random_forest_final_test_v1/04_rolling_confusion_matrices.png)
- [Saatlik sınıf skorları](../results/figures/random_forest_final_test_v1/05_class_scores.png)
- [İstasyon hataları](../results/figures/random_forest_final_test_v1/06_station_errors.png)
- [Gerçek ve tahmin](../results/figures/random_forest_final_test_v1/07_actual_vs_predicted.png)
- [İşaretli hata dağılımı](../results/figures/random_forest_final_test_v1/08_residual_distribution.png)
- [Zaman serisi](../results/figures/random_forest_final_test_v1/09_test_time_series.png)

Zaman serisinde alfabetik ilk istasyon Aotizhongxin ve testin ilk 168 takvim saati kullanıldı. Seçim performanstan bağımsızdır.

## Teslim ve tekrar üretim

Yerel `results/random_forest_final_test_v1/` dizininde iki kırpılmış ve iki ham CSV, iki pencere tablosu, iki grup tablosu, `final_test_comparison.csv`, `final_test_metrics.json` ve `final_test_sources.json` bulunur. Git teslim dizini `results/figures/random_forest_final_test_v1/` dokuz grafik, grup tabloları, metrikler, karşılaştırma ve `figure_sources.json` içerir.

`artifacts/delivery/random_forest_final_test_predictions.zip` yalnızca aşağıdaki iki özgün CSV'yi içerir. Her biri 61.837 veri satırına ve `station,timestamp,y_true,y_pred` şemasına sahiptir. GB modülündeki `read_predictions` ile anahtar ve hedef uyumu kontrol edildi.

| Dosya | SHA-256 |
|---|---|
| random_forest_S1_common_baseline_v1_test.csv | `0c79f5e2d6fb57b8a089ad3b2a2e47b0fa5ed584c44eb6af23d6b4b5252add40` |
| random_forest_S2_common_tuned_v1_test.csv | `b9893137bc1009449d19bd5d3b153ec5701684ab8b2054b3b6779a04445d63c4` |
| ZIP (1.851.485 bayt) | `55099012a7901f6412347f59d7156a0447d793467225fbf30d6fa46efbd48a8e` |

Proje kökünde mevcut çıktıları doğrulamak için aşağıdaki komutları kullanın. Varsayılan `check` test Parquet dosyalarını açmaz. `verify` model yüklemeden kaydedilmiş tahminlerden metrikleri, grup sonuçlarını ve karşılaştırmayı yeniden hesaplar. Her istasyonu tam saat eksenine genişleterek pencere sayılarını, boş değerleri ve ortalamaları bağımsız doğrular. Grafik özetleri ve ZIP baytları da denetlenir.

```powershell
$env:PYTHONPATH = "src"
$env:MPLBACKEND = "Agg"
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p "test_random_forest_final_evaluation.py" -q
.\.venv\Scripts\python.exe -B -m air_quality.models.random_forest.final_evaluation --mode check
.\.venv\Scripts\python.exe -B -m air_quality.models.random_forest.final_evaluation --mode verify
```

İlk üretimde, yalnızca iki sonuç dizini ve teslim ZIP'i henüz yokken, başarılı `check` ile `verify` arasında şu komut çalışır. Mevcut teslimin üzerine yazma girişimi reddedilir.

```powershell
.\.venv\Scripts\python.exe -B -m air_quality.models.random_forest.final_evaluation --mode evaluate
```
