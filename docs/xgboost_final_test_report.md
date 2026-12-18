# XGBoost nihai test değerlendirmesi

S1 ve S2 Tuned modellerinin kayıtlı nihai test çıktıları bağımsız olarak doğrulandı. Saatlik test RMSE S1’de **22,274707 µg/m³**, S2’de **12,722959 µg/m³**. Lineer regresyon referansı, ekip ortak kapsamı ve proje başarı durumu **beklemede (`pending`)**.

## Bağımsız doğrulama

Aşama 18C’nin iki metrik JSON’u ve dört tahmin CSV’si kayıtlı SHA256 değerleriyle eşleşti. Ham ve kırpılmış CSV’ler `float_precision="round_trip"` ile okundu. Her senaryoda istasyon–saat anahtarları benzersizdi. S1 ve S2’nin aynı bölümdeki anahtarları, gerçek hedefleri ve geçerli rolling pencereleri birebir eşleşti. Kırpılmış değerler ham tahminlere `max(0, y_pred_raw)` uygulanarak doğrulandı. Sınıf etiketleri, üst sınırları dahil `shared_upper_inclusive` eşikleriyle tekrar hesaplandı.

Metrikler doğrudan CSV değerlerinden hesaplandı. 24 saatlik ortalamalar, her istasyonda aynı bölümün `(t-24h,t]` aralığındaki en az 18 eşleşmiş saatten oluşturuldu. Regresyon metrikleri ve kapsama değerleri arşivle birebir, iki ölçekteki karışıklık matrisleri ve sınıf destekleri tam sayı düzeyinde eşleşti. Sınıf metriklerinde en büyük mutlak fark **1,11 × 10⁻¹⁶** oldu. Doğrulama girdileri kayıtlı JSON ve CSV dosyalarıydı. [Ortak protokol](final_test_protocol.md) · [S1 test kaydı](../results/metrics/xgboost_S1_common_tuned_v1_test.json) · [S2 test kaydı](../results/metrics/xgboost_S2_common_tuned_v1_test.json)

## Nihai test sonuçları

| Model | Test gözlemi | Geçerli 24 saatlik pencere | 24 saatlik kapsama | Tahmin süresi (sn) | Kırpılan ham tahmin |
| --- | --- | --- | --- | --- | --- |
| S1 Tuned | 61.837 | 60.871 | %98,4378 | 1,448380 | 8 |
| S2 Tuned | 61.837 | 60.871 | %98,4378 | 1,046847 | 29 |

Süreler Aşama 18C’de kaydedilen toplu tahmin süreleridir. RMSE ve MAE µg/m³, MSE (µg/m³)² cinsindendir. R² boyutsuzdur.

| Model | Ölçek | RMSE | MAE | MSE | R² | Accuracy | Makro F1 | Ağırlıklı F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S1 Tuned | Saatlik | 22,274707 | 13,134457 | 496,162554 | 0,942230 | %73,5773 | 0,716539 | 0,733702 |
| S1 Tuned | 24 saatlik | 13,175379 | 8,827478 | 173,590611 | 0,973301 | %82,6469 | 0,770865 | 0,824901 |
| S2 Tuned | Saatlik | 12,722959 | 6,555771 | 161,873678 | 0,981153 | %85,0834 | 0,840046 | 0,849196 |
| S2 Tuned | 24 saatlik | 4,257371 | 2,377511 | 18,125205 | 0,997212 | %95,6482 | 0,937995 | 0,956093 |

## Sınıf performansı

### Saatlik

| Seviye | Gerçek destek | S1 Precision | S1 Recall | S1 F1 | S2 Precision | S2 Recall | S2 F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 7.404 | 0,6915 | 0,5038 | 0,5829 | 0,7898 | 0,6317 | 0,7019 |
| 1 | 17.733 | 0,7423 | 0,7726 | 0,7572 | 0,8210 | 0,8670 | 0,8434 |
| 2 | 6.567 | 0,5065 | 0,5511 | 0,5279 | 0,7318 | 0,7594 | 0,7453 |
| 3 | 15.627 | 0,7673 | 0,8368 | 0,8006 | 0,8981 | 0,9162 | 0,9071 |
| 4 | 9.517 | 0,8016 | 0,7524 | 0,7763 | 0,9111 | 0,8988 | 0,9049 |
| 5 | 4.989 | 0,8652 | 0,8441 | 0,8545 | 0,9328 | 0,9427 | 0,9377 |

### 24 saatlik

| Seviye | Gerçek destek | S1 Precision | S1 Recall | S1 F1 | S2 Precision | S2 Recall | S2 F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 2.278 | 0,7091 | 0,4056 | 0,5161 | 0,9213 | 0,7709 | 0,8394 |
| 1 | 18.026 | 0,8787 | 0,8501 | 0,8642 | 0,9575 | 0,9667 | 0,9621 |
| 2 | 8.082 | 0,6310 | 0,6940 | 0,6610 | 0,9168 | 0,9180 | 0,9174 |
| 3 | 19.103 | 0,8543 | 0,9071 | 0,8799 | 0,9678 | 0,9784 | 0,9731 |
| 4 | 9.219 | 0,8332 | 0,8341 | 0,8336 | 0,9652 | 0,9653 | 0,9652 |
| 5 | 4.163 | 0,9216 | 0,8246 | 0,8704 | 0,9732 | 0,9683 | 0,9707 |

### Karışıklık matrisleri

Satırlar gerçek seviyedir. Her hücre, ilgili modelin tahmin ettiği 0’dan 5’e kadar altı seviyenin gözlem sayısını sütun sırasıyla verir.

**Saatlik**

| Gerçek seviye | S1 tahmin sayıları · 0–5 | S2 tahmin sayıları · 0–5 |
| --- | --- | --- |
| 0 | 3.730 / 3.595 / 43 / 25 / 7 / 4 | 4.677 / 2.669 / 23 / 26 / 5 / 4 |
| 1 | 1.663 / 13.700 / 2.088 / 278 / 4 / 0 | 1.242 / 15.374 / 1.074 / 41 / 2 / 0 |
| 2 | 0 / 997 / 3.619 / 1.946 / 4 / 1 | 2 / 648 / 4.987 / 928 / 2 / 0 |
| 3 | 1 / 163 / 1.385 / 13.077 / 992 / 9 | 1 / 35 / 731 / 14.318 / 542 / 0 |
| 4 | 0 / 0 / 10 / 1.704 / 7.161 / 642 | 0 / 0 / 0 / 628 / 8.554 / 335 |
| 5 | 0 / 0 / 0 / 13 / 765 / 4.211 | 0 / 0 / 0 / 2 / 284 / 4.703 |

**24 saatlik**

| Gerçek seviye | S1 tahmin sayıları · 0–5 | S2 tahmin sayıları · 0–5 |
| --- | --- | --- |
| 0 | 924 / 1.354 / 0 / 0 / 0 / 0 | 1.756 / 522 / 0 / 0 / 0 / 0 |
| 1 | 379 / 15.324 / 2.318 / 5 / 0 / 0 | 150 / 17.426 / 450 / 0 / 0 / 0 |
| 2 | 0 / 759 / 5.609 / 1.714 / 0 / 0 | 0 / 251 / 7.419 / 412 / 0 / 0 |
| 3 | 0 / 3 / 962 / 17.328 / 810 / 0 | 0 / 0 / 223 / 18.691 / 189 / 0 |
| 4 | 0 / 0 / 0 / 1.237 / 7.690 / 292 | 0 / 0 / 0 / 209 / 8.899 / 111 |
| 5 | 0 / 0 / 0 / 0 / 730 / 3.433 | 0 / 0 / 0 / 0 / 132 / 4.031 |

Saatlik S1’de seviye 2 en düşük F1’i verdi (0,5279). Bu sınıftaki 1.946 gözlem seviye 3 olarak tahmin edildi. S2’de en düşük saatlik F1 seviye 0’da görüldü (0,7019) ve 2.669 seviye 0 gözlemi seviye 1’e kaydı. 24 saatlik ortalamalarda iki modelin de en düşük F1’ı seviye 0’dadır. Bu sınıf sonuçları, en düşük konsantrasyon aralıklarında genel Accuracy’nin gizleyebildiği ayrım güçlüğünü gösterir.

## Validation–test karşılaştırması

| Bölüm | İlk istasyon–saat | Son istasyon–saat | Gözlem | Geçerli 24 saatlik pencere | Kapsama |
|---|---|---|---:|---:|---:|
| Validation | 2015-12-18 16:00:00 | 2016-07-24 19:00:00 | 61.823 | 61.241 | %99,0586 |
| Test | 2016-07-24 20:00:00 | 2017-02-28 23:00:00 | 61.837 | 60.871 | %98,4378 |

Δ, test değerinden validation değerinin çıkarılmasıdır. Accuracy farkları yüzde puandır. [Karşılaştırma CSV’si](../results/metrics/xgboost_final_test_comparison.csv) · [S1 validation kaydı](../results/metrics/xgboost_S1_common_tuned_v1_validation.json) · [S2 validation kaydı](../results/metrics/xgboost_S2_common_tuned_v1_validation.json)

| Model | Ölçek | Validation RMSE | Test RMSE | Δ RMSE | Validation MAE | Test MAE | Validation Accuracy | Test Accuracy | Δ Accuracy (puan) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S1 Tuned | Saatlik | 23,701739 | 22,274707 | −1,4270 | 12,955080 | 13,134457 | %70,8636 | %73,5773 | +2,71 |
| S1 Tuned | 24 saatlik | 14,698694 | 13,175379 | −1,5233 | 9,202063 | 8,827478 | %80,9539 | %82,6469 | +1,69 |
| S2 Tuned | Saatlik | 14,129757 | 12,722959 | −1,4068 | 6,471193 | 6,555771 | %82,3755 | %85,0834 | +2,71 |
| S2 Tuned | 24 saatlik | 4,821086 | 4,257371 | −0,5637 | 2,443918 | 2,377511 | %94,2555 | %95,6482 | +1,39 |

Saatlik RMSE test döneminde S1’de %6,02, S2’de %9,96 azaldı. Buna karşılık saatlik MAE her iki modelde de küçük bir artış gösterdi. RMSE büyük mutlak hatalara daha fazla ağırlık verdiğinden bu iki gözlem birlikte mümkündür. Dönemler farklı istasyon–saat gözlemleri içerir. Bu farklar kayıtlı modellerin iki dönemdeki davranışını betimler.

S2 Tuned, aynı test anahtarlarında hem saatlik hem 24 saatlik ölçekte S1 Tuned’dan daha düşük RMSE üretti. Bu performans, S2’nin gerçek geçmiş ölçümlerine zamanında erişebildiği kullanım koşuluna bağlıdır. Rolling metrikleri geriye dönük ortalamaları değerlendirir. Örtüşen pencereler bağımsız gözlem sayısını artırmaz ve 24 saatlik kapsama saatlik kapsamdan farklıdır.

## Nihai test grafikleri

Grafikler seçilen iki XGBoost modelinin kendi değerlendirme kapsamını gösterir. S1 ve S2 saatlik karşılaştırmaları 61.837 eşleşen test gözlemini, 24 saatlik paneller 60.871 geçerli pencereyi kapsar. Ekip ortak başarı durumu ve Linear Regression karşılaştırması `pending` durumundadır.

| Grafik | Akademik yorum |
|---|---|
| [Validation ve test RMSE](../results/figures/xgboost_final_test_v1/01_validation_test_rmse.png) | S1 ve S2’nin test RMSE’si iki zaman ölçeğinde de validation RMSE’sinin altında. Paneller aynı birimi ve aynı eksen aralığını kullanır. Farklar iki ayrı kronolojik dönemi karşılaştırır. |
| [Validation ve test seviye doğruluğu](../results/figures/xgboost_final_test_v1/02_validation_test_accuracy.png) | Kendi saatlik test kapsamlarında S1 %73,58, S2 %85,08 doğruluk verdi. %80 çizgisi saatlik referansı gösterir. 24 saatlik panel, geçerli geriye dönük ortalamaların sınıf doğruluğunu ayrı gösterir. |
| [Saatlik karışıklık matrisleri](../results/figures/xgboost_final_test_v1/03_hourly_confusion_matrices.png) | İki modelde de gerçek seviye 0 sıklıkla seviye 1 olarak tahmin edildi. Ortak renk ölçeği ve hücre sayıları, hata yoğunluğunun model ve sınıf bazında karşılaştırılmasını sağlar. |
| [24 saatlik karışıklık matrisleri](../results/figures/xgboost_final_test_v1/04_rolling_confusion_matrices.png) | Gerçek seviye 0 olan 2.278 pencerenin S1’de 924’ü, S2’de 1.756’sı doğru sınıflandırıldı. Matrislerde sayım birimi geçerli hareketli ortalama penceresidir. |
| [Sınıf bazında Precision, Recall ve F1](../results/figures/xgboost_final_test_v1/05_class_scores.png) | Saatlik F1 bakımından S1’de en düşük sınıf seviye 2 (0,5279), S2’de seviye 0 (0,7019). Alt sıra, 24 saatlik ortalamaların sınıflara göre değişen skorlarını gösterir. |
| [İstasyon bazında saatlik RMSE ve MAE](../results/figures/xgboost_final_test_v1/06_station_errors.png) | S2’nin RMSE ve MAE’si 12 istasyonun tamamında daha düşük. En yüksek RMSE S1’de Wanshouxigong’da (26,44 µg/m³), S2’de Dongsi’de (16,00 µg/m³) görüldü. |
| [Gerçek ve tahmin edilen saatlik PM2.5](../results/figures/xgboost_final_test_v1/07_actual_vs_predicted.png) | Tüm saatlik test gözlemleri ortak eksenlerde çizildi. S2’de noktalar birebir eşleşme doğrusuna daha yakın yoğunlaşırken yüksek konsantrasyonlarda iki modelde de sapmalar görülüyor. |
| [Saatlik hata dağılımları](../results/figures/xgboost_final_test_v1/08_residual_distribution.png) | Kırpılmış tahmin eksi gerçek değer için yüzde 5 ve 95 dilimleri S1’de −30,79 ile +29,34 µg/m³, S2’de −12,80 ile +14,57 µg/m³. Sağ panel merkez bölgesini yakınlaştırır. |

Sekiz PNG 300 DPI olarak kaydedildi. Kaynak ve çıktı SHA256 değerleri, kullanılan renkler, histogram kutu sınırları ve istasyon metrikleri manifestoda bulunur. Üretim komutu depo kökünde yeni bir çıktı diziniyle çalışır. [Grafik manifestosu](../results/figures/xgboost_final_test_v1/figure_sources.json) · [Grafik scripti](../src/air_quality/models/xgboost/final_test_figures.py)

```powershell
$env:PYTHONPATH = "src"
$env:MPLBACKEND = "Agg"
.\.venv\Scripts\python.exe -B -m air_quality.models.xgboost.final_test_figures --output-dir results/figures/xgboost_final_test_reproduction
```

## Ekip karşılaştırması için teslim

`xgboost_final_test_predictions.zip` iki senaryonun kırpılmış test CSV’lerini özgün byte içerikleriyle taşır. Girdi başına 61.837 satır, `station`, `timestamp`, `y_true`, `y_pred` alanları ve mevcut `level_true`, `level_pred` sütunları doğrulandı. ZIP’in boyutu **1.719.021 bayt**, SHA256 değeri `5d96e9f09965bbd4c571a7090cbcf059539e0f788c47d3b1752359efe9ba9cb7`.

| ZIP girdisi | Kaynak CSV SHA256 |
| --- | --- |
| `xgboost_S1_common_tuned_v1_test.csv` | `d195927b70a5617e4e9091680de5acc0ba37dc791890f8aae3897f3b63dd705b` |
| `xgboost_S2_common_tuned_v1_test.csv` | `c76641e23f344f112df35fb2780a7dc71d0775b221ec1d34fa01cfe94adb1e8a` |

Ekip karşılaştırması için aynı senaryodaki Linear Regression ve diğer model çıktıları ortak istasyon–saat anahtarlarına ve gerçek hedefe hizalanacaktır. Saatlik ve 24 saatlik değerlendirmede bütün katılımcı modeller için ortak geçerli saat maskesi uygulanacaktır. Bu rapor, yalnız XGBoost’un doğrulanmış kapsamındaki metrikleri içerir. [Ekip ortak değerlendirme protokolü](final_test_protocol.md)
