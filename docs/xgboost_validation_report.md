# XGBoost validation doğrulaması ve model seçimi

Saatlik validation RMSE, hem S1 hem S2 içinde tuned modeli seçiyor. Seçim, mevcut dış train üzerinde fit edilmiş artifact’leri sabitliyor. Train+validation üzerinde yeniden fit kararı açık. [Karşılaştırma CSV'si](../results/metrics/xgboost_validation_comparison.csv) · [Model seçim kaydı](../results/metrics/xgboost_model_selection.json)

## Veri ve eğitim protokolü

Beijing Multi-Site Air Quality veri setinin v5 doldurulmamış veri sözleşmesi kullanıldı. Her koşuda dış train 288.369, validation 61.823 satır. Ortak validation, aynı sırada 12 istasyonun 2015-12-18 16:00:00 ile 2016-07-24 19:00:00 arasındaki aynı istasyon–saat anahtarları ve PM2.5 hedeflerinden oluşuyor. S1 eşzamanlı ölçümler ve takvim özellikleriyle 35 ham, 62 dönüştürülmüş özellik kullanıyor. S2 geçmişten üretilen lag ve rolling özelliklerini de içeriyor ve 73 ham, 100 dönüştürülmüş özelliğe sahip.

Ortak `FoldPreprocessor`, `scale=False` ile baseline için dış train üzerinde, tuning için her CV katında yalnızca ilgili katın eğitim satırlarında fit edildi. Tuning, tam train saat manifestosu üzerinde genişleyen üç kronolojik kat, 12 aday, seed 42 ve kırpılmış, yuvarlanmamış RMSE kullandı. Aynı saatteki istasyonlar aynı bölümde kaldı. Model seçimine dış validation yalnız bu raporda, sabit eğitim deneylerini karşılaştırmak için girdi.

## Saatlik ve 24 saatlik metrikler

CSV dosyaları `float_precision="round_trip"` ile okundu. Saatlik tahminler ham tahminlerin `clip_zero` uygulanmış haliyle ve yeniden yüklenen Pipeline'ın validation çıktısı ham CSV ile birebir eşleşti. Sırasıyla 2, 0, 16, 17 negatif ham tahmin kırpıldı. RMSE, MAE, MSE, R², Accuracy, F1, karışıklık matrisi, ±1 doğruluk ve sınıf bazlı metrikler CSV’den yeniden hesaplandı. Kayan nokta kontrolü için `rtol=1e-7`, `atol=1e-10` kullanıldı. Tüm kayıtlı metriklerle gözlenen en büyük mutlak fark 0 oldu. Matrisler ve sayaçlar tam eşleşti.

### Saatlik validation

| Deney | RMSE | MAE | MSE | R² | Accuracy | Makro F1 | Ağırlıklı F1 | ±1 doğruluk |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S1 Baseline | 24.224096 | 13.754465 | 586.806813 | 0.912306 | 0.690617 | 0.675797 | 0.686133 | 0.988063 |
| S1 Tuned | 23.701739 | 12.955080 | 561.772445 | 0.916047 | 0.708636 | 0.687077 | 0.701147 | 0.988791 |
| S2 Baseline | 15.135738 | 7.204095 | 229.090573 | 0.965764 | 0.804555 | 0.798995 | 0.801211 | 0.996571 |
| S2 Tuned | 14.129757 | 6.471193 | 199.650046 | 0.970164 | 0.823755 | 0.818875 | 0.820652 | 0.997202 |

### 24 saatlik hareketli ortalamalar

Her deneyde 61.241 geçerli / 61.823 toplam pencere ölçüldü. Kapsama **99.0586%** ve geçerlilik maskesi dört deney için aynı. Pencere, istasyona göre aynı bölüm içinde `(t−24 saat, t]` aralığında en az 18 eşleşmiş saati kullanır. Bu, saatlik tahminlerin geriye dönük hareketli ortalama değerlendirmesidir.

| Deney | RMSE | MAE | MSE | R² | Accuracy | Makro F1 | Ağırlıklı F1 | ±1 doğruluk |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S1 Baseline | 15.390940 | 9.827071 | 236.881033 | 0.951423 | 0.795496 | 0.718838 | 0.791258 | 0.997632 |
| S1 Tuned | 14.698694 | 9.202063 | 216.051594 | 0.955695 | 0.809539 | 0.731729 | 0.803992 | 0.997698 |
| S2 Baseline | 5.528851 | 3.004886 | 30.568196 | 0.993731 | 0.925001 | 0.882076 | 0.922450 | 0.999984 |
| S2 Tuned | 4.821086 | 2.443918 | 23.242869 | 0.995234 | 0.942555 | 0.915246 | 0.941417 | 0.999984 |

S1’de tuning saatlik RMSE’yi 0.522356 µg/m³ (2.16%), S2’de 1.005981 µg/m³ (6.65%) düşürdü. S2 tuned, S1 tuned’a göre saatlik RMSE’de 9.571982 µg/m³ daha düşük hata verdi. S2’nin geçmiş girdilerine erişim gereksinimi nedeniyle iki model de korunuyor. Fark, bu senaryoların mevcut validation sonuçlarını gösterir. Geçmiş özelliklerin ayrı ayrı etkisini ölçmez.

## Sınıf bazlı zayıflıklar

Sınıf politikası `shared_upper_inclusive`. Ekip onayı beklenirken sınıf metrikleri geçicidir. Saatlik sınıflar resmi günlük AQI olarak yorumlanmaz.

| Sınıf | Saatlik destek | S1 Baseline F1 | S1 Tuned F1 | S2 Baseline F1 | S2 Tuned F1 |
| --- | --- | --- | --- | --- | --- |
| 0 | 7.310 | 0.468 | 0.464 | 0.598 | 0.641 |
| 1 | 17.997 | 0.715 | 0.738 | 0.795 | 0.818 |
| 2 | 8.984 | 0.519 | 0.546 | 0.710 | 0.736 |
| 3 | 17.889 | 0.789 | 0.803 | 0.888 | 0.897 |
| 4 | 6.413 | 0.725 | 0.735 | 0.868 | 0.878 |
| 5 | 3.230 | 0.840 | 0.838 | 0.935 | 0.943 |

Sınıf 0 dört modelin de en düşük F1’ine sahip. S1 tuned’da saatlik sınıf 0 recall 35.34% ve 4.676 gözlem seviye 1’e kayıyor. S1 baseline’da sınıf 0 recall 38.48%. S2 tuned aynı sınıfta recall’u 54.31% düzeyine çıkarıyor. Seviye 2, iki tuned modelde de ağırlıkla komşu sınıflar 1 ve 3 ile karışıyor. 24 saatlik sınıf 0 recall S1 tuned için 25.22%, S2 tuned için 64.70%. Tam saatlik ve rolling karışıklık matrisleri özgün metrik JSON’larında bulunuyor.

## Hiperparametreler ve süreler

| Deney | n_estimators | learning_rate | max_depth | min_child_weight | subsample | colsample_bytree | reg_alpha | reg_lambda |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S1 Baseline | 100 | 0.1 | 4 | 1 | 0.8 | 0.8 | 0 | 1 |
| S1 Tuned | 500 | 0.03 | 5 | 1 | 0.8 | 1 | 0.01 | 10 |
| S2 Baseline | 100 | 0.1 | 4 | 1 | 0.8 | 0.8 | 0 | 1 |
| S2 Tuned | 200 | 0.1 | 5 | 7 | 1 | 0.8 | 0 | 0.1 |

Bütün modeller `reg:squarederror`, `hist`, CPU, seed 42 ve tek XGBoost iş parçacığı ile kayıtlı.

| Deney | Train / son refit (sn) | Optimizasyon (sn) | Validation tahmini (sn) | En iyi CV RMSE |
| --- | --- | --- | --- | --- |
| S1 Baseline | 5.487271 | — | 0.195019 | — |
| S1 Tuned | 20.289721 | 331.563816 | 0.354263 | 25.032698 |
| S2 Baseline | 12.216162 | — | 0.631593 | — |
| S2 Tuned | 18.697815 | 635.143245 | 0.588237 | 13.966673 |

Tuned koşularda `training_seconds` dış train üzerindeki son refit süresidir. `optimization_seconds` bu süreyi içerir. Zamanlar kaydedilen koşu ortamına aittir.

## CV denetimi

| Kat | Train satırı | CV validation satırı | Son train saati | İlk CV validation saati |
| --- | --- | --- | --- | --- |
| 1 | 72456 | 72155 | 2013-11-11 15:00:00 | 2013-11-11 16:00:00 |
| 2 | 144611 | 71871 | 2014-07-25 07:00:00 | 2014-07-25 08:00:00 |
| 3 | 216482 | 71887 | 2015-04-06 23:00:00 | 2015-04-07 00:00:00 |

Her iki CV dosyasında 12 benzersiz aday ve 36 kat skoru doğrulandı. Aşağıdaki aday numaraları CV CSV’deki 1 tabanlı satır sırasıdır. Negatif sklearn skorları pozitif RMSE olarak gösteriliyor. Ortalamalar, popülasyon standart sapmaları ve aday sıraları üç kat skorundan yeniden hesaplandı ve kayıtlarla eşleşti. En iyi adayın parametreleri CV CSV, model metadata’sı ve yüklenen modelde aynı. Son refit’in dış train üzerinde yapıldığına dair kayıt, refit süresi ve ağaç sayısı tutarlı. Artifact tek başına fit sırasında kullanılan satırların bağımsız kanıtı değildir.

### S1 tuned

En iyi aday **3**. CV RMSE **25.032698** ve standart sapma **3.905730**.

| Aday | Kat 1 RMSE | Kat 2 RMSE | Kat 3 RMSE | Ort. RMSE | Std. sapma | Sıra |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 32.343327 | 23.416488 | 22.241606 | 26.000474 | 4.510649 | 8 |
| 2 | 34.926767 | 27.289182 | 27.809503 | 30.008484 | 3.484232 | 11 |
| 3 | 30.482401 | 23.087361 | 21.528332 | 25.032698 | 3.905730 | 1 |
| 4 | 33.367628 | 25.480896 | 25.903138 | 28.250554 | 3.622422 | 10 |
| 5 | 31.493021 | 23.257449 | 22.262117 | 25.670863 | 4.136893 | 7 |
| 6 | 32.393110 | 23.881232 | 21.804856 | 26.026399 | 4.581054 | 9 |
| 7 | 31.107204 | 23.008947 | 22.592617 | 25.569589 | 3.919372 | 5 |
| 8 | 30.740270 | 23.334380 | 21.556130 | 25.210260 | 3.977127 | 2 |
| 9 | 31.550554 | 23.349767 | 21.971699 | 25.624007 | 4.228297 | 6 |
| 10 | 30.715185 | 23.888433 | 21.856304 | 25.486641 | 3.789076 | 4 |
| 11 | 30.787695 | 23.141597 | 21.789746 | 25.239679 | 3.961669 | 3 |
| 12 | 38.664665 | 30.883762 | 31.848120 | 33.798849 | 3.463103 | 12 |

### S2 tuned

En iyi aday **9**. CV RMSE **13.966673** ve standart sapma **3.824076**.

| Aday | Kat 1 RMSE | Kat 2 RMSE | Kat 3 RMSE | Ort. RMSE | Std. sapma | Sıra |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 20.426536 | 10.921372 | 11.666277 | 14.338062 | 4.315929 | 5 |
| 2 | 22.347714 | 16.188552 | 16.423011 | 18.319759 | 2.849802 | 11 |
| 3 | 20.353991 | 11.141946 | 11.591613 | 14.362517 | 4.240588 | 6 |
| 4 | 22.168588 | 15.041329 | 15.230406 | 17.480108 | 3.316155 | 10 |
| 5 | 20.881265 | 10.629325 | 11.220514 | 14.243702 | 4.699668 | 4 |
| 6 | 19.837823 | 10.987351 | 11.771855 | 14.199010 | 4.000085 | 3 |
| 7 | 20.980406 | 12.438006 | 12.739754 | 15.386055 | 3.957721 | 9 |
| 8 | 19.742778 | 10.910645 | 11.656268 | 14.103230 | 3.999363 | 2 |
| 9 | 19.366079 | 11.002128 | 11.531812 | 13.966673 | 3.824076 | 1 |
| 10 | 19.276050 | 12.287367 | 12.529699 | 14.697705 | 3.238890 | 8 |
| 11 | 20.225074 | 11.563271 | 11.837713 | 14.542019 | 4.020088 | 7 |
| 12 | 26.595565 | 20.464292 | 20.723190 | 22.594349 | 2.831261 | 12 |

## Bütünlük ve kaynak kimliği

Dört model, model metadata’sı, validation metrik JSON’u, ortak ve ham tahmin CSV’leri ile iki CV CSV dosyası okunabildi. Run ID, senaryo, metrik kimlikleri, SHA256 kayıtları, çekirdek parametreler ve bağımlılık sürümleri tutarlı. Baseline ve tuned girdilerinin train ve validation SHA256 kayıtları senaryo içinde aynı ve mevcut dosyalarla eşleşiyor. Ortak hedef, anahtar, bağlam ve manifesto dosyaları senaryolar arasında da aynı kimliği taşıyor.

Her modelin ham sırası metadata, veri sözleşmesi ve Pipeline ile, dönüştürülmüş sırası Transformer ve Booster ile eşleşti. Ortak Transformer kaynak commit’i `e057c89ecc5bf82123e43ebb2af95986c3185016`, yerel SHA256 değeri `f6601f93808038afa6844b952aef13db4c8679119c27387f042385e585afa975`. Ortam sürümleri dört metadata kaydında ve yerel ortamda aynı. python 3.12.16, numpy 2.5.5, pandas 2.3.3, scipy 1.18.1, scikit-learn 1.9.1, xgboost 3.4.1, joblib 1.6.0, pyarrow 26.0.1, shap 0.54.1, matplotlib 3.11.2.

| Deney | Kayıtlı XGBoost commit | working_tree_dirty | Model SHA256 | Metadata SHA256 |
| --- | --- | --- | --- | --- |
| S1 Baseline | `94881da` | false | `afd2c8bb53731cccd0300e3e6d64bb733deb0de620b626a7dcfd3e00839e3737` | `0ea2a3e497655fed2fbadaddd75da18de340a538bc402ed38fb634f823501569` |
| S1 Tuned | `ce2e2b2` | true | `30a8f608700891711b9bbd014143a5e6cc0c2d203ace7c211bcf3936972847b2` | `df6cb5aedd09e48079c4172b8b1d61c796e563c8e5599e844ee188f621021047` |
| S2 Baseline | `94881da` | true | `fbec1b5dd7625df98cfc961c44011c6630eb17f7b6361709258e91d6f7b1db07` | `c9915e26f2188bc20693dd9cbbe6f4f7d5b4967f75d3fa6b3414a774b5e209cf` |
| S2 Tuned | `ce2e2b2` | true | `96f31ca0aff06dadcfff8f06b3cab95a78c7d7057b672e87f813127bf25c9e78` | `894f94e6c0ba9b7f83e4b4b5aba511bfbd2eec2948f10b69ca676dc584bf2fe7` |

S1 baseline temiz olarak kaydedilmiş. Diğer üç deneyde çalışma ağacı kirli ve XGBoost kaynak commit’i doğrulanmış olarak kayıtlı. İki eğitim commit’i arasında XGBoost kaynaklarında veya ortak Transformer’da fark yok. Denetim öncesi güncel Git durumu yalnız mevcut XGBoost deney çıktılarını gösteriyordu. Bu bulgular kirli durumun önceki deney çıktılarından kaynaklandığı açıklamasıyla uyumlu. Tarihsel çalışma ağacındaki tüm yollar için ayrı bir durum kaydı bulunmadığından o andaki diğer dosyalar hakkında kesin hüküm verilemez.

## Sınırlamalar

- Sonuçlar tek bir kronolojik validation dönemi ve kayıtlı aday bütçesiyle sınırlı. Bu aşamada model yeniden fit edilmedi, arama tekrar açılmadı ve nihai test değerlendirilmedi.
- S2, geçmiş PM2.5 ölçümleri dahil sözleşmedeki geçmiş özelliklerin tahmin anında erişilebilir olmasına bağlı. 24 saatlik metrikler yalnız geçerli pencereleri kapsıyor.
- Modeller arası kıyas için ön işleme sürümü, CV kat sınırları ve sınıf/kapsama politikaları birlikte belirtilmeli. Eski Gradient Boosting `shared_pr11_3a1fac5_gb_v1` koşuları ayrı ön işleyici ve gözlenen saatler üzerinden kurulan katları kullanıyor. PR #18’deki Gradient Boosting defter kayıtları `v6.6_locked_derived_order_audit` ve satır tabanlı `TimeSeriesSplit(n_splits=3, gap=0)` bildiriyor. Bu rapor yalnız dört XGBoost koşusunu sıralıyor. [Gradient Boosting protokolü](gradient_boosting_common_preprocessing.md)
