# XGBoost ile saatlik PM2.5 tahmini — nihai teknik rapor

**BLM4143 Yapay Zeka · Hava Kalitesi Seviyesi Tahmini · Beyza Ayan**

**Deney durumu** — Dört kayıtlı XGBoost koşusu kronolojik validation bölümünde karşılaştırıldı. Saatlik RMSE’ye göre S1 ve S2 için tuned modeller seçildi. S1 Tuned 23,701739 µg/m³, S2 Tuned 14,129757 µg/m³ validation RMSE verdi. Nihai test sonuçları ekip onayı bekliyor.

## 1. Projenin amacı ve problem tanımı

Amaç, Pekin’deki bir ölçüm istasyonunun belirli bir saatteki PM2.5 konsantrasyonunu (µg/m³) o saat için erişilebilir ölçüm ve zaman bilgileriyle tahmin etmektir. Temel görev denetimli regresyondur. Modelin sürekli çıktısı ayrıca altı PM2.5 seviyesine dönüştürülerek sınıf bazında incelenir. Eşzamanlı ölçümlerle çalışan S1 ve gerçek tarihçeyi kullanan S2, farklı girdi koşullarına yanıt verir.

## 2. Veri setinin kaynağı, boyutu ve özellikleri

Beijing Multi-Site Air Quality Data, UCI Machine Learning Repository’de 501 kimliğiyle yayımlanmıştır. Depodaki veri denetimine göre 12 istasyon dosyası, 1 Mart 2013 00.00–28 Şubat 2017 23.00 döneminde istasyon başına 35.064 saat ve toplam **420.768 istasyon–saat gözlemi** içerir. Ham tablo 18 sütunludur. PM2.5 hedefi dışında PM10, SO₂, NO₂, CO, O₃, sıcaklık, basınç, çiy noktası, yağış, rüzgâr yönü ve hızı bulunur. İstasyon ve saat birlikte benzersiz anahtar oluşturur. Ham veri denetiminde 8.739 PM2.5 etiketi eksik (%2,08), 412.029 etiket gözlenmiştir. [Veri sözleşmesi](data.md) · [Ham veri profili](preprocessing/data_profile.json)

## 3. S1 ve S2 senaryoları

| Senaryo | Ham özellik | Dönüştürülmüş özellik | Tahmin anında gereken bilgi |
|---|---:|---:|---|
| S1 | 35 | 62 | İstasyon, saat `t` için eşzamanlı kirletici ve meteoroloji ölçümleri, eksiklik göstergeleri ve takvim özellikleri. |
| S2 | 73 | 100 | S1 girdileri ve aynı istasyona ait gerçek geçmiş ölçümler. PM2.5 için 1, 2, 3, 6, 12 ve 24 saat gecikmeler, eksiklik göstergeleri, 3/6/12/24 saatlik geçmiş ortalama ve standart sapmalar ile `t−1` ve `t−2` farkı. |

Saat `t` için PM2.5, `No`, hedefin gözlenme bayrağı ve kalite metadata’sı özellik setinin dışındadır. S2 gecikmeleri tam saatlik ızgaradaki `t−k` zamanını temsil eder. Rolling girdiler yalnızca `t` öncesini kapsar. Saat `t` için tahmin üretilirken geçmiş **ölçülmüş** değerlerin zamanında erişilebilir olduğu varsayılır. [Özellik hazırlama kuralları](preprocessing/07_s1_s2_feature_pipeline.md) · [Tam girdi listeleri](xgboost_streamlit_integration.md#ham-girdiler)

## 4. Kronolojik veri ayrımı ve veri sızıntısının önlenmesi

v5 sözleşmesi, hedef uygunluğu filtresinden önce tam saat ızgarasını yaklaşık %70/%15/%15 oranında böler. Bir saatin tüm istasyonları aynı bölümde kalır. Eksik hedefler doldurulmadan model fit ve skor kapsamı dışında tutulur. Aşağıdaki tarih ve sayılar `split_manifest.csv` ve `tuning_contract_manifest.json` kayıtlarına aittir. Test satır sayısı yalnız manifesto bilgisidir.

| Bölüm | İlk saat | Son saat | Manifesto saati | Gözlenen hedef |
|---|---|---|---:|---:|
| Dış eğitim | 2013-03-01 00:00 | 2015-12-18 15:00 | 24.544 | 288.369 |
| Validation | 2015-12-18 16:00 | 2016-07-24 19:00 | 5.260 | 61.823 |
| Nihai test | 2016-07-24 20:00 | 2017-02-28 23:00 | 5.260 | 61.837 |

Doldurma istatistikleri ve kategorik kodlayıcı her CV katının yalnız eğitim bölümünden öğrenilir. Dış validation, CV aday sıralamasına ve early stopping’e girmedi. Bu bölüm, tamamlanmış baseline ve tuned koşularının senaryo içi seçiminde kullanıldı. Bölme sınırından yalnız tahmin anında zaten gözlemlenmiş geçmiş ölçümler geçebilir. Gelecek gözlemleri, aynı saatin hedefini veya sonradan doldurulan hedefleri geçmiş girdi olarak kullanmak bu protokole aykırıdır. [Veri bağlantısı kodu](../src/air_quality/models/xgboost/data_integration.py) · [Saat bazlı CV](../src/air_quality/models/xgboost/cv.py)

## 5. Ortak ön işleme hattı

Kayıtlı Pipeline, ortak `FoldPreprocessor(scale=False)` ile `XGBRegressor` adımlarından oluşur. Doldurulmamış v5 girdide eksiklik göstergeleri korunur. Sayısal boşluklar önce eğitim bölümündeki istasyon medyanları, gerektiğinde havuzlanmış eğitim medyanları ile işlenir. Rüzgâr yokluğu için `__MISSING__` kategorisi kullanılır. `TEMP_DEWP_DIFF`, Magnus yaklaşımıyla bağıl nem ve rüzgâr bileşenleri temel alanlar üzerinden yeniden hesaplanır. İstasyon ve rüzgâr yönü one-hot kodlanır. Kalan sayısal gecikme ve rolling boşlukları eğitim istatistikleriyle işlenir. Ağaç modeli için ölçekleme kapalıdır.

Baseline Pipeline dış eğitim bölümünde, tuning Pipeline’ı kat içinde öğrenir. Seçilen tuned Pipeline’ın son fit’i dış eğitim bölümünün tamamında yapılır. Validation ve inference sırasında kayıtlı dönüşümler uygulanır. Dönüştürülen özellik sırası Transformer, model metadata’sı ve Booster arasında eşleştirilmiştir. [Ortak Transformer](../src/air_quality/features/fold_preprocessor.py) · [Pipeline kodu](../src/air_quality/models/xgboost/pipeline.py)

## 6. XGBoost algoritmasının çalışma mantığı ve tercih gerekçesi

XGBoost, regresyon ağaçlarını ardışık olarak ekleyen gradyan artırma yöntemidir. Her adım, önceki topluluğun kaybının birinci ve ikinci türevlerinden yararlanarak yeni ağacın bölünmelerini ve yaprak değerlerini belirler. Öğrenme oranı yeni ağacın katkısını küçültür. Derinlik, yaprak için gereken asgari ağırlık, satır/sütun örneklemesi ve düzenlileştirme model kapasitesini sınırlar. `hist`, aday bölünmeleri histogramlar üzerinden değerlendirir.

Kirleticiler, meteoroloji ve zaman arasındaki doğrusal olmayan etkileşimleri tablo verisi üzerinde modelleyebilmesi tercih nedenidir. Düzenlileştirme ve kronolojik CV sayesinde kapasite, geleceğe dönük validation dönemi kullanılmadan ayarlanabilir. Gain, permütasyon ve Tree SHAP, model davranışını üç farklı ölçekte incelemeye olanak verir. [Model kodu](../src/air_quality/models/xgboost/model.py)

## 7. Baseline model parametreleri

İki baseline aynı sabit parametrelerle çalıştı. Dört koşuda ortak ayarlar `objective=reg:squarederror`, `eval_metric=rmse`, `tree_method=hist`, `device=cpu`, `random_state=42` ve `n_jobs=1` idi. Early stopping kullanılmadı.

| Parametre | S1 ve S2 Baseline |
|---|---:|
| `n_estimators` | 100 |
| `learning_rate` | 0,10 |
| `max_depth` | 4 |
| `min_child_weight` | 1 |
| `subsample` | 0,80 |
| `colsample_bytree` | 0,80 |
| `reg_alpha` | 0 |
| `reg_lambda` | 1 |

## 8. RandomizedSearchCV ve TimeSeriesSplit optimizasyonu

Her senaryoda `RandomizedSearchCV`, seed 42 ve tek arama işçisiyle **12 aday × 3 kronolojik kat = 36 CV fit** yürüttü. Genişleyen `TimeSeriesSplit(n_splits=3)` dış eğitimin 24.544 saatlik tam manifestosunu kullanır ve saatleri gözlem satırlarına eşler. Ardışık kat sınırında boşluk sıfırdır. Optimizasyon skoru, sıfıra kırpılmış ve yuvarlanmamış tahminlerin negatif RMSE’sidir. Böylece sklearn skorunu en büyükleme, ortalama CV RMSE’sini en küçüklemeye karşılık gelir. En iyi aday `refit=True` ile dış eğitimde bir kez daha fit edildi.

| Kat | Eğitim satırı | Kat doğrulama satırı | Son eğitim saati | İlk kat doğrulama saati |
|---:|---:|---:|---|---|
| 1 | 72.456 | 72.155 | 2013-11-11 15:00 | 2013-11-11 16:00 |
| 2 | 144.611 | 71.871 | 2014-07-25 07:00 | 2014-07-25 08:00 |
| 3 | 216.482 | 71.887 | 2015-04-06 23:00 | 2015-04-07 00:00 |

Arama uzayı ağaç sayısında `100, 200, 300, 500, 800`, öğrenme oranında `0.01, 0.03, 0.05, 0.1, 0.2`, derinlikte `3, 4, 5, 6, 8`, `min_child_weight` için `1, 3, 5, 7` değerlerini içerdi. Satır ve sütun örneklemesi için ayrı ayrı `0.6, 0.8, 1.0`, L1 için `0, 0.01, 0.1, 1`, L2 için `0.1, 1, 5, 10` seçenekleri kullanıldı. Sonuçlar bu sınırlı aday bütçesine aittir. [Arama kodu](../src/air_quality/models/xgboost/optimization.py) · [Kat ve aday denetimi](xgboost_validation_report.md#cv-denetimi)

## 9. En iyi hiperparametreler

| Parametre | S1 Tuned | S2 Tuned |
|---|---:|---:|
| `n_estimators` | 500 | 200 |
| `learning_rate` | 0,03 | 0,10 |
| `max_depth` | 5 | 5 |
| `min_child_weight` | 1 | 7 |
| `subsample` | 0,80 | 1,00 |
| `colsample_bytree` | 1,00 | 0,80 |
| `reg_alpha` | 0,01 | 0 |
| `reg_lambda` | 10,00 | 0,10 |

| Seçilen CV adayı | Kat 1 RMSE | Kat 2 RMSE | Kat 3 RMSE | Ortalama RMSE | Katlar arası std. sapma |
|---|---:|---:|---:|---:|---:|
| S1 · 3. aday | 30,482401 | 23,087361 | 21,528332 | 25,032698 | 3,905730 |
| S2 · 9. aday | 19,366079 | 11,002128 | 11,531812 | 13,966673 | 3,824076 |

[S1 CV grafiği](../results/figures/xgboost_common_validation_v1/s1_cv.png) en küçük ortalama hatada 3. adayı, [S2 CV grafiği](../results/figures/xgboost_common_validation_v1/s2_cv.png) 9. adayı gösterir. Her iki seçili adayın ilk katında hata daha yüksektir. Hata çubukları katlar arası standart sapmadır. CV skorlarıyla sonraki kronolojik dış validation skorları farklı dönemlere aittir.

## 10. Dört deneyin karşılaştırmalı validation metrikleri

Dört deney aynı 61.823 istasyon–saat anahtarını ve gerçek PM2.5 hedefini kullandı. Değerlendirmede `clip_zero` uygulandı. S1 Baseline, S1 Tuned, S2 Baseline ve S2 Tuned için sırasıyla 2, 0, 16 ve 17 negatif ham tahmin sıfıra çekildi. Hesaplamalar tam hassasiyetle yapıldı ve yalnız gösterim yuvarlandı. RMSE ve MAE µg/m³, MSE (µg/m³)² birimindedir. R² regresyonun boyutsuz belirleme katsayısıdır. Accuracy, doğru seviye tahmini oranıdır.

| Saatlik validation | RMSE | MAE | MSE | R² | Accuracy | Makro F1 | Ağırlıklı F1 | ±1 doğruluk |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| S1 Baseline | 24,224096 | 13,754465 | 586,806813 | 0,912306 | 0,690617 | 0,675797 | 0,686133 | 0,988063 |
| S1 Tuned | 23,701739 | 12,955080 | 561,772445 | 0,916047 | 0,708636 | 0,687077 | 0,701147 | 0,988791 |
| S2 Baseline | 15,135738 | 7,204095 | 229,090573 | 0,965764 | 0,804555 | 0,798995 | 0,801211 | 0,996571 |
| S2 Tuned | 14,129757 | 6,471193 | 199,650046 | 0,970164 | 0,823755 | 0,818875 | 0,820652 | 0,997202 |

Tuning saatlik RMSE’yi kendi baseline’ına göre S1’de **%2,16**, S2’de **%6,65** düşürdü. Senaryo karşılaştırması için hata düşüşü `100 × (hata_S1 − hata_S2) / hata_S1` olarak hesaplandı. Accuracy farkları yüzde puandır.

| S1’den S2’ye geçiş | Saatlik RMSE düşüşü | Saatlik MAE düşüşü | Saatlik Accuracy farkı | 24 saatlik RMSE düşüşü |
|---|---:|---:|---:|---:|
| Baseline modeller | %37,52 | %47,62 | +11,39 puan | %64,08 |
| Tuned modeller | %40,39 | %50,05 | +11,51 puan | %67,20 |

[RMSE grafiği](../results/figures/xgboost_common_validation_v1/01_rmse.png) iki zaman ölçeğinde de tuned koşuların baseline’dan düşük hata verdiğini gösterir. [MAE ve R² grafiğinde](../results/figures/xgboost_common_validation_v1/02_mae_r2.png) S2 Tuned’ın 6,471193 µg/m³ saatlik MAE’si ile 0,970164 R²’si ayrı eksenlerdedir. Tuned senaryoların farkı hem girdi kümesini hem seçilmiş parametreleri yansıtır. [Karşılaştırma CSV’si](../results/metrics/xgboost_validation_comparison.csv)

## 11. Saatlik ve 24 saatlik değerlendirme

Saatlik metrikler her istasyon–saat tahminini ayrı değerlendirir. 24 saatlik değerlendirme aynı istasyon ve bölümde `(t−24 saat, t]` penceresindeki eşleşmiş gerçek ve kırpılmış tahminlerin ortalamalarını kullanır. En az **18** eşleşmiş saat koşuluyla dört deneyde de **61.241 / 61.823** geçerli pencere ve **%99,0586** kapsama elde edildi. Bu, saatlik tahminlerin geriye dönük özetidir. Tahmin ufku saatlik kalır.

| 24 saatlik validation | RMSE | MAE | MSE | R² | Accuracy | Makro F1 | Ağırlıklı F1 | ±1 doğruluk |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| S1 Baseline | 15,390940 | 9,827071 | 236,881033 | 0,951423 | 0,795496 | 0,718838 | 0,791258 | 0,997632 |
| S1 Tuned | 14,698694 | 9,202063 | 216,051594 | 0,955695 | 0,809539 | 0,731729 | 0,803992 | 0,997698 |
| S2 Baseline | 5,528851 | 3,004886 | 30,568196 | 0,993731 | 0,925001 | 0,882076 | 0,922450 | 0,999984 |
| S2 Tuned | 4,821086 | 2,443918 | 23,242869 | 0,995234 | 0,942555 | 0,915246 | 0,941417 | 0,999984 |

[Accuracy grafiği](../results/figures/xgboost_common_validation_v1/03_accuracy.png) ile [Makro F1 grafiği](../results/figures/xgboost_common_validation_v1/04_macro_f1.png) iki ölçekteki sınıf sonuçlarını ayrı verir. S2 Tuned’da 24 saatlik doğruluk %94,26, saatlik doğruluk %82,38’dir. Ortalama almak uç dalgalanmaları yumuşatır ve seviye dağılımını değiştirir. Bu nedenle iki ölçek ayrı raporlanır.

Zaman serisi için manifestoda kayıtlı seçim kuralı kullanıldı. Alfabetik ilk istasyon **Aotizhongxin**, validation’a tamamen giren ilk Pazartesi–Pazar haftasında **21–27 Aralık 2015** boyunca incelendi. Görsel seçimine model performansı katılmadı.

| Grafik | S1 Tuned | S2 Tuned | Yorum |
|---|---|---|---|
| Gerçek ve tahmin saçılımı | [S1](../results/figures/xgboost_common_validation_v1/s1_tuned_01_scatter.png) | [S2](../results/figures/xgboost_common_validation_v1/s2_tuned_01_scatter.png) | S1 yüksek konsantrasyonlarda daha geniş saçılım gösterir. S2 noktaları eşleşme doğrusuna daha yakın yoğunlaşır. |
| Saatlik hata dağılımı | [S1](../results/figures/xgboost_common_validation_v1/s1_tuned_02_residuals.png) | [S2](../results/figures/xgboost_common_validation_v1/s2_tuned_02_residuals.png) | Aynı eksenlerde S1’in negatif kuyruğu uzundur. S2 hataları sıfıra daha yakın toplanırken seyrek uç hatalar sürer. |
| Saatlik tahmin serisi | [S1](../results/figures/xgboost_common_validation_v1/s1_tuned_03_hourly.png) | [S2](../results/figures/xgboost_common_validation_v1/s2_tuned_03_hourly.png) | İki model yükseliş ve düşüşleri izler. Yüksek PM2.5 saatlerinde tahmin ile ölçüm arasında ayrışmalar vardır. |
| Geriye dönük 24 saatlik ortalama | [S1](../results/figures/xgboost_common_validation_v1/s1_tuned_04_rolling.png) | [S2](../results/figures/xgboost_common_validation_v1/s2_tuned_04_rolling.png) | Hareketli ortalama kısa dalgalanmaları yumuşatır. Her iki modelde zirve çevresindeki farklar görünür kalır. |

## 12. Karışıklık matrisi ve sınıf bazlı performans

`shared_upper_inclusive` politikası 9,0 / 35,4 / 55,4 / 125,4 / 225,4 µg/m³ dahil üst eşiklerini kullanarak 0–5 seviyelerini üretir. Ekip onayı bekleyen seviyeler, projenin PM2.5 sınıflarıdır. Saatlik ekran etiketi **Geçici saatlik PM2.5 seviyesi** olmalıdır.

| Saatlik gerçek seviye | Destek | S1 Baseline F1 | S1 Tuned P / R / F1 | S2 Baseline F1 | S2 Tuned P / R / F1 |
|---:|---:|---:|---:|---:|---:|
| 0 | 7.310 | 0,468 | 0,677 / 0,353 / 0,464 | 0,598 | 0,783 / 0,543 / 0,641 |
| 1 | 17.997 | 0,715 | 0,677 / 0,809 / 0,738 | 0,795 | 0,778 / 0,862 / 0,818 |
| 2 | 8.984 | 0,519 | 0,542 / 0,549 / 0,546 | 0,710 | 0,728 / 0,744 / 0,736 |
| 3 | 17.889 | 0,789 | 0,784 / 0,822 / 0,803 | 0,888 | 0,889 / 0,905 / 0,897 |
| 4 | 6.413 | 0,725 | 0,754 / 0,716 / 0,735 | 0,868 | 0,888 / 0,869 / 0,878 |
| 5 | 3.230 | 0,840 | 0,944 / 0,753 / 0,838 | 0,935 | 0,958 / 0,929 / 0,943 |

P kesinlik (Precision), R duyarlılık (Recall) değeridir. Makro F1 her seviyeye eşit ağırlık verir. ±1 doğruluk, tahminin gerçek seviyeden en fazla bir sınıf uzak olmasını ölçer.

| Grafik | S1 Tuned | S2 Tuned | Yorum |
|---|---|---|---|
| Saatlik karışıklık matrisi | [S1](../results/figures/xgboost_common_validation_v1/s1_tuned_05_confusion_hourly.png) | [S2](../results/figures/xgboost_common_validation_v1/s2_tuned_05_confusion_hourly.png) | Gerçek seviye 0’ın seviye 1’e kaydığı 4.676 S1 ve 3.314 S2 gözlemi var. Seviye 2 hataları ağırlıkla komşu seviyelere gider. |
| 24 saatlik karışıklık matrisi | [S1](../results/figures/xgboost_common_validation_v1/s1_tuned_06_confusion_24h.png) | [S2](../results/figures/xgboost_common_validation_v1/s2_tuned_06_confusion_24h.png) | Gerçek seviye 0 olan 2.558 pencerenin 1.913’ü S1’de, 903’ü S2’de seviye 1’e kayar. |
| Seviye bazlı P, R ve F1 | [S1](../results/figures/xgboost_common_validation_v1/s1_tuned_07_class_scores.png) | [S2](../results/figures/xgboost_common_validation_v1/s2_tuned_07_class_scores.png) | Seviye 0 her iki tuned modelin saatlik F1 bakımından en zayıf sınıfıdır. 24 saatlik seviye 0 duyarlılığı S1’de %25,22 ve S2’de %64,70’tir. |

Saatlik seviyeleri resmi AQI olarak kullanmak için gereken resmi endeks yöntemi ve veri kapsamı bu uygulamada tanımlı değildir.

## 13. İstasyon bazlı hata analizi

| İstasyon | Validation satırı | S1 Tuned RMSE | S1 Tuned MAE | S2 Tuned RMSE | S2 Tuned MAE |
|---|---:|---:|---:|---:|---:|
| Aotizhongxin | 5.152 | 24,61 | 12,95 | 13,83 | 6,36 |
| Changping | 5.186 | 22,12 | 12,82 | 14,76 | 6,12 |
| Dingling | 5.157 | 21,84 | 10,98 | 16,80 | 6,21 |
| Dongsi | 5.053 | 25,92 | 14,03 | 13,34 | 6,78 |
| Guanyuan | 5.167 | 21,65 | 12,54 | 11,03 | 6,24 |
| Gucheng | 5.193 | 22,98 | 14,29 | 13,03 | 6,81 |
| Huairou | 5.166 | 20,79 | 12,32 | 11,68 | 5,92 |
| Nongzhanguan | 5.197 | 20,09 | 12,02 | 10,96 | 5,93 |
| Shunyi | 5.066 | 25,29 | 12,98 | 16,29 | 6,93 |
| Tiantan | 5.187 | 24,03 | 13,06 | 13,05 | 6,62 |
| Wanliu | 5.202 | 24,79 | 13,63 | 12,96 | 6,32 |
| Wanshouxigong | 5.097 | 29,01 | 13,88 | 19,47 | 7,44 |

[İstasyon hata grafiği](../results/figures/xgboost_common_validation_v1/06_station_errors.png), S2 Tuned’ın 12 istasyonun tamamında S1 Tuned’a göre daha düşük RMSE ve MAE verdiğini gösterir. Her iki modelde RMSE’nin en yüksek olduğu istasyon Wanshouxigong, en düşük olduğu istasyon Nongzhanguan’dır. Bu sonuçlar validation döneminde gözlenmiş istasyonları kapsar. [İstasyon tablosu](../results/figures/xgboost_common_validation_v1/station_validation_metrics.csv)

## 14. Gain Feature Importance

Gain, eğitilmiş Booster’da bir özelliğin kullanıldığı bölünmelerdeki ortalama kayıp azalmasını ölçer. Normalize edilmiş değer, o özelliğin Gain’inin model içindeki özellik Gain’leri toplamına oranıdır. Hesap dönüştürülmüş özellik uzayında yapılır. Normalize paylar ağaç ve modele özgüdür.

- [S1 Gain grafiğinde](../results/figures/xgboost_gain_importance_v1/s1_tuned_gain_top15.png) PM10 %52,67 ile ilk sıradadır. CO %10,50 ve `TEMP_DEWP_DIFF` %7,09 ile izler.
- [S2 Gain grafiğinde](../results/figures/xgboost_gain_importance_v1/s2_tuned_gain_top15.png) `PM2.5_lag_1` %51,08 ve `PM2.5_roll_mean_3` %31,75 pay alır. PM10 %4,35 ile üçüncüdür. S1’de 8, S2’de 26 kullanılmayan özellik tabloda sıfırla korunur.

İlişkili girdiler benzer bölünmeleri mümkün kılar. Bu durumda modelin seçtiği sütunda Gain yoğunlaşabilir. Paylar, açıklanan varyans veya bir özelliğin fiziksel etkisi olarak yorumlanamaz. [Gain yöntem ve veri kaydı](xgboost_gain_importance.md)

## 15. Permutation Importance

Her ham sütun ayrı karıştırıldı ve kayıtlı Pipeline üzerinden yeniden tahmin alındı. Önem, karıştırılmış tahminlerin `clip_zero` RMSE’sinden aynı örneklemin başlangıç RMSE’sinin çıkarılmasıyla hesaplandı. Her özellikte beş tekrar, seed 42 ve ortak **2.000 validation satırı** kullanıldı. Satırlar Gradient Boosting örneklem anahtarlarıyla eşleşir. Örneklem başlangıç RMSE’si S1’de 30,132285, S2’de 17,287417 µg/m³’tür.

- [S1 permütasyon grafiğinde](../results/figures/xgboost_permutation_importance_v1/s1_tuned_permutation_top15.png) en büyük ortalama RMSE artışları PM10’da +48,6005, CO’da +12,3078 ve DEWP’de +11,9581 µg/m³’tür.
- [S2 permütasyon grafiğinde](../results/figures/xgboost_permutation_importance_v1/s2_tuned_permutation_top15.png) `PM2.5_lag_1` +47,3919, PM10 +36,2009 ve `PM2.5_roll_mean_3` +7,7704 µg/m³ ile öndedir.

Dönüştürülmüş `TEMP_DEWP_DIFF` S1’de yüksek Gain alır. Ham sütunun permütasyon değeri sıfırdır çünkü Transformer aynı alanı TEMP ve DEWP’den yeniden üretir. Negatif ΔRMSE, karıştırmanın o örneklemde hata düşürdüğünü bildirir. Bağımlı sütunları tek tek karıştırmak doğal zaman ve ölçüm ilişkilerini bozabilir. Gradient Boosting aynı örneklemde dönüşüm sonrası one-hot gruplarını birlikte karıştırdığından önem büyüklükleri doğrudan eşdeğer değildir. [Permütasyon yöntemi ve veri kaydı](xgboost_permutation_importance.md)

## 16. Global ve lokal Tree SHAP

Tree SHAP 0.54.1, permütasyon örnekleminden seed 42 ile tekrarsız alınan **500 ortak validation satırında**, dönüştürülmüş özellikler ve ham tahmin için çalıştırıldı. `tree_path_dependent` referansı eğitilmiş ağaç yollarındaki gözlem ağırlıklarına dayanır. Global tablolar ortalama mutlak katkıyı, lokal açıklamalar ise işaretli katkıları verir. Pozitif katkı tahmini baz değerden yukarı, negatif katkı aşağı çeker.

| Grafik | S1 Tuned | S2 Tuned | Yorum |
|---|---|---|---|
| Global bar | [S1](../results/figures/xgboost_shap_v1/s1_tuned_shap_bar.png) | [S2](../results/figures/xgboost_shap_v1/s2_tuned_shap_bar.png) | Ortalama mutlak katkıda S1’de PM10 (37,778) ve CO (14,610), S2’de `PM2.5_lag_1` (33,376) ve PM10 (15,892 µg/m³) öndedir. |
| Beeswarm | [S1](../results/figures/xgboost_shap_v1/s1_tuned_shap_summary.png) | [S2](../results/figures/xgboost_shap_v1/s2_tuned_shap_summary.png) | Yatay konum katkıyı, renk özellik değerini kodlar. S1 PM10 ve S2 bir saatlik PM2.5 gecikmesinde yüksek değerler daha geniş pozitif katkı aralığına yayılır. |
| Lokal waterfall | [S1](../results/figures/xgboost_shap_v1/s1_tuned_shap_waterfall.png) | [S2](../results/figures/xgboost_shap_v1/s2_tuned_shap_waterfall.png) | Aynı gözlemde S1 tahminindeki en büyük artış PM10’dan, S2 tahminindeki en büyük artış `PM2.5_lag_1` girdisinden gelir. |

Lokal örnek, seçilen 500 satırın kronolojik olarak ilki olan **Wanshouxigong, 19 Aralık 2015 14.00** gözlemidir. Gerçek PM2.5 **160,000 µg/m³**. S1 baz değeri 80,397049 ve ham tahmini 146,861145 µg/m³, S2 baz değeri 80,382736 ve ham tahmini 160,042007 µg/m³’tür. SHAP katkıları ve baz değerin toplamı, iki modelin her birinde 500 ham tahminle eşleşti. En büyük mutlak fark S1’de 5,4010 × 10⁻⁴, S2’de 1,3699 × 10⁻⁴ µg/m³’tür. Örneklemde tüm ham tahminler sıfırın üzerindedir. Gain, permütasyon ve SHAP sıralamalarındaki benzerlikler modelin hangi bilgilere dayandığını destekler. Nedensel veya fiziksel etki için ayrı bir deney tasarımı gerekir. [SHAP yöntem ve veri kaydı](xgboost_shap_analysis.md)

## 17. Eğitim ve tahmin süreleri

| Deney | Eğitim / son dış eğitim refit’i (sn) | Optimizasyon (sn) | Validation tahmini (sn) |
|---|---:|---:|---:|
| S1 Baseline | 5,487271 | — | 0,195019 |
| S1 Tuned | 20,289721 | 331,563816 | 0,354263 |
| S2 Baseline | 12,216162 | — | 0,631593 |
| S2 Tuned | 18,697815 | 635,143245 | 0,588237 |

[Süre grafiği](../results/figures/xgboost_common_validation_v1/05_times.png) baseline fit, tuning araması ve toplu validation tahminini ayrı gösterir. Tuned `training_seconds` son dış eğitim refit’inin süresidir ve `optimization_seconds` bu süreyi içerir. S2 araması kaydedilen koşuda S1 aramasından uzun sürdü. Tahmin süreleri 61.823 satırlık toplu çalışmaya aittir. Uygulama yanıt süresi için ayrıca ölçüm gerekir.

## 18. Streamlit entegrasyonu

Inference katmanı seçim JSON’uyla sabitlenmiş güvenilir S1 ve S2 Pipeline’larını model, metadata, CV, validation metrikleri ve Transformer SHA256 kontrollerinden sonra yükler. `required_features` giriş sırasını, `predict_one` tekil sözlük çıktısını, `predict_batch` özgün indeksi koruyan DataFrame’i sağlar. Ham ve `clip_zero` PM2.5, birim, zaman ölçeği ve geçici seviye ayrı alanlardır. Girdi doğrulaması 12 istasyonu, 16 rüzgâr yönünü, izin verilen eksiklikleri ve bayrak uyumunu kontrol eder.

Berke’ye teslim belgesinde `st.cache_resource`, güvenilir artifact aktarımı ve hata yönetimi örnekleri bulunur. Yerel `model.joblib`, `metadata.json` ve `cv_results.csv` Git dışında teslim edilir. Tarihçeye erişim doğrulanmadan S2 seçilmemelidir. Inference 61.823’er validation satırında ham, kırpılmış ve seviye çıktıları bakımından arşiv tahminleriyle birebir doğrulandı. [Streamlit teslim belgesi](xgboost_streamlit_integration.md) · [Inference kodu](../src/air_quality/models/xgboost/inference.py)

## 19. Yazılım testleri ve yeniden üretilebilirlik

Develop birleştirme denetiminde **189 XGBoost testi** ve **386 proje testi** geçti (0 başarısız, 0 hata, 0 atlanan). Testler sözleşme doğrulaması, kronolojik CV, politika ve metrik hesapları, artifact bütünlüğü, inference ve sentetik nihai değerlendirme engellerini kapsar. Birim testleri geçici sentetik eğitim ve test girdileriyle çalışır.

Kayıtlı ortam Python 3.12.16, NumPy 2.5.5, pandas 2.3.3, SciPy 1.18.1, scikit-learn 1.9.1, XGBoost 3.4.1, joblib 1.6.0, PyArrow 26.0.1, SHAP 0.54.1 ve Matplotlib 3.11.2 kullanmıştır. Metrik CSV’leri `float_precision="round_trip"` ile okunur. Deney metadata’sı veri ve kod kimliğini, seçim ve grafik manifestoları SHA256 kayıtlarını tutar. Eğitim komutları ve kayıtlı çıktılardan yeniden üretim komutları ilgili teknik belgelerde yer alır.

```powershell
$env:PYTHONPATH = "src"
$env:MPLBACKEND = "Agg"
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p "test_xgboost*.py"
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p "test*.py"
```

## 20. Modelin sınırlılıkları

- Tek bir kronolojik validation dönemi ve aynı 12 istasyon değerlendirildi. Yeni bir döneme veya başka bir izleme ağına genellenebilirlik ayrıca ölçülmelidir.
- S1 eşzamanlı ölçümlerin zamanında gelmesine, S2 bunlara ek olarak gerçek geçmişin kullanılabilirliğine duyarlıdır. Gerçek geçmişle ölçülen performans, geçmiş ölçümlerin bulunmadığı çok adımlı tahminlere doğrudan taşınamaz.
- Düşük PM2.5 seviyelerinin ayrımı zayıftır. 24 saatlik ortalamalar yalnız yeterli kapsaması bulunan pencereleri içerir. S1–S2 karşılaştırması istasyon geçmişine erişim koşullarıyla birlikte okunmalıdır.
- Eski Gradient Boosting deneyleri `shared_pr11_3a1fac5_gb_v1` ön işlemcisini ve gözlenen benzersiz saatlere dayalı CV’yi kullanır. XGBoost, ortak `FoldPreprocessor` ve tam saat manifestosunu kullanır. Güncel Random Forest kayıtları ortak Transformer ve tam manifesto CV’sini paylaşır, ancak farklı model/arama uzayı ve `n_jobs=2` arama paralelliği içerir. Ortak kayıtların sağladığı benzerlik, her deney protokolünü eşitlemez. Ekip karşılaştırması paylaşılan anahtar, gerçek hedef, sınıf kuralı ve pencere kapsamı doğrulanarak yapılmalıdır. [GB deney protokolü](gradient_boosting_protocol_report.md) · [RF validation protokolü](random_forest_validation_report.md)
- Gain korelasyonlu girdilerden birine yığılabilir. Tekil permütasyon fiziksel olarak tutarsız birleşimler üretebilir. SHAP katkıları seçilmiş örnekleme, model yapısına ve referansına bağlıdır. Üç yöntem tahmin davranışını inceler.

## 21. Nihai test protokolü ve bekleyen sonuçlar

[Model seçim kaydı](../results/metrics/xgboost_model_selection.json), dış eğitimde fit edilmiş S1 ve S2 tuned Pipeline’larını sabitler. `final_test_evaluated=false` ve train+validation refit kararı `pending` durumundadır. Nihai testte RMSE, MAE, MSE, R², sınıf, istasyon ve 24 saatlik performans henüz ölçülmedi.

Ayrı `run_final_test.py` akışı test dosyası okumadan önce açık çalıştırma onayı, model seçimine SHA256 ile bağlanan onaylı protokol, mevcut dış eğitim modelinin korunmasına ilişkin `keep_outer_train` kararı ve beklenen Parquet SHA256 değerleri ister. Onay ayrıca `clip_zero`, seviye dönüşümü, rolling kapsamı ve Accuracy ölçeğini (saatlik veya 24 saatlik) sabitler. Şu anki çalıştırıcı kayıtlı dış eğitim Pipeline’larında yalnızca tahmin yapar. Train+validation refit ekipçe seçilirse ayrı bir protokol ve uygulama gerektirir.

Proje hedefi Linear Regression’a göre test RMSE’sinde en az **%10 azalma** ve en az **%80 seviye doğruluğudur**. Hedefler ekipçe onaylanmış ölçek ve ortak test kapsamıyla değerlendirilecektir. İstasyon–saat anahtarları ve gerçek hedef eşleştirildikten sonra 24 saatlik ortalamalar tüm modeller için aynı sonlu saatlerden hesaplanmalıdır. Linear Regression referansı ve ortak kapsam doğrulanana kadar ekip hedeflerinin durumu **beklemede** kalır. [Nihai test çalıştırıcısı](../src/air_quality/models/xgboost/run_final_test.py) · [Proje hedefleri](data.md#hava-kalitesi-seviyeleri)

## 22. Sonuç ve değerlendirme

Saatlik validation RMSE’ye göre senaryo içi seçim `xgboost_S1_common_tuned_v1` ve `xgboost_S2_common_tuned_v1` olmuştur. Tuning iki baseline’ı iyileştirmiştir. S2 Tuned aynı validation gözlemlerinde S1 Tuned’a göre daha düşük hata üretir ve istasyon bazında tutarlı bir avantaj gösterir. Gain, permütasyon ve SHAP, bu modelde kısa PM2.5 geçmişinin önemli rolünü gösterir. S1, eşzamanlı girdilerin mevcut olduğu ve güvenilir tarihçenin sınırlı olduğu kullanım için korunur. Nihai test ve ekip hedefleri hakkında değerlendirme, ortak protokol onayından sonra yapılabilir.

## Kullanılan kaynak dosyaları

- **Veri ve protokol:** [docs/data.md](data.md), [ham veri denetimi](preprocessing/01_data_audit.md), [data_profile.json](preprocessing/data_profile.json), [özellik hazırlama](preprocessing/07_s1_s2_feature_pipeline.md), yerel `artifacts/s1_s2_modeling/02_preprocessed_data/{split_manifest.csv,tuning_contract_manifest.json}`.
- **Deney kayıtları** — [S1 Baseline](../results/metrics/xgboost_S1_common_baseline_v1_validation.json), [S1 Tuned](../results/metrics/xgboost_S1_common_tuned_v1_validation.json), [S2 Baseline](../results/metrics/xgboost_S2_common_baseline_v1_validation.json), [S2 Tuned](../results/metrics/xgboost_S2_common_tuned_v1_validation.json), [karşılaştırma tablosu](../results/metrics/xgboost_validation_comparison.csv), [model seçim JSON’u](../results/metrics/xgboost_model_selection.json) ve yerel koşu metadata’ları, `cv_results.csv` ile `results/predictions/*_validation{,_raw}.csv` dosyaları.
- **Manifestolar:** [Validation](../results/figures/xgboost_common_validation_v1/figure_sources.json), [Gain](../results/figures/xgboost_gain_importance_v1/gain_sources.json), [Permutation](../results/figures/xgboost_permutation_importance_v1/permutation_sources.json), [SHAP](../results/figures/xgboost_shap_v1/shap_sources.json).
- **Önceki XGBoost belgeleri:** [eğitim protokolü](xgboost_real_data_training.md), [validation denetimi](xgboost_validation_report.md), [grafik rehberi](xgboost_validation_figures.md), [Gain](xgboost_gain_importance.md), [Permutation](xgboost_permutation_importance.md), [SHAP](xgboost_shap_analysis.md), [Streamlit teslimi](xgboost_streamlit_integration.md).
- **Uygulama ve ekip kayıtları:** [XGBoost modülleri](../src/air_quality/models/xgboost/), [ortak Transformer](../src/air_quality/features/fold_preprocessor.py), [testler](../tests/), [bağımlılıklar](../requirements.txt), [GB protokolü](gradient_boosting_protocol_report.md), [RF protokolü](random_forest_validation_report.md) ve [RF geçmiş veri denetimi](random_forest_data_audit.md).
