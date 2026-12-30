# Ortak nihai test protokolü

Bu protokol, hava kalitesi projesinde S1 ve S2 için sabitlenmiş modellerin nihai test sonuçlarını aynı veri kapsamı ve metrik kurallarıyla değerlendirmek için kullanılır. Beyza, Nisanur, Zeynep, Emre, Bilal ve Berke’nin protokolü onayladığı, bu çalışma oturumundaki **Aşama 18B** talebinde kullanıcı tarafından bildirildi.

## Model ve veri kapsamı

- Mevcut dış eğitim (`outer train`) bölümünde eğitilmiş modeller ve seçilmiş parametreler korunur. Karar `keep_outer_train` olarak kaydedilir. Train+validation refit uygulanmaz.
- Ortak v5 veri paketinin kimliği, Aşama 9B’de doğrulanan `s1_s2_preprocessed_contract.zip` paketinin kayıtlı dosya özetlerine dayanır. Çalıştırma sırasında test dosyaları bu referanslarla doğrulanır.
- S1 ve S2 ayrı değerlendirilir. Her senaryonun Linear Regression referansı o senaryoya ait olmalıdır. Model kimliği, veri sürümü, ön işleme sürümü, CV katlarının oluşturulma yöntemi ve varsa sınır veya arama ayarı farkları her deney için açıkça raporlanır. Örneğin XGBoost ve güncel Random Forest kayıtları tam train saat manifestosunu ve ortak `FoldPreprocessor`'ı kullanır. Kayıtlı Gradient Boosting deneyleri `shared_pr11_3a1fac5_gb_v1` ön işleme sürümünü ve gözlenen train saatlerinden kurulan katları kullanır. [XGBoost teknik raporu](xgboost_final_report.md) · [Random Forest veri denetimi](random_forest_data_audit.md) · [Gradient Boosting protokol kaydı](gradient_boosting_protocol_report.md)
- Nihai test bir sonuç ölçümüdür. Bu sonuç üzerinden model seçimi, hiperparametre araması, eğitim veya refit açılmaz. [Veri ve deney kuralları](data.md)

## Ortak saatlik kapsam

1. Her model, senaryo ve test bölümü için `station`, `timestamp`, `y_true` ve `y_pred` alanlarını teslim eder. İstasyon ve tam saat anahtarı benzersiz olmalı ve onaylı test anahtarlarıyla hizalanmalıdır. Aynı anahtardaki gerçek PM2.5 değeri bütün kayıtlarda ortak referansla eşleşmelidir. Yinelenen veya bölüm dışı anahtarlar ve çelişen gerçek değerler düzeltilmeden karşılaştırma sonuçlandırılmaz.
2. Her senaryoda Linear Regression dahil karşılaştırılan bütün modeller için **tek ortak geçerli saat maskesi** kullanılır. Gerçek değeri ve tüm model tahminleri sonlu olan saatler kabul edilir. Eksik tahminler geçersiz saat olarak kaydedilir. Rapor, kapsamdaki model kimliklerini, ortak saat sayısını, toplam anahtar sayısını ve dışlanan saatlerin nedenlerini içerir.
3. `clip_zero` politikası sonlu negatif tahminleri 0 µg/m³’e kırpar. Saatlik regresyon ve seviye dönüşümü bu tahminleri kullanır. [Tahmin politikası](../src/air_quality/models/xgboost/prediction_policy.py)

## Sınıf politikası ve 24 saatlik pencere

`shared_upper_inclusive` politikası PM2.5 konsantrasyonunu aşağıdaki seviyelere dönüştürür. Sonlu değerler yuvarlanmadan karşılaştırılır. Saatlik seviyeler, projeye ait PM2.5 konsantrasyon kategorileridir. [Ortak seviye dönüşümü](../src/air_quality/models/xgboost/evaluation.py) · [Gradient Boosting ile paylaşılan uygulama](../src/air_quality/models/gradient_boosting/classification_report.py)

| Seviye | PM2.5 aralığı (µg/m³) |
|---:|---|
| 0 | 0 ≤ PM2.5 ≤ 9,0 |
| 1 | 9,0 < PM2.5 ≤ 35,4 |
| 2 | 35,4 < PM2.5 ≤ 55,4 |
| 3 | 55,4 < PM2.5 ≤ 125,4 |
| 4 | 125,4 < PM2.5 ≤ 225,4 |
| 5 | PM2.5 > 225,4 |

Her istasyon ve test bölümü içinde `(t-24h,t]` penceresi kullanılır. Pencerenin geçerli olması için **en az 18 ortak geçerli saat** gerekir. Gerçek ve kırpılmış tahmin ortalamaları yalnızca bu ortak saatlerden hesaplanır. Bir pencere uç noktası tüm modellerde aynı anahtarı ve aynı ortak saatleri kullanır. Geçerli pencere sayısı ile test anahtarı sayısına oranı kaydedilir. Pencere ortalamaları aynı sınıf kuralıyla seviyeye çevrilir ve 24 saatlik doğruluk ayrı raporlanır. [Rolling değerlendirme uygulaması](../src/air_quality/models/xgboost/rolling_evaluation.py)

## Başarı ölçütleri ve raporlama

| Hedef | Ölçüm |
|---|---|
| En az %80 seviye doğruluğu | Ortak saatlik maske üzerinde doğru seviye tahmini oranı ≥ 0,80 |
| Linear Regression'a göre en az %10 RMSE azalması | Aynı senaryonun aynı ortak saatleri üzerinde `100 × (RMSE_LR − RMSE_model) / RMSE_LR` ≥ %10 |

Eşikler yuvarlanmamış metriklere uygulanır. Hedef karşılanmadığında ölçülen değer ve hedef durumu aynen raporlanır. Linear Regression referansı veya ekip ortak kapsamı henüz doğrulanmamışsa iki hedef için değerlendirme beklemede kalır. Saatlik ve 24 saatlik sonuçlar, kullanılan ortak kapsam ve model protokolleriyle birlikte sunulur.

## Aşama 18B durumu

**Nihai test, Linear Regression karşılaştırması, ekip ortak kapsamı ve başarı hedefleri henüz değerlendirilmedi.** Bu aşama ekip kararının ve çalıştırıcı yapılandırmasının kaydını tamamlar. Tek bir modelin daha sonra üretilen sonuçları kendi kapsamını gösterir. Ekip karşılaştırması için bu protokoldeki ortak maske ve referans adımları ayrıca uygulanır.
