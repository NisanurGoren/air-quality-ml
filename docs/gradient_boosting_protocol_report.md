# Gradient Boosting deney protokolü ve teslim durumu

## Kayıtlı deneyler

Veri sürümü: `air_quality_s1_s2_v5_unimputed_pretransform_contract`.
Ön işleme sürümü: `shared_pr11_3a1fac5_gb_v1`.
Kaynak commit: `3a1fac5ca5b65a0780bf934e8da36b54c019d754`.

| Senaryo | Run ID | CV RMSE | Validation RMSE |
|---|---|---:|---:|
| S1 | gradient_boosting_S1_common_tuned_v1 | 24.767586972160974 | 23.56862279125918 |
| S2 | gradient_boosting_S2_common_tuned_v1 | 13.432811394176168 | 14.137033121706104 |

RandomizedSearchCV 12 aday ve üç kronolojik kat kullanır. Katlar eğitim
verisindeki gözlenen benzersiz saatlerden üretilir; aynı saatin istasyonları
bölünmez. Gap=0; model ve arama random_state=42. Ön işleme her katın yalnızca
eğitim kısmına fit edilir. CV RMSE ve validation tahminlerinde negatifler
sıfıra kırpılır. Hesaplama sırasında metrikler yuvarlanmaz.

Parametreler CV RMSE ile seçilir. En iyi pipeline tüm dış train üzerinde
refit edilip ayrı validation üzerinde değerlendirilmiştir. Bu işlem
train+validation refit değildir. Test verileri kullanılmamıştır.

| Parametre | S1 tuned | S2 tuned |
|---|---:|---:|
| n_estimators | 300 | 200 |
| learning_rate | 0.05 | 0.1 |
| max_depth | 4 | 4 |
| min_samples_leaf | 10 | 20 |
| subsample | 0.8 | 0.8 |

## Validation karşılaştırması

Aşağıdaki tabloda yalnızca sunum için yuvarlama yapılmıştır.

| Senaryo | Deney | RMSE | MAE | R2 |
|---|---|---:|---:|---:|
| S1 | Baseline | 24.2438 | 14.2308 | 0.9122 |
| S1 | Tuned | 23.5686 | 13.3276 | 0.9170 |
| S2 | Baseline | 15.5279 | 7.6831 | 0.9640 |
| S2 | Tuned | 14.1370 | 6.5882 | 0.9701 |

RMSE, S1'de yaklaşık %2.78, S2'de %8.96 azalmıştır. Her iki senaryoda
aynı ön işleme sürümündeki tuned model baseline'dan daha düşük validation
RMSE üretmiştir; mevcut protokolde test adayı ilgili common_tuned_v1'dir.
R2 bir doğruluk yüzdesi değildir. S2, geçmiş gerçek ölçümlerin tahmin anında
erişilebilir olduğu tek adımlı kullanım koşulu altında yorumlanmalıdır.

## Açıklanabilirlik

Eğitim kaynaklı ağaç önemlerinde S1 için PM10, S2 için PM2.5_lag_1 öndedir.
Aynı 2000 validation satırındaki beş tekrarlı permutation analizi de bu
özelliklerin etkisini desteklemektedir.

| Senaryo | Özellik | Ortalama RMSE artışı |
|---|---|---:|
| S1 | PM10 | 49.7625 |
| S1 | CO | 15.7709 |
| S1 | TEMP_DEWP_DIFF | 6.6908 |
| S2 | PM2.5_lag_1 | 58.2559 |
| S2 | PM10 | 37.8936 |
| S2 | PM10_lag_1 | 6.1005 |

Permutation RMSE artışı yüzde veya nedensellik değildir; katkılar toplanıp
toplam hata açıklaması yapılmaz. Örneklem baseline RMSE değerleri S1 için
28.7783, S2 için 16.7060'dır; tam validation RMSE'nin yerine kullanılmaz.
One-hot kategoriler birlikte; lag, türetilmiş özellik ve eksiklik bayrakları
ayrı karıştırılır. Bağımlı özelliklerin karıştırılması gerçek dışı birleşimler
üretebilir. Tekrar standart sapması güven aralığı değildir.

SHAP ve istasyon/zaman hata analizi için `delivery_analysis` aracı eklenmiştir.
Gerçek yerel çalıştırmanın bulguları üretilen `delivery_summary.md` içindedir;
araç eklenmiş olması analiz çıktılarının üretildiği anlamına gelmez.
SHAP ham GBR çıktısını (sıfıra kırpmadan önce), dönüştürülmüş özellik uzayında
açıklar; nedensellik olarak sunulmaz.

## Saatlik sınıf değerlendirmesi

Aynı 61823 validation gözleminde `shared_upper_inclusive` kullanılmıştır.

| Metrik | S1 tuned | S2 tuned |
|---|---:|---:|
| Accuracy | 0.697815 | 0.814907 |
| Macro F1 | 0.679797 | 0.811226 |
| Weighted F1 | 0.692097 | 0.812188 |
| En fazla bir seviye sapma oranı | 0.988386 | 0.996943 |

S2 bu ayarla saatlik validation'da %80'i geçer. Nihai test başarısı veya ekip
politikasının onaylandığı sonucu çıkarılmaz. Saatlik seviyeler resmi günlük
AQI değildir. Önceki bir ondalığa kesme önerisi ile shared_upper_inclusive
aynı değildir; nihai değerlendirmede seçilen politika açıkça kaydedilmelidir.

## Veri denetimi ve kalan protokol farkları

Nisa'nın `6390b7e` commit'indeki `docs/random_forest_data_audit.md` raporu,
v5 train/validation geçmiş özelliklerinde şüphe edilen önceden doldurulmuş
lag/rolling sorununa dair bulgu olmadığını bildirir. Altı ortak paket hash'i
S2 common_tuned_v1 metaverisiyle de eşleşmektedir. Bu bulgu bütün üretim
sürecinin kaynak kod düzeyinde sızıntısızlığının kesin kanıtı değildir.

Bizim CommonFoldPreprocessor ile PR #13 ortak FoldPreprocessor eşit kabul
edilmez. `delivery_analysis --mode audit`, aynı ham v5 train ve tam-manifesto
TimeSeriesSplit(3), gap=0 katlarında her sınıfı ayrı fit edip hem train hem
validation çıktılarını karşılaştırır. Önceden StationMedianImputer uygulanmaz.
Bu işlem regresyon modeli eğitimi veya parametre araması yapmaz.

Araç eski gözlenen-saat CV sınırları ile tam-manifesto sınırlarını da kaydeder.
Mevcut deneyler eski protokolde korunur; ortak yeni protokolle üretilmiş gibi
sunulmaz. Farkların kabul edilmesi veya tekrar eğitim gereksinimi ekip kararıdır.

## Teslimler ve kalan işler

Tamamlanan işler: S1/S2 baseline ve tuning; validation regresyon ve saatlik
sınıf raporları; grafikler; ağaç ve permutation önemleri; tekil/toplu inference.
Inference her senaryodaki 61823 validation tahminiyle doğrulanmıştır.
Dört model/metadata dosyası ve hash manifestosu içeren ayrı model ZIP'i hazırdır.

Son analiz aracı çalıştırılınca SHAP, istasyon/saat/yıl-ay hata tabloları ve
doğrudan protokol denetimi aynı teslim dizininde toplanır. Test komutları ve
çıktı dizinleri `gradient_boosting_delivery.md` belgesindedir; test sayısı yeni
eklerle değiştiğinden bu belgede sabit bir sayı üzerinden tamamlanma iddiası
kurulmaz.

Kalan ekip kararları ve nihai işler:
- Mevcut train modelleri veya sabit parametrelerle train+validation refit tercihi.
- Ön işleme/CV farklarının nihai karşılaştırmada nasıl ele alınacağı.
- 24 saatlik hareketli pencere için minimum 18 saat ve tüm modellerin ortak maskesi.
- Nihai test regresyon/seviye metrikleri ve tahmin/seviye CSV'leri.
- Bilal'in Linear Regression sonuçlarıyla aynı test anahtarlarında karşılaştırma.
- Berke'nin Streamlit ekran bağlantısını doğrulaması; final raporu ve sunum.

Model dosyaları ve satır bazlı tahmin CSV'leri kaynak kod PR'ına eklenmez.
