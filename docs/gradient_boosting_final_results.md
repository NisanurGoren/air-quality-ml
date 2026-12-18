# Gradient Boosting nihai test sonuçları

## Kapsam ve sabit model seçimi

S1 ve S2, validation RMSE ile önceden sabitlenmiş `common_tuned_v1`
modelleriyle değerlendirilmiştir. İki model de dış train üzerinde fit edilmiş
hâliyle korunmuştur; eğitim, tuning veya train+validation refit yapılmamıştır.
Ön işleme `shared_pr11_3a1fac5_gb_v1`, CV gözlenen train saatleri üzerindedir.
Bu farklar ortak protokole uygun olarak açıkça raporlanır.

Test dönemi: **24 Temmuz 2016 20:00 – 28 Şubat 2017 23:00**.
Her senaryoda aynı **61837 istasyon-saat** ve aynı gerçek hedefler kullanılmıştır.
Mevcut GB kapsamındaki tahminler sonludur ve negatifler sıfıra kırpılmıştır.
Seviye dönüşümü `shared_upper_inclusive` (0–5) ile, yuvarlanmamış tahminlerden
yapılmıştır. Saatlik seviyeler resmi günlük AQI değildir.

## Saatlik nihai test

| Metrik | S1 tuned | S2 tuned |
|---|---:|---:|
| RMSE (µg/m³) | 22.065882 | 12.311413 |
| MAE (µg/m³) | 13.415028 | 6.585821 |
| MSE | 486.903166 | 151.570895 |
| R2 | 0.943308 | 0.982352 |
| Seviye accuracy | %72.55 | %84.45 |
| Macro F1 | 0.707999 | 0.834754 |
| Weighted F1 | 0.724124 | 0.843221 |
| En fazla bir seviye sapma | %99.00 | %99.70 |

Değerler yalnızca bu tablolarda sunum için yuvarlanmıştır. JSON/CSV tam
hassasiyeti korur. R2 doğruluk yüzdesi değildir. Mevcut GB test kapsamında
S1 saatlik %80 eşiğinin altında, S2 üstündedir. S1'in daha yüksek 24 saatlik
oranı saatlik hedefin yerine kullanılamaz.

S2 bu test döneminde daha düşük hata ve daha yüksek seviye başarısı vermiştir.
Bu gözlem test üzerinden yeni bir model seçimi veya parametre değişikliği
yapmak için kullanılmamıştır. S2 geçmiş gerçek ölçümlerin tahmin anında
erişilebilir olduğu tek adımlı kullanım koşulu altında yorumlanmalıdır.

## 24 saatlik sonuçlar

İstasyon ve test bölümü içinde `(t-24h,t]` hareketli penceresi ve minimum
18 geçerli saat kullanılmıştır. Gerçek ve tahmin ortalamaları aynı saatlerden
hesaplanmıştır. Her senaryoda **60871 geçerli pencere**, **966 kapsam dışı
pencere sonu** vardır. Pencereler örtüşür; bu sayı bağımsız gün sayısı değildir.

| Metrik | S1 tuned | S2 tuned |
|---|---:|---:|
| RMSE (µg/m³) | 13.456409 | 4.156894 |
| MAE (µg/m³) | 9.179626 | 2.484307 |
| R2 | 0.972150 | 0.997342 |
| Seviye accuracy | %81.81 | %95.02 |
| Macro F1 | 0.763539 | 0.927864 |

Ortalama alma, saatlik dalgalanmaları ve sınıf dağılımını değiştirir.
Saatlik ve 24 saatlik başarı bu nedenle ayrı raporlanır.

## Hata analizi ve doğrulama

Saatlik seviye 0'ın seviye 1 tahmin edilmesi S1'de 3475, S2'de 2612 kez
görülmüştür. Seviye 0 recall S1'de yaklaşık %51.94, S2'de %63.94'tür.
Bütün sınıfların precision/recall/F1 ve support değerleri JSON'da bulunur.
İstasyon, günün saati ve yıl-ay bazlı hata tabloları da teslim edilmiştir.

Tahmin CSV hash'leri final kaydıyla eşleşmiştir. 61837 satırın tümündeki
regresyon ve seviye metrikleri yeniden hesaplanarak JSON ile doğrulanmıştır.
24 saatlik sayılar/uygunluk/ortalamalar bağımsız olarak zaman tabanlı rolling
ile yeniden hesaplanmış; 60871 pencerenin metrikleri eşleşmiştir.
Hata gruplarının ağırlıklı MSE/MAE toplamları tam test metrikleriyle tutarlıdır.
S1/S2 anahtarları ve gerçek hedefler birebir eşleşmiştir. Kullanılan
yapılandırma, PR'daki sabit GB nihai test yapılandırmasıyla eşleşmektedir.

## Teslim dosyaları ve kalan ortak karşılaştırma

Özet, grafik, ayrıntılı metrikler ve iki hata tablosu
[`results/figures/gradient_boosting_final_test_v1/`](../results/figures/gradient_boosting_final_test_v1/)
dizinine kaydedilmiştir. Bunlar yerel test çıktılarının doğrulanmış kopyalarıdır.
Büyük satır bazlı tahmin ve pencere CSV'leri Git'e eklenmemiştir;
`GB_Final_Test_Results.zip` teslim paketinde korunur.

**LR/RF/XGBoost ile ortak saat maskesi ve LR'ye göre %10 RMSE azalması
henüz doğrulanmamıştır.** GB'nin bireysel saatlik %80 sonucu proje çapındaki
iki başarı hedefinin tamamlandığı anlamına gelmez. Aynı senaryonun bütün
seçilmiş modellerinin test CSV'leri geldiğinde GB aracının `--mode compare`
adımı ortak saat ve pencere kapsamını oluşturup LR karşılaştırmasını yapar.
Diğer modellerin veya arayüzün kodları bu teslimde değiştirilmemiştir.
