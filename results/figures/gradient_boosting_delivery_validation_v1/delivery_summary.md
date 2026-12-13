# Gradient Boosting validation teslim özeti

Bu dosya mevcut validation sonuçlarından üretilmiştir. Test başarısı değildir.

## Deneyler

| Senaryo | Validation RMSE | MAE | R2 |
|---|---:|---:|---:|
| S1 | 23.5686 | 13.3276 | 0.9170 |
| S2 | 14.1370 | 6.5882 | 0.9701 |

## İstasyon ve zaman hataları

- S1: en yüksek validation RMSE istasyonu Wanshouxigong; RMSE=28.3181, n=5097.
- S2: en yüksek validation RMSE istasyonu Wanshouxigong; RMSE=18.6318, n=5097.
Saat tabloları günün saatini, ay tabloları takvimdeki yıl-ay dönemini gösterir; tek gözlemde R2 tanımsızdır.

## SHAP

Her senaryoda aynı 300 validation satırı, seed=42 kullanılmıştır.
SHAP, sıfıra kırpmadan önceki model çıktısını açıklar; nedensellik göstermez.
- S1: en yüksek ortalama mutlak gruplandırılmış katkılar: PM10, CO, TEMP_DEWP_DIFF.
- S2: en yüksek ortalama mutlak gruplandırılmış katkılar: PM2.5_lag_1, PM10, CO.

## Ön işleme ve CV denetimi

İki sınıf ham v5 train verisinde aynı tam-manifesto CV katlarında ayrı ayrı fit edilmiştir. Önceden doldurma uygulanmamıştır.
- S1 train: üç kattaki farklı satır sayıları: 10, 10, 183.
- S1 validation: üç kattaki farklı satır sayıları: 0, 173, 1.
- S2 train: üç kattaki farklı satır sayıları: 10, 10, 183.
- S2 validation: üç kattaki farklı satır sayıları: 0, 173, 1.
CV tablosu eski gözlenen-saat sınırlarını tam manifesto sınırlarıyla yan yana gösterir. Denetim mevcut modelleri veya aramalarını değiştirmez.

## Teslim ve açık kararlar

- Eğitim/tuning, validation regresyon ve saatlik sınıf çıktıları, ağaç/permutation önemleri ve inference kodu mevcut teslimlerdir.
- Model dosyaları ayrı GB_Streamlit_Models_v1.zip paketindedir; bu rapor modeli tekrar eğitmez.
- Nihai test, tüm modellerin ortak 24 saatlik maskesi ve train/refit tercihi ekip kararı sonrasında tamamlanacaktır.
- Linear Regression karşılaştırması aynı test anahtarları üzerinden ilgili model sorumlusuyla yapılacaktır.
- Streamlit ekran bağlantısını Berke doğrulayacaktır.
- Eski protokol farkları korunur; tüm modellerle birebir eşit protokol iddiası yapılmaz.
