# Gradient Boosting nihai test sonucu

Mevcut dış train modelleri kullanıldı; yeniden eğitim/refit yapılmadı.

| Senaryo | Saatlik RMSE | Saatlik accuracy | 24h RMSE | 24h accuracy |
|---|---:|---:|---:|---:|
| S1 | 22.065882 | 72.55% | 13.456409 | 81.81% |
| S2 | 12.311413 | 84.45% | 4.156894 | 95.02% |

Kapsam yalnız GB tahminleridir. Tüm modellerin ortak maskesi ve LR karşılaştırması henüz doğrulanmadı.
Proje başarı hedefleri bu tek-model raporuyla sonuçlandırılmaz.
PR11 ön işleme ve gözlenen-saat CV farkları arşiv metaverisinde korunur.
