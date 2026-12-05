# Veri ve deney kuralları

## Veri

[UCI 501](https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data) arşivindeki 12 adet `PRSA_Data_*.csv` dosyası `data/raw/` altına çıkarılır. Ham veri değiştirilmez. Beklenen toplam 420.768 kayıttır; eksik değerler `NA` olarak işaretlenmiştir.

Hedef `PM2.5`, satır anahtarı `(station, timestamp)` olur. `timestamp`, year/month/day/hour alanlarından oluşturulur. `No` satır numarasıdır; özellik olarak kullanılmaz. Veri sürümü, ham dosya özetleri, bölme tarihleri ve kullanılan özellikler `data/processed/manifest.json` içinde kaydedilir.

## Ortak ön işleme

- Bütün modeller aynı veri sürümünü ve kronolojik %70/%15/%15 ayrımını kullanır. Aynı saate ait istasyonlar aynı bölmede kalır.
- Öğrenilen doldurma, kodlama ve ölçekleme yalnızca eğitim verisine fit edilir. CV katlarında da bu kural geçerlidir.
- Eksik hedefler yapay etiketlerle tamamlanıp eğitim/değerlendirmeye alınmaz; çıkarılan kayıt sayısı raporlanır.
- İleri/geri doldurma, interpolasyon ve KNN Imputer karşılaştırılır. Geleceği kullanabilecek yöntemler ayrı belirtilir; bölme sınırlarından gelecek bilgi taşınmaz.
- Doldurulan gözlemler işaretlenir; eksik ve aykırı değer kararları kaydedilir.
- Bağıl nem, TEMP ve DEWP üzerinden Magnus yaklaşımıyla türetilir.

## Deneyler

- **S1:** aynı saate ait kirletici/meteoroloji ölçümleri ve takvim özellikleri.
- **S2:** S1 ve istasyon bazında geçmişten üretilen gecikmeli özellikler.
- Aynı saatin hedef PM2.5 değeri hiçbir senaryoda girdi değildir. Saatlik gecikmeler gerçek zaman farkıyla kontrol edilir.
- Hiperparametre aramasında TimeSeriesSplit ve RandomizedSearchCV kullanılır. CV sınırları aynı saatin farklı istasyonlarını ayırmaz.
- Doğrulama verisiyle seçim yapılır; test verisi nihai değerlendirmede kullanılır. Geçmiş gerçek ölçümlerin hangi anda elde olduğu açıklanır.

## Çıktılar

Her model/senaryo için ayrı bir çalışma kimliği kullanılır: `random_forest_S1_v1`.

| Çıktı | Konum |
| --- | --- |
| Metrikler | `results/metrics/<run_id>_<split>.json` |
| Tahminler | `results/predictions/<run_id>_<split>.csv` |
| Grafikler | `results/figures/` |
| Model ve ön işleme pipeline'ı | `artifacts/<run_id>/` |
| Final raporu ve sunum | `docs/` |

Tahmin CSV sütunları: `station,timestamp,y_true,y_pred,level_true,level_pred`.

Metrikler: RMSE (birincil), MAE, MSE, R²; seviye Accuracy, sınıf bazında Precision/Recall, makro/ağırlıklı F1, karışıklık matrisi ve ±1 seviye doğruluğu. Eğitim/tahmin süreleri, istasyon/dönem performansı, permütasyon önemi ve SHAP analizi raporlanır.

Grafikler: gerçek-tahmin saçılımı, zaman serisi, hata dağılımı, özellik önemi ve karışıklık matrisi. Model çıktısında özellik sırası, veri sürümü, parametreler ve bağımlılık sürümleri saklanır. Arayüz eğitimdeki ön işleme pipeline'ını kullanır.

## Hava kalitesi seviyeleri

PM2.5 tahmini, ön rapordaki altı seviye eşiğine dönüştürülür. Saatlik seviyeler ve istasyon bazında sağa hizalı 24 saatlik hareketli ortalama seviyeleri ayrı değerlendirilir; saatlik dönüşüm resmi günlük AQI olarak sunulmaz.

Kesin bölme tarihleri, gecikmeler, RH sabitleri, ondalık/negatif tahmin politikası ve 24 saatlik kapsama koşulu ilk veri entegrasyonunda netleştirilir. S2 için gereken geçmiş ölçümler yoksa arayüz S2 tahmini üretmez.

Başarı hedefleri: topluluk yöntemlerinden en az birinde Linear Regression'a göre test RMSE değerini en az %10 azaltmak ve seviye doğruluğunda en az %80'e ulaşmak.
