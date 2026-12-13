# Gradient Boosting saatlik validation seviye değerlendirmesi

Bu rapor mevcut S1/S2 common_tuned_v1 validation tahminlerini kullanır.
Model eğitmez/yüklemez, Parquet veya test verisi açmaz. Ortak nihai test,
24 saatlik maske ve train/refit kararlarından ayrı bir validation analizidir.

## Kaynaklar

Mevcut `validation_report.load_results` kontrolleri tekrar kullanılır:
S1/S2 baseline ve tuned metadata sürümleri, senaryo/split kimliği, özellik
sırası ve aynı senaryodaki girdi hash'leri kontrol edilir. Tuned tahmin
CSV'lerinin regresyon metrikleri metadata ile karşılaştırılır. S1/S2
station/timestamp/y_true anahtarları sıralanıp eşitliği doğrulanır.

Saatlik rapor ayrıca negatif/sonsuz/eksik değerleri, yinelenen anahtarları,
eksik istasyonları ve tam saat olmayan/saat dilimli tarihleri reddeder.
Eksik satırlar sessizce atılmaz. Bu analiz S1/S2 arasındaki kapsamı kontrol
eder; RF/XGBoost dahil tüm modellerin ortak maskesini kurduğu iddia edilmez.

## Sınıf politikası

`air_quality.models.xgboost.evaluation` içindeki mevcut `evaluate_air_quality`
ve `pm25_to_levels` uygulanır; başka modelin eğitimi veya kodu değiştirilmez.
Bu modül NumPy/Pandas/sklearn kullanır; XGBoost estimator yüklemez.

`--class-policy` açıkça verilmek zorundadır. Varsayılan politika yoktur.

- `shared_upper_inclusive`: 9.0, 35.4, 55.4, 125.4, 225.4 üst sınırları
  ilgili alt sınıfa dahildir; değerler bu işlemden önce yuvarlanmaz/kesilmez.
- `truncate_to_one_decimal`: mevcut uygulama 9.1, 35.5, 55.5, 125.5, 225.5
  alt sınırlarıyla karşılaştırır; örneğin 9.05 ilk sınıfta kalır.

Örneğin 9.05, shared_upper_inclusive ile seviye 1, diğer politikayla seviye
0 olur. Bu politikalar aynı değildir. Rapor üretimi ekip onayı verilmiş
olduğu anlamına gelmez. Alternatif politika seçilirse ayrı çıktı dizini
oluşturulur. Seviye dönüşümü gerçek ve tahmin değerlerine aynı uygulanır.
Saatlik konsantrasyon seviyeleri resmi günlük AQI olarak sunulmaz.

## Çalıştırma

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -p "test_gradient_boosting*.py" -v
python -m air_quality.models.gradient_boosting.classification_report --class-policy shared_upper_inclusive
```

Beklenen çıktı dizini:
`results/figures/gradient_boosting_hourly_levels_shared_upper_inclusive_v1/`

Dört dosya:

- `01_hourly_confusion_matrices.png`: satırlar gerçek, sütunlar tahmin edilen
  0-5 seviyeleri; her hücre gözlem sayısıdır.
- `hourly_comparison.csv`: accuracy, macro precision/recall/F1, weighted F1,
  bir seviye içinde doğruluk ve örnek sayısı.
- `hourly_per_class.csv`: her senaryonun altı sınıfı için precision/recall/F1
  ve support.
- `hourly_metrics.json`: tüm matrisler/metrikler, sınıf politikası, kullanılan
  değerlendirme kodunun hash'i, kaynak dosya hash'leri ve deney sürümleri.

Accuracy ve diğer oranlar 0-1 aralığında kaydedilir. Yüzde gösterimi yalnızca
sunumda yapılır. Macro metrikler altı sınıfın tamamını kapsar; tanımsız
precision/recall/F1 sıfır alınır. Hesaplama sırasında yuvarlama yapılmaz.
%80 hedefinin validation'da sağlanması nihai test başarısını kanıtlamaz.

Mevcut çıktı dizini üzerine yazılmaz; gerekirse `--output-dir` ile yeni bir
isim kullanılır. Kaynak metrikler ve tahmin CSV'leri değiştirilmez.

Bu ekin beş testi: sınırların bir altı/tam sınır/bir üstü, iki politika
farkı, altı sınıf ve eksik sınıf macro metrikleri, matris yönü ve girdi
korunması, bozuk anahtar/değer reddi, dört çıktı ve üzerine yazmama.
Gerçek validation sonucu kullanıcının yerel CSV'leriyle üretilecektir.

## Gerçek validation bulguları

Politika: shared_upper_inclusive. Her senaryoda aynı 61823 istasyon-saat
analiz edilmiştir. Test verileri kullanılmamıştır.

| Metrik | S1 tuned | S2 tuned |
|---|---:|---:|
| Accuracy | 0.697815 | 0.814907 |
| Macro precision | 0.714612 | 0.826679 |
| Macro recall | 0.660464 | 0.802256 |
| Macro F1 | 0.679797 | 0.811226 |
| Weighted F1 | 0.692097 | 0.812188 |
| En fazla bir seviye sapma oranı | 0.988386 | 0.996943 |

Değerler sunum için yuvarlanmıştır; kaynak JSON/CSV tam hassasiyetini korur.
S2 accuracy, S1'e göre yaklaşık 11.71 yüzde puan yüksektir.
S1'de 43141, S2'de 50380 gözlem doğru seviyeye atanmıştır.
S2 bu politika altında saatlik validation'da %80'i geçmiştir; bu sonuç nihai
test başarısı veya ekip politikasının kesinleştiği anlamına gelmez.

En sık tek yönlü karışıklık gerçek seviye 0'ın seviye 1 tahmin edilmesidir:
S1'de 4529, S2'de 3378 gözlem. Seviye 0 recall S1'de %37.29, S2'de %53.49
olduğundan düşük konsantrasyon bölgesindeki ayrım geliştirmeye açıktır.
S2 seviye 5 recall %92.72, precision %95.81'dir. S2 sınıf bazlı F1 değerleri
altı seviyenin tamamında S1'den yüksektir.
Bir seviye içinde doğruluk, tam sınıf doğruluğundan ayrıdır; %80 hedefi yerine
bu daha yüksek oran kullanılmamalıdır.

S2 geçmiş gerçek ölçümlerin tahmin anında erişilebilir olduğu kullanım koşulu
altında yorumlanmalıdır. Ortak test ve 24 saatlik değerlendirme ayrı işlerdir.
