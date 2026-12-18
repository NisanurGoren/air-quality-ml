# Gradient Boosting teslim rehberi

Bu son ek, yeni model eğitimi yapmadan bağımsız analizleri tek çalıştırmada
üretir. Aynı çalışma branch'inde birleştirilir; her rapor için yeni branch
açılması gerekmez. Ortak ön işleme modülleri veya diğer modeller değiştirilmez.

## Hazır teslimler

- S1/S2 baseline ve 12 aday x 3 kat tuning; ayrı validation regresyon sonuçları.
- Validation karşılaştırma, saçılım, hata dağılımı ve zaman serisi grafikleri.
- Ağaç önemleri ve 2000 satır/5 tekrarlı permutation importance.
- shared_upper_inclusive ile saatlik sınıf raporu; S1 accuracy %69.78,
  S2 %81.49. Bunlar validation sonuçlarıdır.
- Inference kodu ve her senaryonun 61823 tahmininde gerçek eşleşme kontrolü.
- Ayrı GB_Streamlit_Models_v1.zip: dört model/metaveri ve SHA-256 manifestosu.

## Son bağımsız analizler

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -p "test_gradient_boosting*.py" -v
python -m air_quality.models.gradient_boosting.delivery_analysis
```

SHAP için isteğe bağlı requirements dosyası vardır. Eğitilmiş modellerin
Python/numpy/pandas/sklearn/joblib sürümlerini değiştirmeyin. Güvenli kurulumda
mevcut sürümler constraints dosyasında sabitlenerek pip kullanılır. SHAP import
hatası veya çözülmeyen bağımlılık durumunda eğitim ortamını güncelleyerek
zorlamayın; hatayı inceleyin. Testler gerçek modelleri yeniden eğitmez;
küçük sentetik modellerle doğrulanır. İnference gerçek kayıtları yalnızca
aynı Python major/minor ve kaydedilmiş kütüphane sürümleriyle açar.

Varsayılan çıktı:
`results/figures/gradient_boosting_delivery_validation_v1/`

Tam mod (`all`) toplam 18 dosya üretir:
- Altı CSV: S1/S2 için station, hour-of-day ve calendar year-month hata
  tabloları (RMSE, MAE, MSE, R2, signed mean error, n).
- `01_station_month_errors.png`.
- Dört CSV: senaryo başına dönüştürülmüş ve ham özelliğe gruplandırılmış SHAP.
- İki SHAP beeswarm PNG.
- `shap_sample_keys.csv` (iki senaryoda aynı 300 validation satırı, seed=42).
- `preprocessor_comparison.json` (iki senaryo x üç kat x train/validation).
- `cv_boundary_comparison.csv` (eski gözlenen-saat ve tam-manifesto katları).
- `delivery_sources.json` (hash'ler, sürümler, SHAP doğrulaması ve sınırlamalar).
- `delivery_summary.md` (gerçek sonuçlardan otomatik üretilen teslim özeti).

`--mode errors`, `--mode shap`, `--mode audit` ayrı çalıştırılabilir.
Var olan çıktı klasörüne yazılmaz; yeniden çalıştırmak gerekirse benzersiz
`--output-dir` verilir. Varsayılan 300 örnek `--sample-size` ile değişebilir;
tüm validation tablosu segment hata metriklerinde kullanılır.

## Denetim ve yorum sınırları

Ön işleme denetimi ham v5 train'i model metaverisindeki hash'lerle kontrol
eder. İki farklı sınıf aynı tam-manifesto TimeSeriesSplit(3), gap=0 katlarında
ayrı ayrı fit edilir; önceden StationMedianImputer uygulanmaz. Regresyon
modeli veya parametre araması fit edilmez. Bu işlem, verisi farklı bir
notebook'un aynı sınıfını iki farklı sırayla denemekten farklıdır.
Sıfır fark varsa sadece denetlenen veride/katlarda eşitlik gösterir;
fark bulunması önceki deneylerin otomatik olarak geçersizliği değildir.
CV farkları arşiv deneylerin geçmişini değiştirmez.

SHAP mevcut joblib'i açar; yalnızca güvenilir, kendi ürettiğimiz dosyalar
kullanılmalıdır. Gerçek validation girdilerinin hash'leri ve tüm tahminleri
arşivle kontrol edildikten sonra örnek seçilir. TreeExplainer ham GBR çıktısını
sıfıra kırpmadan önce açıklar; Tree-path-dependent yöntem kayıtlı ağaç eğitim
yolu sayılarını kullanır, yeni arka plan verisiyle fit yapılmaz. expected value
ile SHAP toplamının ham tahmini yeniden oluşturduğu kontrol edilir.

Dönüştürülmüş uzayda SHAP, ham girdide fiziksel müdahale veya nedensellik
iddiası değildir. One-hot katkılar önce satır içinde işaretli toplanır, sonra
mutlak değer ortalaması alınır; bu nedenle gruplanmış önem, sütun önemlerinin
basit toplamından farklı olabilir. Beeswarm ilk 20 dönüştürülmüş özelliği
gösterir. Özellik isimleri ve sıraları kayıtlı modelden alınır.

Tek satırlı hata grubunda R2 tanımsız bırakılır. Gözlem sayıları dönemler ve
istasyonlar arasında farklı olabilir; en kötü grubun RMSE'si tek başına
nedensel açıklama veya tüm veri için başarısızlık değildir.

## Kalan ortak kararlar ve nihai teslim

- Yeni eğitim başlatmadan önce train / train+validation refit tercihi.
- Arşiv GB ön işleme ve CV farklarının nasıl raporlanacağı.
- Kesin sınıf politikası ve tüm modellerin ortak 24 saatlik kapsam maskesi.
- Sonrasında GB nihai test regresyon/seviye metrikleri ve satır bazlı CSV.
- Bilal'in LR çıktılarıyla aynı test anahtarlarında karşılaştırma.
- Berke'nin model paketini Streamlit ekranından çalıştırması.
- Nihai test sonuçlarının final raporu ve sunuma eklenmesi.

Bu bağımsız teslim paketi, ekip kararlarını verilmiş gibi göstermez; model
veya test metriklerini değiştirmez. Ekran entegrasyonu Berke'nin kapsamındadır.



## 24 saatlik validation raporu

Kayıtlı tahminlerden 24 saatlik validation değerlendirmesi için
[rolling validation rehberini](gradient_boosting_rolling_validation.md) kullanın.
Minimum 18 saat, seçilmiş sınıf kuralı ve dahil edilen modellerin ortak saat
maskesi açıkça kaydedilir. Varsayılan kapsam sadece GB S1/S2'dir; tüm ekip
kapsamı veya nihai test onayı iddia edilmez. Diğer modellerin aynı anahtarlı
validation CSV'leri opsiyonel kapsam girdisi olarak verilebilir.

Bu araç nihai test veya train+validation refit yapmaz. Yerel validation
sonuçlarının üretilmesi, ortak test protokolünün kesinleşmesini beklemez.


### Gerçek 24 saatlik validation teslimi tamamlandı

GB S1/S2 için aynı 61241 geçerli pencere değerlendirildi
(`shared_upper_inclusive`, minimum 18 ortak saat, kapsam yalnız GB).
S1 RMSE=14.931505 ve accuracy=%80.17; S2 RMSE=4.701806 ve accuracy=%93.08.
Dört sonuç dosyası ve ayrıntılı yorum
[24 saatlik validation rehberinde](gradient_boosting_rolling_validation.md#dogrulanmis-gercek-validation-sonuclari)
yer alır. Saatlik ve 24 saatlik sonuçlar ayrı tutulur.
Bütün modellerin ortak kapsamı, nihai test ve ekip protokol onayı bu
teslimle tamamlanmış sayılmaz.


## Onaylanan protokolle nihai GB değerlendirmesi

Ortak `keep_outer_train` kararı artık kaydedilmiştir; GB'nin mevcut modelleri
korunarak [nihai test rehberi](gradient_boosting_final_evaluation.md) izlenir.
`final_evaluation --mode evaluate` iki senaryonun test tahminlerini, saatlik ve
24 saatlik metriklerini, hata tablolarını, grafiğini ve final raporunu üretir.
Yeniden eğitim yapılmaz; diğer model ve arayüz kodları değiştirilmez.
Gerçek çalıştırma yerel model/veri paketlerini gerektirir. Diğer üç ailenin
S1/S2 test CSV'leri geldiğinde aynı GB aracındaki `--mode compare` ortak maske,
LR karşılaştırması ve hedeflerin ölçümünü tamamlar. Eski bekleyen train/refit
maddesi onaylanan protokol için çözülmüştür; gerçek test sonucu bu belge
editiyle üretilmiş sayılmaz.


### GB gerçek nihai test teslimi

[Final sonuç raporu](gradient_boosting_final_results.md) tamamlandı:
61837 test satırında S1 saatlik RMSE=22.065882, accuracy=%72.55;
S2 RMSE=12.311413, accuracy=%84.45. 60871 geçerli 24 saatlik pencerede
accuracy S1=%81.81, S2=%95.02. Yeniden eğitim/refit yapılmadı.
Grafik, metrikler, grup hataları ve yorumlar teslim edildi; büyük tahmin
CSV'leri ayrı `GB_Final_Test_Results.zip` paketinde korunur.
GB modeline ait nihai ölçüm tamamlanmıştır. Ortak LR/RF/XGBoost maskesi,
LR referansına göre hedef hesabı ve Berke'nin ekran bağlantısı doğrulaması
kalan ekip işleridir.
