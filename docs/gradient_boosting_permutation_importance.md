# Gradient Boosting gruplu permütasyon önemi

Yalnızca kayıtlı S1/S2 common_tuned_v1 modellerini ve v5 validation
girdilerini kullanır. Model veya ön işlemeye fit uygulanmaz. Test verisi
açılmaz. Ortak protokol kararlarını beklemeden mevcut deneyleri analiz eder.

## PowerShell

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -p "test_gradient_boosting*.py" -v
python -m air_quality.models.gradient_boosting.permutation_importance
```

Varsayılan: aynı 2000 validation satırı, 5 tekrar, random_state=42.
Satır örneklemi S1/S2 için aynıdır ve anahtarları çıktıya kaydedilir.
Girdi hashleri kayıtlı deney metadata'sıyla karşılaştırılır. Senaryoların
veri/ön işleme sürümleri ve validation satırları eşleşmelidir.

Ön işleme yalnızca transform ile bir kez uygulanır. Sonra dönüştürülmüş
uzayda her sayısal sütun ayrı bir gruptur; station ve wd one-hot sütunları
kendi gruplarında birlikte karıştırılır. Her grubun tüm sütunları aynı
satır permütasyonunu alır. Bu, bir istasyonun birden fazla kategorisinin
aynı anda etkin olmasını önler. wd_missing ayrı bir değişken olarak kalır.

Önem = karıştırma sonrası kırpılmış RMSE - örneklemin başlangıç RMSE'si.
Pozitif değer, o grup karıştırıldığında modelin hatasının arttığını gösterir.
Negatif değerler gizlenmez. Standart sapma tekrarlar arasındaki değişkenliktir;
güven aralığı değildir. Örneklem RMSE'si tam validation RMSE'siyle aynı
değildir. Metrikler hesaplanırken yuvarlanmaz.

## Sınırlar

Bu analiz nedensel etki ölçümü değildir. Korelasyonlu özellikler önemi
paylaşabilir; marjinal karıştırma zaman ve fiziksel ilişkileri bozabilir.
Lag'ler, türetilmiş özellikler ve eksiklik bayrakları birbirinden bağımsız
gruplardır. TEMP karıştırıldığında RH yeniden hesaplanmaz. Dolayısıyla bu,
ham ölçüme müdahale simülasyonu veya zaman bloklu permütasyon değildir;
dönüştürülmüş model girdisindeki marjinal katkıyı inceler. Sonuçlar mevcut
kayıtlı ön işleme sürümünü açıklar, yeni ortak protokole uyum iddia etmez.

Hesaplama 35/73 grup x 5 tekrar için çok sayıda tahmin çağrısı yapar; yeniden
eğitim yapılmasa da bilgisayara göre birkaç dakika sürebilir. İlerleme her
senaryonun başlangıcında yazdırılır. `--sample-size` ve `--n-repeats` ile
örneklem büyüklüğü ve tekrar sayısı değiştirilebilir; farklı deneylerde
yeni `--output-dir` kullanın. Mevcut çıktılara yazılmaz.

## Çıktılar

`results/figures/gradient_boosting_common_permutation_v1/` altında:

- S1_grouped_permutation.csv, S2_grouped_permutation.csv
- 01_grouped_permutation_importance.png (300 DPI)
- sample_keys.csv
- permutation_sources.json (model/metadata/veri hashleri ve ayarlar)

Model dosyaları, kaynak Parquet'ler ve önceki sonuçlar değiştirilmez.
