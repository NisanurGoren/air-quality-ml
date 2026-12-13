# XGBoost Tree SHAP açıklamaları

Bu analiz, daha önce seçilen `xgboost_S1_common_tuned_v1` ve `xgboost_S2_common_tuned_v1` Pipeline'larının **validation** tahminlerini açıklar. S1 aynı saatteki girdileri, S2 bunlara ek olarak geçmiş saatlerin ölçümlerini ve bu ölçümlerden türetilen özellikleri kullanır.

## Veri ve yöntem

- Her iki modelin validation bölümü aynı sırada 61.823 istasyon–saat anahtarı ve aynı PM2.5 hedeflerini içeriyor. Validation kaynaklarının SHA256 değerleri eğitim metadata'sıyla karşılaştırıldı. Model, metadata, validation metrikleri, CV sonuçları ve ortak `FoldPreprocessor` da model seçim kaydına göre doğrulandı.
- [Permütasyon analizinin 2.000 anahtarı](../results/figures/xgboost_permutation_importance_v1/sample_keys.csv) kaynak manifestosundaki SHA256 ve özgün validation konumlarıyla eşleştirildi. Bu 2.000 satır içinden `np.random.default_rng(42).choice(2000, 500, replace=False)` ile seçilen konumlar sıralandı. İki model aynı 500 satırı kullandı. Hedef ve performans seçime katılmadı. SHAP işlevi verilen 500 satırın tamamını açıkladı.
- SHAP 0.54.1 ile `TreeExplainer`, `tree_path_dependent` ve `model_output="raw"` kullanıldı. Harici arka plan örneklemi verilmedi. Referans değer, modelin eğitimi sırasında ağaç yollarında biriken gözlem ağırlıklarına dayanır. Kayıtlı ön işlemcinin `transform` işlemi 62 S1 ve 100 S2 özelliği üretti. Bu sütunların sırası ön işlemci, Booster ve metadata arasında aynıydı.
- Bir gözlemde pozitif katkı, tahmini baz değere göre artırır. Negatif katkı azaltır. **Ortalama mutlak SHAP** katkının tipik büyüklüğünü ölçer ve sıralamayı belirler. Ortalama işaretli SHAP katkının net yönünü özetler ve zıt yönlü katkılar ortalamada birbirini dengeleyebilir.

## Global sonuçlar

Değerler µg/m³ cinsinden ortalama mutlak SHAP katkılarıdır. Kullanılmayan 8 S1 ve 26 S2 özelliği tabloda sıfır katkıyla korundu.

| Sıra | S1 Tuned | Değer | S2 Tuned | Değer |
|---:|---|---:|---|---:|
| 1 | `PM10` | 37,778 | `PM2.5_lag_1` | 33,376 |
| 2 | `CO` | 14,610 | `PM10` | 15,892 |
| 3 | `TEMP_DEWP_DIFF` | 6,844 | `PM2.5_roll_mean_3` | 9,213 |
| 4 | `DEWP` | 4,119 | `CO` | 5,830 |
| 5 | `RH` | 3,205 | `PM10_lag_1` | 3,211 |
| 6 | `O3` | 2,405 | `CO_lag_1` | 1,991 |
| 7 | `SO2` | 2,167 | `PM10_lag_3` | 1,801 |
| 8 | `month_sin` | 2,159 | `PM2.5_diff_1_2` | 0,982 |
| 9 | `month_cos` | 1,938 | `NO2` | 0,973 |
| 10 | `PRES` | 1,520 | `CO_lag_3` | 0,850 |

S1'de PM10 ve CO üç yöntemde de ilk iki sırada. Beeswarm grafiğinde PM10'un yüksek değerlerinde pozitif katkılar daha geniş bir aralığa yayılıyor. SO₂ ve O₃ de ilk yedi SHAP özelliği arasında. `TEMP_DEWP_DIFF` hem SHAP hem Gain sıralamasında üçüncü. Ham sütunu karıştırmak ise RMSE'yi değiştirmemişti çünkü kayıtlı Transformer bu sütunu dönüştürme sırasında TEMP ve DEWP'den yeniden hesaplıyor. Aynı durum `RH` için de geçerli.

S2'de bir saat gecikmeli PM2.5 üç yöntemde de ilk sırada. SHAP ve Permutation sıralamasında PM10 ikinci ve üç saatlik geçmiş PM2.5 ortalaması üçüncü. Gain bu ikisini ters sıraya koyuyor. Model, kısa vadeli geçmiş PM2.5 bilgisiyle birlikte aynı saatteki PM10 ve CO'yu da kullanıyor. PM10'un ortalama mutlak SHAP değeri bu ortak örneklemde S1'de 37,778, S2'de 15,892 µg/m³. Bu iki değer ayrı modellerin baz değerlerine ve özellik uzaylarına göre hesaplandı.

[Gain](xgboost_gain_importance.md) eğitilmiş ağaçların dönüştürülmüş özelliklerle yaptığı bölünmelerdeki ortalama kayıp azalmasına dayanır. [Permutation Importance](xgboost_permutation_importance.md) tekil **ham** girdileri karıştırarak 2.000 satırdaki `clip_zero` RMSE değişimini ölçer. Tree SHAP, 500 satırdaki **dönüştürülmüş** özelliklerin ham tahmine katkılarını paylaştırır. Ortak isimler üzerinden sıra karşılaştırması yapılabilir. Her yöntemin sayısal değerleri kendi ölçeğinde yorumlanmalıdır.

## Tek gözlemin açıklaması

Örneklemin en erken saati seçildi. Aynı saatte birden fazla gözlem olursa küçük özgün validation konumu kullanılır. Seçilen gözlem **Wanshouxigong, 19 Aralık 2015 14.00**, sıfır tabanlı validation konumu **272**. Ölçülen PM2.5 her iki model için **160,000 µg/m³**.

| Model | Baz (µg/m³) | Ham tahmin | `clip_zero` tahmini | Baz + katkılar | Lokal mutlak fark (µg/m³) |
|---|---:|---:|---:|---:|---:|
| S1 Tuned | 80,397049 | 146,861145 | 146,861145 | 146,861159 | 1,41 × 10⁻⁵ |
| S2 Tuned | 80,382736 | 160,042007 | 160,042007 | 160,041977 | 3,03 × 10⁻⁵ |

S1 tahminindeki en büyük artışlar PM10 (+38,046) ve CO (+17,380) katkılarından geldi. S2'de `PM2.5_lag_1` (+44,141) ve `PM2.5_roll_mean_3` (+12,812) en büyük iki katkıyı verdi. `CO_lag_1` katkısı S2 tahminini 5,166 µg/m³ azalttı. Waterfall grafiği her modelde mutlak değerce ilk 10 katkıyı ayrı gösterir. Kalan 52 S1 özelliğinin net katkısı +0,219, kalan 90 S2 özelliğininki −0,126 µg/m³.

## Sayısal doğrulama

Tüm satırlarda baz değer ve işaretli katkılar toplamı, `atol=0.001` µg/m³ ve `rtol=1e-5` toleranslarında ham tahminle eşleşti. İki modelin seçilen 500'er ham tahmini, `float_precision="round_trip"` ile okunan ve SHA256 değerleri doğrulanan arşiv CSV'lerindeki tahminlere birebir eşitti.

| Model | Matris | En büyük mutlak additivity hatası (µg/m³) | Ortalama mutlak hata (µg/m³) | En küçük ham tahmin (µg/m³) |
|---|---:|---:|---:|---:|
| S1 Tuned | 500 × 62 | 5,4010 × 10⁻⁴ | 3,9006 × 10⁻⁵ | 4,316448 |
| S2 Tuned | 500 × 100 | 1,3699 × 10⁻⁴ | 2,2817 × 10⁻⁵ | 4,546367 |

Örneklemde negatif ham tahmin sayısı her iki model için sıfırdı. Bu nedenle ham tahmin ve `clip_zero` değerleri eşit. Açıklanan büyüklük, kırpma öncesindeki PM2.5 tahminidir.

## Grafikler ve tablolar

| Grafik | S1 Tuned | S2 Tuned | Okuma |
|---|---|---|---|
| SHAP bar | [PNG](../results/figures/xgboost_shap_v1/s1_tuned_shap_bar.png) | [PNG](../results/figures/xgboost_shap_v1/s2_tuned_shap_bar.png) | İlk 15 özelliğin örneklemdeki ortalama mutlak katkısı. |
| SHAP beeswarm | [PNG](../results/figures/xgboost_shap_v1/s1_tuned_shap_summary.png) | [PNG](../results/figures/xgboost_shap_v1/s2_tuned_shap_summary.png) | Noktanın yatay konumu işaretli katkıyı, rengi o satırdaki dönüştürülmüş özellik değerinin düşük veya yüksek düzeyini gösterir. |
| SHAP waterfall | [PNG](../results/figures/xgboost_shap_v1/s1_tuned_shap_waterfall.png) | [PNG](../results/figures/xgboost_shap_v1/s2_tuned_shap_waterfall.png) | Ortak gözlemin model baz değerinden ham tahmine geçişi. |

| Veri | Bağlantılar |
|---|---|
| Tüm özelliklerin SHAP özetleri | [S1 CSV](../results/figures/xgboost_shap_v1/s1_tuned_shap_importance.csv) · [S2 CSV](../results/figures/xgboost_shap_v1/s2_tuned_shap_importance.csv) |
| Satır bazında işaretli katkılar, baz değer ve tahminler | [S1 CSV](../results/figures/xgboost_shap_v1/s1_tuned_shap_values.csv) · [S2 CSV](../results/figures/xgboost_shap_v1/s2_tuned_shap_values.csv) |
| Anahtarlar ve lokal katkılar | [Örneklem CSV](../results/figures/xgboost_shap_v1/sample_keys.csv) · [Lokal CSV](../results/figures/xgboost_shap_v1/local_explanations.csv) |
| Kaynak ve çıktı kimlikleri, sürümler, ayarlar ve süreler | [Manifesto](../results/figures/xgboost_shap_v1/shap_sources.json) |

## Sınırlamalar ve yeniden üretim

Korelasyonlu kirleticiler ile aynı PM2.5 geçmişinden türetilen lag, fark ve hareketli ortalama sütunları ortak bilgi taşır. Ağaç yapısı ve referans dağılımı bu bilgiden hangi özelliğe ne kadar katkı yazılacağını etkileyebilir. S2'de geçmiş ölçümlerin kullanımı, uygulama sırasında bu ölçümlerin zamanında erişilebilir olmasına bağlıdır. Bu özetler validation'dan seçilmiş 500 gözleme özgüdür. Tek bir istasyon–saat açıklaması modelin genel hata örüntüsünü temsil etmez. SHAP katkıları model çıktısının paylaştırılmasıdır. Fiziksel etki, nedensellik veya ölçüm hatası için ayrı kanıt gerekir.

Depo kökünden, manifestoda kayıtlı sürümler, kaynak dosyalar ve yerel validation paketiyle çalıştırılır. Çıktı dizini yeni bir yol olmalıdır. `analysis_seconds` yalnız `compute_shap_analysis` çağrısını ölçer.

```powershell
$env:PYTHONPATH = "src"
$env:MPLBACKEND = "Agg"
.\.venv\Scripts\python.exe -B -m air_quality.models.xgboost.shap_figures --output-dir results/figures/xgboost_shap_reproduction
```
