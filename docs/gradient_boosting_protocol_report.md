# Gradient Boosting deney protokol?

## Tamamlanan deneyler

| Senaryo | Run ID | CV RMSE | Validation RMSE |
|---|---|---:|---:|
| S1 | gradient_boosting_S1_common_tuned_v1 | 24.767586972160974 | 23.56862279125918 |
| S2 | gradient_boosting_S2_common_tuned_v1 | 13.432811394176168 | 14.137033121706104 |

Veri s?r?m?: air_quality_s1_s2_v5_unimputed_pretransform_contract.
?n i?leme s?r?m?: shared_pr11_3a1fac5_gb_v1.
?n i?leme kaynak commit: 3a1fac5ca5b65a0780bf934e8da36b54c019d754.

## E?itim ve se?im

RandomizedSearchCV ile 12 aday ve 3 kronolojik CV kat? kullan?lm??t?r.
Ayn? saate ait istasyonlar ayn? katta tutulmu?tur.
Katlar e?itim verisinde bulunan benzersiz saatler ?zerinden olu?turulmu?tur.
Gap 0, model ve arama random_state de?eri 42'dir.
?n i?leme her kat?n e?itim b?l?m?nde fit edilmi?tir.
CV puanlamas?nda ve validation tahminlerinde negatifler s?f?ra k?rp?lm??t?r.
Metrikler hesaplama s?ras?nda yuvarlanmam??t?r.
En iyi parametreler CV RMSE ile se?ilmi?tir.
Se?ilen pipeline t?m d?? e?itim k?mesine yeniden fit edilip ayr? validation
k?mesinde de?erlendirilmi?tir. Test verileri kullan?lmam??t?r.

S1 se?ilen parametreler: n_estimators=300, learning_rate=0.05,
max_depth=4, min_samples_leaf=10, subsample=0.8.

S2 se?ilen parametreler: n_estimators=200, learning_rate=0.1,
max_depth=4, min_samples_leaf=20, subsample=0.8.

Her iki senaryoda tuned modelin validation RMSE de?eri, ayn? ?n i?leme
s?r?m?yle ?retilen baseline sonucundan d???kt?r. Bu nedenle senaryo ba??na
test de?erlendirmesi i?in aday, ilgili common_tuned_v1 pipeline'?d?r.
Bu se?im mevcut deney protokol? i?indir; ortak protokol uyumu hen?z
kesinle?mi? de?ildir.

## Ortak protokolle kar??la?t?rma

Mevcut deneyler PR #11 kaynakl? CommonFoldPreprocessor kullan?r.
PR #13 ortak FoldPreprocessor ile birebir e?itlik varsay?lmamaktad?r.
?ki s?n?f?n ayn? ham veriler ve ayn? kronolojik katlarda do?rudan
kar??la?t?r?lmas? gereklidir.

Mevcut CV g?zlenen saatleri kullan?r. Tam e?itim saat manifestosu ?zerinden
?retilen CV ile s?n?rlar farkl?la?abilir. ?kisinde de ?? kat ve gap=0
olmas?, katlar?n ayn? oldu?unu g?stermez.

Bu deneyler kendi kay?tl? protokolleri alt?nda korunur. Yeni ortak protokol
alt?nda ?retilmi? sonu?lar olarak sunulmaz. Yeniden e?itim gereksinimi,
?n i?leme ve CV uyum denetimi sonucunda kararla?t?r?lmal?d?r.

## De?erlendirme kapsam?

Validation grafikleri, a?a? ?zellik ?nemleri ve permutation importance
analizi tamamlanm??t?r. Permutation importance 2000 validation sat?r?nda
5 tekrarla hesaplanm??t?r; ?rneklem RMSE'si tam validation RMSE'sinin
yerine kullan?lmaz.

Nihai test, 24 saatlik ortak kapsama maskesiyle de?erlendirme ve PM2.5
s?n?f metrikleri hen?z tamamlanmam??t?r. Bunlar?n sonu?lar? mevcut
saatlik validation metriklerinden ayr? raporlanacakt?r.

## Validation sonu?lar?n?n kar??la?t?r?lmas?

A?a??daki deneyler ayn? v5 veri s?zle?mesi ve PR #11 kaynakl?
CommonFoldPreprocessor s?r?m?yle ger?ekle?tirilmi?tir.
De?erler yaln?zca bu tabloda sunum amac?yla yuvarlanm??t?r.

| Senaryo | Deney | RMSE | MAE | R2 |
|---|---|---:|---:|---:|
| S1 | Baseline | 24.2438 | 14.2308 | 0.9122 |
| S1 | Tuned | 23.5686 | 13.3276 | 0.9170 |
| S2 | Baseline | 15.5279 | 7.6831 | 0.9640 |
| S2 | Tuned | 14.1370 | 6.5882 | 0.9701 |

Parametre aramas? sonras?nda validation RMSE, S1'de yakla??k %2.78,
S2'de yakla??k %8.96 azalm??t?r. Her iki senaryoda MAE de d??m??t?r.
R2, do?ruluk y?zdesi olarak yorumlanmamal?d?r.

S2, mevcut validation d?neminde S1'den daha d???k hata ?retmi?tir.
S2 ge?mi? ?l??mleri kulland???ndan bu sonu?, tahmin an?nda ilgili ge?mi?
?l??mlerin eri?ilebilir oldu?u kullan?m ko?ulu alt?nda yorumlanmal?d?r.
Bu sonu?lar nihai test performans? de?ildir.

## ?zellik ?nemlerinin yorumu

A?a?lar?n e?itim s?ras?nda hesaplad??? ?nemlerde S1 i?in PM10,
S2 i?in PM2.5_lag_1 ?ne ??km??t?r.

Kay?tl? tuned modeller ?zerinde, ayn? 2000 validation sat?r?nda yap?lan
5 tekrarl? grupland?r?lm?? permutation analizi de bu s?ralamay?
desteklemektedir:

| Senaryo | ?zellik | Ortalama RMSE art??? |
|---|---|---:|
| S1 | PM10 | 49.7625 |
| S1 | CO | 15.7709 |
| S1 | TEMP_DEWP_DIFF | 6.6908 |
| S2 | PM2.5_lag_1 | 58.2559 |
| S2 | PM10 | 37.8936 |
| S2 | PM10_lag_1 | 6.1005 |

RMSE art???, ilgili ?zellik grubu kar??t?r?ld???nda ?rneklem ?zerindeki
hatan?n ne kadar de?i?ti?ini g?sterir. Y?zde veya nedensel etki de?ildir.
?nem de?erleri toplanarak toplam hata a??klamas? yap?lmaz.

Analiz fit edilmi? ?n i?lemenin ??kt?s? ?zerinde yap?lm??t?r.
One-hot s?tunlar? ayn? kaynak kategori i?in birlikte kar??t?r?lm??t?r.
T?retilmi? ?zellikler, gecikmeler ve eksiklik g?stergeleri ayr? gruplard?r.
Ba??ml? ?zelliklerin kar??t?r?lmas? ger?ek d??? birle?imler ?retebilir;
bulgular bu s?n?rlamayla yorumlanmal?d?r.
Grafikteki standart sapma, tekrarlar aras?ndaki de?i?kenliktir;
g?ven aral??? de?ildir.

?rneklemde kar??t?rma ?ncesi RMSE S1 i?in 28.7783, S2 i?in 16.7060'd?r.
Bunlar tam validation RMSE de?erlerinin yerine kullan?lmaz.
?rneklem anahtarlar? ve kaynak dosya hash'leri analiz ??kt?lar?nda saklan?r.

## ??kt? dizini

- Deney metrikleri: results/metrics/gradient_boosting_*_common_*_v1_validation.json
- Validation grafikleri: results/figures/gradient_boosting_common_validation_v1/
- A?a? ?zellik ?nemleri: results/figures/gradient_boosting_common_importance_v1/
- Permutation analizi: results/figures/gradient_boosting_common_permutation_v1/
- Yerel tuned modeller: artifacts/gradient_boosting_S1_common_tuned_v1/
  ve artifacts/gradient_boosting_S2_common_tuned_v1/

Model dosyalar? ve sat?r bazl? tahmin CSV'leri bu belge PR'?na eklenmez.
Dosyalar?n repoda veya yerelde bulunmas?, nihai testin tamamland???
anlam?na gelmez.

## Nihai de?erlendirme ?ncesi kontrol listesi

Tamamlananlar:
- S1/S2 baseline e?itimi ve parametre aramas?.
- Ayr? validation k?mesinde regresyon metrikleri.
- Validation kar??la?t?rma grafikleri.
- A?a? ?zellik ?nemleri ve permutation analizi.
- Gradient Boosting testlerinde 42 ba?ar?l? kontrol.

A??k i?ler:
- CommonFoldPreprocessor ile ortak FoldPreprocessor'?n ayn? ham veri
  ve ayn? kronolojik katlarda do?rudan kar??la?t?r?lmas?.
- Mevcut g?zlenen-saat CV s?n?rlar? ile ortak tam-manifesto s?n?rlar?n?n
  farklar?n?n kesinle?tirilmesi.
- Kar??la?t?rma sonucunda mevcut deneylerin nas?l raporlanaca??n?n ve
  ortak protokolle yeni e?itim gerekip gerekmedi?inin kararla?t?r?lmas?.
- Test ?ncesinde kullan?lacak pipeline, parametreler ve s?r?m?n sabitlenmesi.
- Nihai test regresyon metriklerinin hesaplanmas?.
- Ortak 24 saatlik de?erlendirme ve PM2.5 s?n?f metriklerinin tamamlanmas?.
- Son de?erlendirme sonu?lar? ve model kullan?m bilgilerinin teslimi.

24 saatlik de?erlendirmede minimum 18 ge?erli saat ve ortak kapsama
maskesi; s?n?f d?n???m?nde bir ondal?k basama?a kesme, ekipte ?nerilen
kurallard?r. Bu belgede bu kurallar?n uygulanm?? oldu?u iddia edilmez.
Nihai de?erlendirmede kullan?lan kesin kurallar ve s?r?mleri ayr?ca
kaydedilmelidir.
