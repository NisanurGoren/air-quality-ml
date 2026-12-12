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
