# Random Forest S2 geçmiş özellik denetimi

## 1. Amaç ve kapsam

Bu salt-okunur denetim, S2 train/validation Parquet özelliklerini ham gözlem geçmişinden yeniden hesaplanan 38 lag, rolling ve fark özelliğiyle karşılaştırır. Paket üretimi, model eğitimi, tuning ve tahmin yapılmaz. Test Parquet'leri veya test hedefleri açılmaz.

Ham CSV'nin tarih sütunu, train/validation saatlerini seçmek için ayrı okunur; ölçüm sütunları yalnızca `split_manifest.csv` içindeki train ve validation saatlerine ait satırlardan yüklenir. CSV SHA-256 değeri tüm dosya baytlarını kapsar; bu işlem test hedeflerini çözümlemez veya incelemez.

## 2. Veri paketi ve dosyalar

Paket sürümü: `air_quality_s1_s2_v5_unimputed_pretransform_contract`. Denetim girdileri:

- `data/interim/observations.csv`
- `artifacts/s1_s2_modeling/02_preprocessed_data/tuning_contract_manifest.json`
- `artifacts/s1_s2_modeling/02_preprocessed_data/split_manifest.csv`
- `S2_X_train_raw_pretransform.parquet`, `S2_X_val_raw_pretransform.parquet`
- `keys_train.parquet`, `keys_val.parquet`

Train ve validation gözlem anahtarları sırasıyla 288.369 ve 61.823 satırdır. Ham train/validation aralığında 357.648 istasyon-saat kaydı vardır; PM2.5 hedefi gözlenen 350.192 satır paketteki iki split ile eşleşmiştir. İstasyon-saat anahtarları benzersizdir ve ham her istasyon zaman serisi kesintisiz saatliktir.

Manifestteki S2 özellik sırası ve SHA-256 sözleşmesi doğrulandı. Beklenen 38 geçmiş özelliğin tümü mevcut; denetim dışında bırakılmış ek bir lag/rolling/fark özelliği yoktur.

## 3. Yeniden çalıştırma

Repo kökünde PowerShell:

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -B scripts\audit_random_forest_s2_history.py
```

Varsayılan yollar repo köküne göre çözülür. Kaynaklar `--observations <csv-yolu>` ve `--data-dir <paket-dizini>` ile değiştirilebilir. Script geçersiz girdi için açıklayıcı hata ve exit code 2 üretir; geçersiz gözlem yolu ile bu davranış doğrulandı.

## 4. Yöntem

Ham satırlar önce istasyon ve datetime ile sıralandı; yinelenen anahtarlar, istasyon içi kronoloji ve bir saatlik aralıklar doğrulandı. Gecikmeler, eksik hedef filtresi uygulanmadan önce, yalnızca ham ve doldurulmamış ölçümlerden istasyon grupları içinde üretildi. Gerçek saat ekseni doğrulandığı için satır `shift` işlemleri saat gecikmesine karşılık gelir.

Kirletici/meteorolojik laglar ilgili ham kaynak ölçümünden; `RH` ham TEMP/DEWP, rüzgâr bileşenleri ham wd/WSPM değerlerinden hesaplandı. PM2.5 lag missing göstergeleri ham lag değerinin eksikliğini gösterir. Rolling karşılaştırmaları `shift(1).rolling(window, min_periods=1)` ile yapıldı; std için pandas varsayılan `ddof=1` korundu ve NaN'lar sıfıra çevrilmedi. Fark `lag_1 - lag_2` olarak hesaplandı. Ham geçmiş train/validation sınırında kesilmedi; bu, sözleşmedeki `allow_boundary_history=true` ile uyumludur.

Beklenen ve paket satırları station/datetime anahtarlarıyla birebir hizalandı. Sayısal dönüşümler hata durumunda reddedilir. `>1e-12` ve `>1e-4` eşikleri **mutlak toleranstır**, göreceli tolerans değildir. Tam eşleşme sayısı tolerans dahilindeki eşleşmeden ayrıca tutulur.

## 5. Train/validation özellik karşılaştırması

Her özellikte karşılaştırılan satır sayısı train/validation için **288.369 / 61.823**. Tablodaki eşleşme, fark ve eksiklik çiftlerinde sıralama **train / validation** şeklindedir. `Ham kaynak eksik` doğrudan laglarda ilgili geçmiş kaynak ölçümünün; rolling'de önceki pencere içinde en az bir ham PM2.5 ölçümünün eksik olduğu hedef satır sayısıdır. `Doldurulmuş` sayısı, beklenen değer NaN iken paket değerinin dolu olduğu satır sayısıdır.

| Özellik | Tam eşleşme | `>1e-12` fark | Maks. mutlak fark | Ham kaynak eksik | Doldurulmuş |
|---|---:|---:|---:|---:|---:|
| PM10_lag_1 | 288369/61823 | 0/0 | 0/0 | 1369/466 | 0/0 |
| PM10_lag_3 | 288369/61823 | 0/0 | 0/0 | 1948/624 | 0/0 |
| SO2_lag_1 | 288369/61823 | 0/0 | 0/0 | 3878/639 | 0/0 |
| NO2_lag_1 | 288369/61823 | 0/0 | 0/0 | 6457/894 | 0/0 |
| NO2_lag_3 | 288369/61823 | 0/0 | 0/0 | 6948/978 | 0/0 |
| CO_lag_1 | 288369/61823 | 0/0 | 0/0 | 14761/689 | 0/0 |
| CO_lag_3 | 288369/61823 | 0/0 | 0/0 | 15253/779 | 0/0 |
| O3_lag_1 | 288369/61823 | 0/0 | 0/0 | 7141/1200 | 0/0 |
| TEMP_lag_1 | 288369/61823 | 0/0 | 0/0 | 177/0 | 0/0 |
| PRES_lag_1 | 288369/61823 | 0/0 | 0/0 | 178/0 | 0/0 |
| DEWP_lag_1 | 288369/61823 | 0/0 | 0/0 | 182/0 | 0/0 |
| RAIN_lag_1 | 288369/61823 | 0/0 | 0/0 | 174/0 | 0/0 |
| WSPM_lag_1 | 288369/61823 | 0/0 | 0/0 | 175/0 | 0/0 |
| WSPM_lag_3 | 288369/61823 | 0/0 | 0/0 | 174/0 | 0/0 |
| wind_u_lag_1 | 288369/61823 | 0/0 | 0/0 | 618/125 | 0/0 |
| wind_v_lag_1 | 288369/61823 | 0/0 | 0/0 | 618/125 | 0/0 |
| RH_lag_1 | 288369/61823 | 0/0 | 0/0 | 182/0 | 0/0 |
| PM2.5_lag_1 | 288369/61823 | 0/0 | 0/0 | 1799/564 | 0/0 |
| PM2.5_lag_1_missing | 288369/61823 | 0/0 | 0/0 | 1799/564 | 0/0 |
| PM2.5_lag_2 | 288369/61823 | 0/0 | 0/0 | 2481/736 | 0/0 |
| PM2.5_lag_2_missing | 288369/61823 | 0/0 | 0/0 | 2481/736 | 0/0 |
| PM2.5_lag_3 | 288369/61823 | 0/0 | 0/0 | 2692/802 | 0/0 |
| PM2.5_lag_3_missing | 288369/61823 | 0/0 | 0/0 | 2692/802 | 0/0 |
| PM2.5_lag_6 | 288369/61823 | 0/0 | 0/0 | 3235/911 | 0/0 |
| PM2.5_lag_6_missing | 288369/61823 | 0/0 | 0/0 | 3235/911 | 0/0 |
| PM2.5_lag_12 | 288369/61823 | 0/0 | 0/0 | 3784/1002 | 0/0 |
| PM2.5_lag_12_missing | 288369/61823 | 0/0 | 0/0 | 3784/1002 | 0/0 |
| PM2.5_lag_24 | 288369/61823 | 0/0 | 0/0 | 4440/1099 | 0/0 |
| PM2.5_lag_24_missing | 288369/61823 | 0/0 | 0/0 | 4440/1099 | 0/0 |
| PM2.5_roll_mean_3 | 288369/61823 | 0/0 | 0/0 | 5030/1616 | 0/0 |
| PM2.5_roll_std_3 | 35196/8175 | 91376/17068 | 1.04966e-05/1.28401e-05 | 5030/1616 | 0/0 |
| PM2.5_roll_mean_6 | 288369/61823 | 0/0 | 0/0 | 9392/3119 | 0/0 |
| PM2.5_roll_std_6 | 169212/42740 | 73227/14791 | 4.94839e-05/6.72380e-06 | 9392/3119 | 0/0 |
| PM2.5_roll_mean_12 | 288369/61823 | 0/0 | 0/0 | 17597/5876 | 0/0 |
| PM2.5_roll_std_12 | 254782/56463 | 20787/5098 | 2.73347e-05/9.54565e-10 | 17597/5876 | 0/0 |
| PM2.5_roll_mean_24 | 288369/61823 | 0/0 | 0/0 | 32558/10664 | 0/0 |
| PM2.5_roll_std_24 | 260636/57856 | 8478/3193 | 3.35744e-05/4.35652e-11 | 32558/10664 | 0/0 |
| PM2.5_diff_1_2 | 288369/61823 | 0/0 | 0/0 | 3496/1098 | 0/0 |

Tüm 38 özellikte NaN uyuşmazlığı **0**, `>1e-4` fark **0** ve ham kaynakta eksik beklenen değerlerin pakette doldurulmuş olduğu durum **0** olarak bulundu. 34 özellik her satırda tam eşleşti; yalnızca dört rolling std sütununda `1e-12` üstü küçük sayısal fark vardı. Bu bulgular, denetlenen train/validation paketinde dış train imputer'ından kaynaklı lag/rolling doldurmasına dair kanıt göstermiyor; üretim kaynak kodu olmadığından tek başına kaynak-kod düzeyinde garanti değildir.

## 6. Veri dosyası SHA-256

| Dosya | SHA-256 |
|---|---|
| `observations.csv` | `fe42713483d4d9743646e47e304180b56e3a25d0385e7aebff589846c1fc0db4` |
| `tuning_contract_manifest.json` | `fe003844cbdbe4c138bc0784e2da8b4ac058c2af3ea3da19b7c28cfc300a17f8` |
| `split_manifest.csv` | `6d60ba57dc1f3731a9d2bf0d72c29c4d01bcb0d634ced9bf7dd26f99d14a6668` |
| `S2_X_train_raw_pretransform.parquet` | `691a7b2916849a52dd4bac6b3452ab3f64d0e6eb145c21f87cf77fadc681dfc8` |
| `S2_X_val_raw_pretransform.parquet` | `8cc12624e4362a925e7194cc963655034ba1f09b1fa1453f757133fc1a8a46c8` |
| `keys_train.parquet` | `21e16871a552f269ac6b39c6d069d869ad6a5e95f015a0b5eec91b1859c7e4af` |
| `keys_val.parquet` | `bbe46a973d1f856d20f92c6f1e9425e044cf381e89686aa01bf27578b2e7fae3` |

Mevcut S2 Gradient Boosting deney metadata'larındaki (`gb_base_s2_02_validation.json`, `gradient_boosting_S2_baseline_v1_validation.json`) altı paket girdisinin hash'i eşleşti. Bu metadata'larda `observations.csv` hash'i kaydedilmediğinden onunla karşılaştırma yapılamadı. Metadata dosyaları değiştirilmedi.

## 7. Ortak CV protokolü

Random Forest CV değişikliği `a5c0fcb` commit'indedir. Tam train saat ekseni `split_manifest.csv` dosyasından alınır: 24.544 saat, `TimeSeriesSplit(n_splits=3, gap=0)`, seed 42. Aynı saate ait istasyonlar aynı katta tutulur; hedefi eksik olduğu için hiç gözlem satırı kalmayan saatler manifesto ekseninde korunur. Her CV katındaki ön işleme yalnızca o katın train bölümüne fit edilir. Ortak dönüştürücü PR #13 `FoldPreprocessor`'dır. Test verisi model seçimine dahil edilmez.

Mevcut runner ile S1 ve S2 tuning dry-run'ları yeniden çalıştırıldı. İki senaryoda da 288.369/61.823 satır, aynı kat sınırları ve **training_started=false** raporlandı. Aşağıda manifest saatleri, gözlenen benzersiz saatlerden ayrı gösterilmiştir:

| Kat | Train saat aralığı | Validation saat aralığı | Manifest saatleri T/V | Gözlenen benzersiz saatler T/V | Gözlem satırları T/V |
|---|---|---|---:|---:|---:|
| 1 | 2013-03-01 00:00 – 2013-11-11 15:00 | 2013-11-11 16:00 – 2014-07-25 07:00 | 6136/6136 | 6136/6117 | 72456/72155 |
| 2 | 2013-03-01 00:00 – 2014-07-25 07:00 | 2014-07-25 08:00 – 2015-04-06 23:00 | 12272/6136 | 12253/6123 | 144611/71871 |
| 3 | 2013-03-01 00:00 – 2015-04-06 23:00 | 2015-04-07 00:00 – 2015-12-18 15:00 | 18408/6136 | 18376/6122 | 216482/71887 |

`preprocessor_behavior_contract.json` dosyasına erişilemedi. Bu nedenle kat sınırları ekip tarafından sağlanan ortak CV beklentileriyle karşılaştırıldı; PR #13 `FoldPreprocessor` ile PR #14 `CommonFoldPreprocessor` eşdeğerliği hakkında sonuç çıkarılmadı.

## 8. Bulgular, sınırlamalar ve sonuç

- Paket manifestindeki `source_notebook` alanı `Beijing_Air_Quality_S1_S2_Analysis_4.ipynb` adını veriyor; bu dosya çalışma ağacında veya erişilebilir Git geçmişinde bulunamadı. Önceki geçici denetim notunda başka bir notebook adı geçtiğinden, üretici notebook kimliği doğrulanmış kabul edilmemelidir.
- Tarihsel `e057c89` notebook akışı ayrı bir alternatiftir: diğer ölçüm laglarını train üzerinde fit edilmiş imputer sonrasındaki `g_clean` üzerinden üretir; PM2.5 geçmişini ham seriden hesaplar ve rolling std NaN'larını sıfıra doldurur. Bu akış mevcut v5 paketinin üretim yöntemi olarak doğrulanmamıştır.
- Rolling std'deki küçük farkların kesin nedeni belirlenemedi.
- Bu denetim PR #13 `FoldPreprocessor` ile PR #14 `CommonFoldPreprocessor` eşdeğerliğini kanıtlamaz. GB deneylerinin eski protokol metadata'sı korunmuştur.
- S2 geçmiş PM2.5 kullanımının geçerliliği, geçmiş gerçek ölçümlerin tahmin anında erişilebilir olduğu tek adımlı tahmin senaryosuna bağlıdır.
- Test verisi bu denetimde kullanılmadı. İncelenen train/validation satırlarında dış train imputer'ından kaynaklı doldurulmuş lag/rolling değeri görülmedi; bu, bütün veri üretim sürecinin kaynak kod düzeyinde sızıntısız olduğunun kesin kanıtı değildir.
