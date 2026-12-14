# Gradient Boosting arayüz entegrasyonu

Bu adaptör, mevcut PR #11 kaynaklı `CommonFoldPreprocessor` ile eğitilmiş
S1/S2 `common_tuned_v1` pipeline'larını kullanır. Yeni ortak ön işlemeciyle
eşdeğerlik iddiası içermez. Eğitim, tuning, refit, test okuması veya dosya
yazımı yapmaz. Nihai test ve sınıf politikası kararı ayrı işlerdir.

## Gerekli model dosyaları

Repo köküne göre her senaryoda iki yerel dosya gerekir:

- `artifacts/gradient_boosting_S1_common_tuned_v1/pipeline.joblib`
- `artifacts/gradient_boosting_S1_common_tuned_v1/metadata.json`
- `artifacts/gradient_boosting_S2_common_tuned_v1/pipeline.joblib`
- `artifacts/gradient_boosting_S2_common_tuned_v1/metadata.json`

Bu patch model dosyalarını içermez. Berke'ye teslim için bu dört dosya
ayrıca paketlenmelidir; kaynak kod PR'ına büyük model dosyaları eklenmez.
Joblib yalnızca kendi eğittiğimiz/güvenilir kaynaktan gelen dosyalarda
kullanılmalıdır: yükleme pickle kodu çalıştırabilir. SHA-256, güvenilir
kanaldan alınmış beklenen değerle karşılaştırıldığında bütünlük sağlar;
yalnızca yeni hash hesaplamak kaynağı doğrulamaz.

Kayıtlı modellerin metadata'sıyla aynı Python major/minor ve aynı
sklearn/numpy/pandas/joblib sürümleri kullanılır. Mevcut kayıtlar:
Python 3.12, sklearn 1.9.1, numpy 2.5.5, pandas 2.3.3, joblib 1.6.0.
Adaptör uyuşmazlıkta modeli deserialize etmeden durur.

## Python kullanımı

```python
from air_quality.models.gradient_boosting.inference import GradientBoostingPredictor

predictor = GradientBoostingPredictor("S1")
required_columns = list(predictor.required_features)
# frame: özellikleri hazırlanmış DataFrame; hedef/datetime gibi ek sütunlar içermez.
predictions = predictor.predict_batch(frame)
value = predictor.predict_one(frame.iloc[0].to_dict())
```

S1 ham özellik sözleşmesi 35, S2 73 sütun içerir. Kesin sıra ve isimler
`required_features` / model metadata'sından alınır. Kullanıcıdan gelen sütun
sırası adaptör tarafından düzenlenir; eksik/fazla/tekrarlı sütunlar reddedilir.
Dönüş Series'i girdi satır sırasını ve index'ini korur. Girdi değiştirilmez.
Sayısal NaN değerleri eğitimde öğrenilmiş medyanlarla tamamlanır;
sonsuz/geçersiz sayısal değerler reddedilir. Bilinmeyen kategoriler kayıtlı
OHE'nin handle_unknown='ignore' davranışıyla işlenir.

Eksik bir sütun ile o sütundaki eksik ölçüm aynı şey değildir. Takvim,
lag/rolling ve yardımcı sütunlar sözleşmeye uygun hazırlanmış olmalıdır.
Adaptör geçmiş özellikleri sıfırla doldurmaz, otomatik üretmez. S2 geçmiş
gerçek ölçümleri gerektirir; tek satır güncel ölçüm formu tek başına yeterli
değildir. Geçmiş gerçeklerin erişilebilirliği tek adımlı senaryo koşuludur.
PM2.5 hedefi, datetime ve rapor anahtarları modele özellik olarak verilmez.

Çıktı negatifleri sıfıra kırpılmış, yuvarlanmamış PM2.5 tahminidir.
Seviye sınıfı/AQI değildir. Sınıf dönüşümü, eşikler, ondalık işlemi ve 24
saatlik toplulaştırma bu adaptörün dışında ortak politika ile uygulanmalıdır.

## Streamlit örneği

```python
import streamlit as st
from air_quality.models.gradient_boosting.inference import GradientBoostingPredictor

@st.cache_resource
def load_gb(scenario, artifacts_dir, expected_model_sha256):
    return GradientBoostingPredictor(scenario, artifacts_dir, expected_model_sha256)

# Beklenen model hash'ini güvenilir teslim manifestosundan alın.
# model = load_gb("S1", "artifacts", trusted_manifest["S1"]["model_sha256"])
# result = model.predict_batch(prepared_frame)
```

Hash cache anahtarına dahil edilmiştir. Model teslimi değişirse metadata
uyumunu da kontrol edin ve cache'i temizleyin. Streamlit bağımlılığı bu
adaptör tarafından eklenmez; arayüz ortamına aittir.

## Yerel gerçek model doğrulaması

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -p "test_gradient_boosting*.py" -v
python -m air_quality.models.gradient_boosting.inference --scenario S1 --check-validation
python -m air_quality.models.gradient_boosting.inference --scenario S2 --check-validation
```

Kontrol model/metadata kimliğini, parametreleri, sürümleri ve beş validation
girdisinin kayıtlı SHA-256 değerlerini denetler. Ardından bütün validation
satırlarını orijinal CSV'yle station/datetime, hedef ve tahmin bazında
karşılaştırır (`atol=1e-10, rtol=1e-12`). Başarıda senaryo başına
`matched_validation_rows: 61823` beklenir. Sadece model yüklemek için
`--check-validation` verilmez; bu durumda veri dosyaları okunmaz.

Gerçek modeller adaptörün geliştirildiği ortamda mevcut olmadığından bu
kontrol kullanıcının yerel ortamında yapılmalıdır. Altı sentetik entegrasyon
testi: tekil/toplu tahmin eşitliği, sıra/kırpma, girdi korunması, eksik ve
bilinmeyen kategoriler, sürüm/hash/şema/parametre reddi ve validation
satır anahtarı/tahmin bozulması denetimlerini kapsar. Fit çağrıları tahmin
testinde yasaklanmıştır.
