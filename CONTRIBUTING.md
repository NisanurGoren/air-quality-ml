# Katkı rehberi

Herkes kendi görev dalında çalışır. Tüm PR'ların hedefi `develop` olmalıdır. `main` üzerinde değişiklik yapılmaz.

## Görev dalı

```bash
git fetch origin
git switch develop
git pull --ff-only origin develop
git switch -c model/random-forest
```

Yerelde `develop` yoksa `git switch --track origin/develop` kullan. Dal adını kendi görevine göre seç: `data/cleaning`, `features/preprocessing`, `model/xgboost`, `app/streamlit`.

## Değişiklik gönderme

```bash
git add <ilgili-dosyalar>
git commit -m "feat: add random forest training"
git push -u origin model/random-forest
```

PR açarken **base: develop**, **compare: kendi dalın** seçilir. Açıklamaya değişikliği ve çalıştırılan kontrolleri yaz. Veri/model değişikliği varsa veri sürümünü, senaryoyu ve metrikleri ekle.

Bir başka ekip üyesinin incelemesinden sonra PR birleştirilir.

## Ortak kurallar

- Ham veri, sanal ortam, model dosyaları ve gizli bilgiler commit edilmez.
- Ortak veri ayrımı, özellikler ve bağımlılık değişiklikleri ilgili üyelerle paylaşılır.
- Notebook çıktıları küçük tutulur.
- Test verisi model veya hiperparametre seçimi için kullanılmaz.
- Görev dalına ortak güncellemeleri almak için, yerel değişiklikleri kaydettikten sonra `git fetch origin` ve `git merge origin/develop` kullanılır.
