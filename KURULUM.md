# KURULUM — Smoke or Cloud ekip kılavuzu

Bu dosya ekibe katılan birinin projeyi sıfırdan kurup çalışmaya başlaması için yazıldı.
Bölümleri sırayla izleyin. Bir yapay zekâ ajanına kurdurmak isterseniz bu dosyayı ona verin
ve en alttaki **"Ajanlar için notlar"** bölümünü özellikle okutun.

Takıldığınız yerde Arhan'a yazın. Özellikle **"Yapılmayacaklar"** listesinin dışına çıkmanız
gerekiyorsa önce sorun.

---

## 0. Proje ve neyin nerede durduğu

Kamera tabanlı orman yangını tespitinde bulut, sis ve pus yanlış alarmlarını azaltmaya
çalışıyoruz. YOLO düşük eşikle duman adayları üretir, her aday kutu klasik görüntü işleme
özellikleri ve LightGBM ile "gerçek duman / yanlış alarm" diye doğrulanır. Ayrıntı: `README.md`.

| Ne | Nerede | Not |
|---|---|---|
| Kod | GitHub: `Arhan-Gezer/smoke-or-cloud` (private) | Herkes buradan çeker |
| Colab notebook'u | Repo içinde: `notebooks/colab_runner.ipynb` | Kod içermez, sadece çalıştırır |
| Veri (ham) | Herkesin **kendi** Google Drive'ı: `MyDrive/smoke-or-cloud/data/raw_snapshot.tar` | Repo'ya girmez |
| Çıktılar (model, metrik) | Kendi Drive'ınız: `MyDrive/smoke-or-cloud/outputs` | Repo'ya girmez |
| Ortak klasör: YOLO modeli, adaylar, veri arşivi | Arhan'ın Drive'ı, [paylaşılan `smoke-or-cloud` klasörü](https://drive.google.com/drive/folders/1p2RFa4jjZquClXg1rUjvOLC2vCIILxHk?usp=sharing) | Salt okunur. Kullanımı: 2.5 |
| Hangi görüntü hangi bölmede | Repo içinde: `splits/manifest.csv` | Herkes aynı dosyayı kullanır, **değiştirilmez** |

Veri setleri: Pyro-SDIS v2.0 (Hugging Face, 12.378 görüntü) ve HPWREN FIgLib'den 200 dizilik bir
örnek (3.914 kare). İkisi de notebook'taki indirme hücresiyle iner.

---

## 1. Erişim (bir kere)

### 1.1 GitHub
1. GitHub hesabınızın kullanıcı adını Arhan'a gönderin. Arhan sizi repo'ya **Collaborator**
   olarak ekler.
2. GitHub'dan gelen daveti (e-posta veya github.com'daki bildirim) **kabul edin**. Kabul
   etmeden repo size "Repository not found" olarak görünür.

### 1.2 GitHub token'ı (Colab'ın kodu indirebilmesi için)
Colab'daki makine GitHub'a giriş yapmış değil. Private repo'yu indirebilmesi için bir token
gerekiyor.

**Collaborator'lar classic token kullanmalı.** Fine-grained token'lar başkasının hesabındaki
repolara collaborator olarak erişemiyor (GitHub'ın bilinen bir kısıtı). Repo sahibi (Arhan)
fine-grained kullanabilir.

1. GitHub → sağ üst profil resmi → **Settings** → sol menünün en altında **Developer settings**
   → **Personal access tokens** → **Tokens (classic)** → **Generate new token** →
   **Generate new token (classic)**.
2. **Note:** `colab-smoke-or-cloud`. **Expiration:** sunum tarihinden sonraya bir tarih.
3. **Scopes:** sadece **`repo`** kutusunu işaretleyin.
4. **Generate token** → `ghp_` ile başlayan token'ı hemen kopyalayın (bir daha gösterilmez).

Token bir şifredir: kimseyle paylaşmayın, koda, notebook'a veya sohbete yapıştırmayın. Sadece
bir sonraki adımdaki Colab Secrets'a girer.

### 1.3 Colab'da GitHub izni ve token
1. https://colab.research.google.com adresinde **File → Open notebook → GitHub** sekmesi.
2. **Include private repos** kutusunu işaretleyin, açılan pencerede Colab'ın GitHub hesabınıza
   erişmesine izin verin.
3. Listeden `Arhan-Gezer/smoke-or-cloud` → `notebooks/colab_runner.ipynb` dosyasını açın.
   Doğrudan link (GitHub izni verildikten sonra çalışır):
   https://colab.research.google.com/github/Arhan-Gezer/smoke-or-cloud/blob/main/notebooks/colab_runner.ipynb
4. Sol kenar çubuğunda 🔑 (**Secrets**) → **Add new secret**:
   - **Name:** `GH_TOKEN`
   - **Value:** 1.2'de kopyaladığınız token
   - **Notebook access** anahtarını açın (gri ✕ → renkli ✓).

Secrets sizin Google hesabınıza aittir, notebook'la paylaşılmaz. Herkes kendi token'ını
kendi Secrets'ına ekler.

---

## 2. Colab'da çalıştırma

### 2.1 Her oturumun başında
1. Notebook'u **her zaman repo'dan açın** (1.3'teki link veya File → Open notebook → GitHub).
   Daha önce açtığınız eski bir kopyada eski hücreler kalır.
2. **Runtime → Change runtime type → T4 GPU.**
3. Hücreleri **yukarıdan aşağı tek tek** çalıştırın. **"Tümünü çalıştır" kullanmayın.**

| Hücre | Ne yapar | Beklenen çıktı |
|---|---|---|
| Settings | Drive'ı bağlar, yolları ayarlar | Açılan izin penceresinde aynı Google hesabını seçin, **"Tümünü seç"** kutusunu işaretleyip Devam deyin. Çıktıda `Tesla T4` |
| Get the code | Repo'yu indirir/günceller, testleri çalıştırır | Son commit satırı ve `... passed` |
| Data | Drive'daki arşivi yerel diske açar (~1 dk) | `figlib  pyro_sdis`. İlk seferinizde "No archive on Drive yet" yazar → 2.5 (ortak klasör) ya da 2.2 |

### 2.2 İlk seferinize özel: veriyi kendi Drive'ınıza indirmek
Ortak klasörü kullanıyorsanız (2.5) bu bölümü atlayın: veri oradaki arşivden açılır, indirme
ve 3 GB yer gerekmez.

Drive'ınızda en az **3 GB boş yer** olsun.

1. **Download the data** hücresini çalıştırın (yaklaşık 5 dakika). Beklenen satırlar:
   - `12378 images (10744 with smoke, 1634 without) from 213 cameras`
   - `3914 frames (1957 before ignition, 1957 after), 8 failed` — birkaç karenin inmemesi normal.
   - En sonda yaklaşık 2.2 GB'lık `raw_snapshot.tar`.
2. Çıktıda `NOT archived: metadata.csv missing` görürseniz yukarıdaki hatayı Arhan'a gönderin.
3. Sonraki oturumlarda bu hücreyi atlayın. "Data" hücresi arşivi kendisi açar.

### 2.3 Sonraki hücreler
- **Make the splits: ÇALIŞTIRMAYIN.** Bölme listesi (`splits/manifest.csv`) repo'da hazır.
  Yeniden üretmek herkesin sonuçlarını karşılaştırılamaz yapar.
  Liste 16 Aralık'ta bir kez düzeltildi: aynı kulenin farklı adları (ör. `nemours` ve
  `nemours-01`) farklı bölmelere düşüyordu. O tarihten önce üretilmiş YOLO ağırlıkları,
  aday ve özellik dosyaları geçersiz; "Get the code" hücresiyle güncel listeyi çekin.
  20 Aralık'ta FIgLib'in tamamı `test`'e alındı (YOLO'yu etkilemez); o tarihten önce
  üretilmiş aday ve özellik dosyaları da geçersiz.
- **Stage 1: ÇALIŞTIRMAYIN.** YOLO 21 Aralık'ta eğitildi; model ve adaylar ortak klasörde (2.5).
  Yeniden eğitilen model farklı adaylar üretir ve sonuçlar karşılaştırılamaz olur.
- **Stage 2 / Evaluation:** eğitim ekipte koordineli yapılıyor. Kimin ne zaman
  eğitim çalıştıracağını Arhan'la konuşun. Çıktılar sizin Drive'ınızdaki
  `smoke-or-cloud/outputs` klasörüne yazılır. YOLO eğitimi ve aday çıkarma T4'te tahminen
  30–45 dakika sürer.

### 2.4 Oturumlar hakkında
- Colab oturumu bir süre işlem yapılmazsa veya birkaç saat sonra kapanır. Yerel disk
  (`/content`) silinir, Drive'daki arşiv ve çıktılar kalır. Yeni oturumda 2.1'den başlayın.
- Kendi dalınızı Colab'da denemek için "Get the code" hücresinden sonra yeni bir hücrede:
  ```python
  !git -C {REPO_DIR} fetch -q origin
  !git -C {REPO_DIR} checkout DAL-ADI
  ```

### 2.5 Ortak klasör: YOLO modeli, adaylar ve veri

Arhan'ın Drive'ındaki `smoke-or-cloud` klasörü ekiple **görüntüleyen** olarak paylaşıldı:
https://drive.google.com/drive/folders/1p2RFa4jjZquClXg1rUjvOLC2vCIILxHk?usp=sharing

İçinde YOLO modeli (`outputs/models/yolo_best.pt`), aday kutular (`outputs/candidates/`, 4 dosya)
ve veri arşivi (`data/raw_snapshot.tar`) var. Özellik, deney ya da görselleştirme işi yapan
herkes YOLO'yu kendisi eğitmeden bunları kullanır.

1. **Kısayol (bir kere).** Linki açın. Klasör adının yanındaki oka (ya da "Benimle
   paylaşılanlar"da klasöre sağ tıklayıp **Düzenle**) → **Kısayol ekle** → **Drive'ım** →
   Ekle. Sonra Drive'ım'da kısayola sağ tıklayıp **Yeniden adlandır**:
   `smoke-or-cloud-ortak`. Kısayolun adı `smoke-or-cloud` **kalmasın**: notebook sizin kendi
   klasörünüzü bu adla arar, karışırsa çıktılar yazılamaz.
2. **Veri (her oturumda, 2.2 yerine).** Settings hücresinden sonra yeni bir hücrede:
   ```python
   SHARED = "/content/drive/MyDrive/smoke-or-cloud-ortak"
   SNAPSHOT = f"{SHARED}/data/raw_snapshot.tar"
   ```
   Ardından **Data** hücresi arşivi ortak klasörden açar. Çıktıda `figlib  pyro_sdis` görünmeli.
   Herkes aynı arşivi kullandığı için görüntüler birebir aynıdır.
3. **Model ve adaylar (bir kere; Arhan yeni aday üretti derse tekrar).** Settings'ten sonra
   yeni bir hücrede:
   ```python
   # Ortak klasörden YOLO modelini ve adayları kendi Drive'ınıza kopyalar
   import os, shutil
   SHARED = "/content/drive/MyDrive/smoke-or-cloud-ortak"   # 1. adımdaki kısayol
   FILES = ["outputs/models/yolo_best.pt",
            "outputs/candidates/lgbm_train_candidates.csv", "outputs/candidates/lgbm_train_meta.json",
            "outputs/candidates/test_candidates.csv", "outputs/candidates/test_meta.json"]
   missing = [f for f in FILES if not os.path.exists(f"{SHARED}/{f}")]
   if not os.path.isdir(SHARED):
       print("Kısayol bulunamadı:", SHARED, "-> KURULUM.md 2.5, 1. adım")
   elif missing:
       print("Ortak klasörde eksik:", missing, "-> Arhan'a yazın")
   else:
       for f in FILES:
           dst = f"{DRIVE_DIR}/{f}"
           os.makedirs(os.path.dirname(dst), exist_ok=True)
           shutil.copy2(f"{SHARED}/{f}", dst)
           print(f"{os.path.getsize(dst) / 1e6:6.1f} MB  {dst}")
   ```
   Beş satır yazmalı; `yolo_best.pt` yaklaşık 19 MB, aday dosyaları 1–2 MB. Kopyalar sizin
   `MyDrive/smoke-or-cloud/outputs/` klasörünüze gider; Stage 2 ve özellik scriptleri oradan
   okur.

Kısayol Colab'de görünmüyorsa (`Kısayol bulunamadı`), Drive'ı yeniden bağlayın
(Settings hücresi) ve adı kontrol edin. Yine olmazsa veriyi 2.2'deki gibi indirin ve beş
dosyayı ortak klasörden elle indirip kendi `outputs` klasörünüze aynı yollarla yükleyin.

---

## 3. Bilgisayarda kurulum (kod yazacaklar için)

Bilgisayarda kod yazılır ve testler çalıştırılır. Eğitim Colab'da yapılır, veri bilgisayara
indirilmez.

Gerekenler: **Git**, **Python 3.10 veya üstü**, bir editör (VS Code önerilir).

```powershell
# 1) Repo'yu indirin (ilk seferde tarayıcıda GitHub girişi açılır)
git clone https://github.com/Arhan-Gezer/smoke-or-cloud.git
cd smoke-or-cloud

# 2) Sanal ortam — Windows PowerShell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
#    macOS / Linux:  python3 -m venv .venv  &&  source .venv/bin/activate

# 3) Testler için yeterli paketler (hafif, torch/YOLO kurmaz)
pip install numpy pandas opencv-python-headless scikit-image scikit-learn lightgbm pyarrow tqdm requests pytest

# 4) Kontrol
python -m pytest -q
```

Son satırda `... passed` görmelisiniz ve `failed` olmamalı.

- `Activate.ps1` için "running scripts is disabled" hatası alırsanız bir kere şunu çalıştırıp
  tekrar deneyin: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`
- `pip install -r requirements.txt` tam kurulumdur. YOLO ve torch'u da kurar (birkaç GB).
  Bilgisayarda eğitim yapmayacaksanız gerekmez.
- `.venv/` klasörü git'e girmez (`.gitignore`'da).

---

## 4. Günlük çalışma akışı (git)

```powershell
# İşe başlamadan: main'i güncelle
git checkout main
git pull

# Kendi dalını aç (kısa, Türkçe karaktersiz bir ad)
git checkout -b ozellik/gokyuzu-maskesi

# ... kodu değiştir, testleri çalıştır ...
python -m pytest -q

# Değişen dosyaları TEK TEK ekle
git add src/dip_features.py tests/test_dip_features.py
git commit -m "Gökyüzü maskesi özelliği eklendi"

# Dalı GitHub'a gönder
git push -u origin ozellik/gokyuzu-maskesi
```

Sonra GitHub'da repo sayfasında çıkan **Compare & pull request** butonuyla bir Pull Request
açın. Arhan inceleyip `main`'e birleştirir.

Kurallar:
- **Commit mesajları Türkçe, kısa ve sade:** ne yaptığınızı tek cümlede söyleyin.
- Her değişiklikle birlikte ilgili testi ekleyin veya güncelleyin. PR açmadan önce
  `python -m pytest -q` geçmeli.
- Yeni bir özellik ekliyorsanız `README.md`'deki ilgili yeri de güncelleyin.

---

## 5. Yapılmayacaklar

1. **`scripts/make_splits.py`'yi çalıştırmayın, `splits/manifest.csv`'yi değiştirmeyin.**
   Bölme bir kere yapıldı. Değişirse önceki bütün sonuçlar karşılaştırılamaz olur.
2. **Veri, model ağırlığı ve çıktı commit'lemeyin:** `data/`, `outputs/`, `*.pt`, `*.pkl`,
   `*.tar`, görüntüler. `.gitignore` bunları engeller, ama zorla eklemeyin.
3. **Token veya API anahtarını hiçbir yere yazmayın:** kod, notebook, commit, sohbet. Sadece
   Colab Secrets.
4. **`git add .` kullanmayın.** Dosyaları tek tek ekleyin, yanlışlıkla bir şey girmesin.
5. **`main`'e doğrudan push etmeyin, `git push --force` kullanmayın.** Her değişiklik bir
   dal ve Pull Request üzerinden gelir.
6. **Colab'da "Tümünü çalıştır" kullanmayın.** İndirme ve bölme hücreleri tek seferlik.
7. **Colab'da "Save a copy in GitHub" kullanmayın.** Repo'daki notebook'un üzerine yazar.
   Notebook'ta değişiklik gerekiyorsa VS Code'da yapıp Pull Request açın.
8. **Çıktıları dolu bir notebook commit'lemeyin** (Edit → Clear all outputs).
9. **`REDOWNLOAD = True`'yu sürekli açık bırakmayın.** Sadece arşiv bozuk veya eksikse kullanılır.
10. **Pyronear'ın hazır duman modellerini başlangıç ağırlığı yapmayın.** Pyronear verisiyle
    eğitildikleri için test setine sızarlar. YOLO `yolo11s.pt` (COCO) ile başlar.
11. **Eski `SmokeOrCloud_Pipeline.ipynb`'yi ve Roboflow verisini kullanmayın, repo'ya eklemeyin.**
    O veride kutular resmin içine çizilmişti. Notebook'ta da açık bir API anahtarı var.
12. **Repo'yu public yapmayın, kodu grup dışıyla paylaşmayın.** Ders kuralı: paylaşılan veya
    kopyalanan dosyalar intihal sayılıyor.

---

## 6. Sık karşılaşılan hatalar

| Hata | Sebep | Çözüm |
|---|---|---|
| `MessageError: credential propagation was unsuccessful` (Settings) | Drive izin ekranında kutuların hepsi işaretlenmedi | Hücreyi tekrar çalıştırın, izin ekranında **"Tümünü seç"** |
| `remote: Repository not found` (Get the code) | Davet kabul edilmedi, token yok veya `repo` yetkisi yok, `REPO` satırı yanlış | 1.1 ve 1.2'yi kontrol edin. `REPO = "Arhan-Gezer/smoke-or-cloud"` olmalı |
| `SecretNotFoundError` / `GH_TOKEN` hatası | Secret yok veya Notebook access kapalı | 1.3 / 4. adım |
| Sonraki hücrelerde `No such file or directory: '/content/smoke-or-cloud'` | "Get the code" başarısız oldu | Önce onun hatasını çözün |
| `FileNotFoundError: ... metadata.csv` | "Data" hücresi çalışmadı ya da arşiv eksik | "Data" hücresini çalıştırın. Uyarı verirse indirme hücresini `REDOWNLOAD = True` ile bir kere çalıştırın |
| Notebook'ta `LOCAL_DATA` satırı yok, hücreler farklı | Eski bir kopya açık | Notebook'u repo'dan yeniden açın (2.1) |
| Colab'da `git pull` → "untracked working tree files would be overwritten" | Colab'daki kopyada aynı adlı takip edilmeyen bir dosya var | Hatadaki dosyayı `!rm` ile silip tekrar çalıştırın |
| `nvidia-smi: not found` veya GPU yok | Runtime GPU değil | Runtime → Change runtime type → T4 GPU |
| `fatal: pathspec '...' did not match any files` (git add) | Dosya o yolda yok | Yolu `git status` ile kontrol edin |
| PowerShell'de "running scripts is disabled" | Sanal ortam betiğine izin yok | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |

---

## Ajanlar için notlar

Bu kılavuzu bir yapay zekâ ajanına (Claude Code vb.) uygulatıyorsanız:

- Bölüm 3'teki kurulumu ajan yapabilir, en sonda `python -m pytest -q` ile doğrulamalı.
- GitHub girişini, daveti kabul etmeyi, token oluşturmayı ve Colab/Drive izin pencerelerini
  **insan** yapar. Ajan token oluşturmaz, görmez, saklamaz.
- Ajan **commit ve push yapmadan önce insana sormalı**. Bölüm 5'teki yapılmayacaklar ajan
  için de geçerlidir.
- `splits/manifest.csv`, `.gitignore` ve `notebooks/colab_runner.ipynb` ajan tarafından
  izinsiz değiştirilmez.
- Kod değişikliklerinde mevcut testler bozulmamalı; yeni davranış için test eklenmeli.
