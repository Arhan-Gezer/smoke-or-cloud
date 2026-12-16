# Duman mı Bulut mu: tasarım belgesi

Son güncelleme: 16.12.2026 · Teslim ve sunum: 23.12.2026

Bu dosya projede **ne yapacağımızı, nasıl ve neden** yapacağımızı anlatır. Ekip üyeleri ve
kullandıkları yapay zekâ ajanları için başvuru kaynağıdır. Bir işe başlamadan önce ilgili
bölümü okuyun.

| Soru | Bakılacak yer |
|---|---|
| Ne yapıyoruz, sistem nasıl çalışıyor, bir iş neyi kapsıyor | Bu dosya |
| Kurulum, Colab, git akışı, yapılmayacaklar | [KURULUM.md](KURULUM.md) |
| Kim hangi işte, iş hangi durumda | GitHub panosu ve issue'lar |
| Komutlar ve veri özeti (İngilizce) | [README.md](README.md) |

Üç kural:

- **Durum burada tutulmaz.** "Kim yapıyor, bitti mi" bilgisi yalnızca panodadır. Bu dosyada
  bir öğenin yanında *var* ya da *planlı (#n)* yazar, o kadar. `#n` GitHub issue numarasıdır.
- **Çelişkide bu dosya geçerlidir.** Issue metni ile bu dosya ayrışırsa buradaki tasarım esas
  alınır ve issue düzeltilir.
- **Tasarımı değiştiren PR bu dosyayı da değiştirir.** Planlı bir öğeyi gerçekleştiren PR,
  aynı PR'da işaretini *var* yapar.

Ajanlar önce [bölüm 12](#12-ajanlar-için-çalışma-kuralları)'yi okusun.

---

## 1. Amaç

**Problem.** Kule kameralarıyla orman yangını erken tespitinde dedektörler bulutu, sisi ve
pusu dumanla karıştırır. Her yanlış alarm bir operatörün zamanını alır ve sisteme güveni
azaltır.

**Yaklaşım.** İki aşamalı bir hat:

1. **Aday üretimi (AI).** YOLO11s bilerek düşük bir eşikte çalışır ve "duman olabilir" dediği
   kutuları verir. Amaç dumanı kaçırmamaktır; fazla kutu sorun değildir.
2. **Doğrulama (DIP + ML).** Her aday kutu için klasik görüntü işleme özellikleri çıkarılır.
   LightGBM bu özelliklerle "gerçek duman / yanlış alarm" kararı verir.

**Hipotez.** Duman ile bulut, tek bir kutunun içine bakınca birbirine benzer. Ayıran şey çoğu
zaman bağlamdır: duman yerden yükselir ve kaynağı ufkun altındadır, yarı saydamdır,
arkasındaki araziyi bulanıklaştırır; bulut ufkun üstünde durur, kenarı ve dokusu farklıdır.
Bu farklar klasik görüntü işlemeyle ölçülebilir ve dedektörün güven skoruna ek bilgi katar.

**Başarı ölçütü.** Test bölmesinde, aynı recall'da *dumansız görüntü başına yanlış alarm
oranını* eşiği ayarlanmış YOLO'ya göre düşürmek. Karşılaştırılan yöntemler:

| Yöntem | Açıklama |
|---|---|
| `yolo_low` | YOLO, conf ≥ 0.15 (aşama 1 tek başına) |
| `yolo_tuned` | YOLO, eşiği `lgbm_train` üzerinde ayarlanmış. **Geçilmesi gereken baz çizgisi** |
| `verifier_with_conf` | DIP özellikleri + YOLO güveni ile LightGBM |
| `verifier_dip_only` | Yalnız DIP özellikleriyle LightGBM (DIP'in tek başına katkısı) |

Doğrulayıcı YOLO'yu geçemezse bu da bir sonuçtur: sayılar olduğu gibi raporlanır, nedeni
ablasyon ve hata analiziyle açıklanır. Sonucu iyi göstermek için bölme, eşik ya da test seti
değiştirilmez.

**Kapsam dışı.** Alev tespiti, video ya da zamansal model (opsiyonel #37 hariç), gerçek
zamanlı çalışma, yeni veri etiketleme, piksel düzeyinde duman segmentasyonu.

## 2. Teslim, puanlama ve takvim

Şartname: dersin verdiği `COMP 4360 – Final Project.pdf` (repo'da değil). Özeti:

- Proje DIP ve AI/ML'i birlikte kullanmalı, tekrarlanabilir olmalı.
- Zip adı `FinalProject_<GrupAdı>.zip`. İçinde `src/` (bütün kaynak kod), `report.pdf`,
  `presentation.pdf`. **Sunumdan önce** yüklenir; geç teslim notlanmaz.
- Puanlama: sunum 50, rapor 30, özgünlük ve emek 20.
- Rapor en az 5 sayfa, yapısı sabit ([bölüm 7](#7-rapor-ve-sunum-planı)), kaynaklar APA.
- Kendi fikrimiz olan konu için hoca onayı şart (#1).

Şartnamenin istediği DIP başlıkları ve bizdeki karşılıkları:

| Şartname başlığı | Bizdeki karşılığı | Durum |
|---|---|---|
| Color space conversions | HSV ve LAB özellikleri | var |
| Spatial filtering | Sobel, Laplacian, Canny; dark channel'daki minimum filtre | var |
| Feature extraction | GLCM, entropi, FFT, geometri, çevre farkı | var |
| Segmentation | Eşiklemeyle gökyüzü maskesi | planlı (#10) |
| Morphological processing | Maske temizleme (açma, kapama); dark channel'da erozyon | erozyon var, maske planlı (#10) |
| Histogram operations | Kutu ile çevresi arasında histogram mesafeleri | planlı (#13) |
| Intensity transformations | CLAHE ön işleme | planlı (#14) |

Takvim. Milestone bir son tarihtir, başlangıç değil.

| Milestone | Son gün | Bitmiş olması gereken |
|---|---|---|
| M1 Temel hat | 17 Ara | YOLO eğitildi, adaylar paylaşıldı, zincir uçtan uca çalıştı, özellik kodu modüllere bölündü, rapor ve slayt iskeleti hazır |
| M2 Özellikler dondu | 19 Ara | Yeni DIP özellikleri birleştirildi. Bu tarihten sonra yeni özellik eklenmez |
| M3 Deneyler ve figürler | 20 Ara | Ablasyon, PR eğrisi, karışıklık matrisi, özellik önemi, hata vakaları, bütün figürler |
| M4 Rapor ve slayt taslağı | 21 Ara | Raporun bütün bölümleri ve slaytlar dolu |
| M5 Teslim | 22 Ara | `report.pdf`, `presentation.pdf`, zip yüklendi; iki prova yapıldı |

## 3. Sistem akışı

```
veri (Pyro-SDIS + FIgLib)          splits/manifest.csv (repo'da, sabit)
        │                                   │
        ▼                                   ▼
[Aşama 1]  src/yolo_detector.py
   yolo_train + yolo_val ──► YOLO11s eğitimi ──► models/yolo_best.pt
   lgbm_train, test ──► conf ≥ 0.15 adaylar ──► candidates/{split}_candidates.csv
        │                                        (her aday: kutu, yolo_conf, target)
        ▼
[Aşama 2a] src/dip_features.py
   her aday kutu ──► klasik DIP özellikleri ──► features/{split}_features.csv
        │
        ▼
[Aşama 2b] src/train_lgbm.py
   lgbm_train özellikleri ──► LightGBM (grup bazlı CV) ──► models/lgbm_{tag}.pkl
        │
        ▼
[Değerlendirme] src/evaluate.py
   test özellikleri + modeller ──► metrics/comparison_table.csv, pr_sweep.csv, ...
```

Bütün çıktılar `SOC_OUTPUT_DIR` altındadır (Colab'de Drive, yerelde `outputs/`) ve git'e
girmez. Komut sırası:

```
python src/yolo_detector.py --train --epochs 25 --batch 32   # Colab GPU, ~35 dk
python src/dip_features.py
python src/train_lgbm.py
python src/train_lgbm.py --no-yolo-conf
python src/evaluate.py
```

## 4. Veri

### 4.1 Kaynaklar

| Kaynak | İçerik | Bizdeki rolü |
|---|---|---|
| **Pyro-SDIS v2.0** (Pyronear, Hugging Face `pyronear/pyro-sdis`) | 12.378 görsel (incelenen örneklerde 1280×720). 10.744'ü dumanlı (12.137 YOLO kutusu). 1.634'ü dumansız: Pyronear sisteminin gerçek yanlış alarmları | YOLO eğitimi, doğrulayıcı eğitimi, test |
| **FIgLib** (HPWREN) | 200 yangın dizisinden örneklenmiş 3.914 kare, genişlik 1280'e küçültülmüş. Kutu yok; yalnızca "tutuşmadan önce / sonra" bilgisi var | Dumansız kareler negatif örnek; tutuşma sonrası kareler görüntü düzeyinde tespit oranı için |

Dosya adları bilgi taşır:

- Pyro-SDIS: `<kuruluş>_<kamera>_<YYYY-AA-GGTSS-DD-SS>.jpg`. Kamera adı kule adı ile bakış
  açısından oluşur (`brison-110`), bazı kulelerde araya ünite numarası girer
  (`nemours-01-100`).
- FIgLib: `<epoch>_m00300.jpg` tutuşmadan 300 saniye önce, `<epoch>_p01320.jpg` tutuşmadan
  1320 saniye sonra demektir.

Kullanılmayanlar: Roboflow verisi (kutular piksellere çizilmişti, artırılmış kopyalar
bölmeler arasına sızmıştı) ve `pyro-sdis-FINAL` (v1.0 içindi, adların yalnızca %56'sı
eşleşiyor).

### 4.2 Bölmeler

`splits/manifest.csv` repo'dadır ve herkes aynı listeyi kullanır. **Yeniden üretilmez.**
Sütunlar: `image_name, rel_path, label_rel_path, source, group, has_boxes, has_smoke, split`.

| Bölme | Kaynak | Görsel | Dumanlı | Grup |
|---|---|---|---|---|
| `yolo_train` | Pyro-SDIS | 4.207 | 3.911 | 10 kule (`yolo_val` ile ortak) |
| `yolo_val` | Pyro-SDIS | 742 | 498 | |
| `lgbm_train` | Pyro-SDIS | 4.954 | 4.361 | 8 kule |
| `lgbm_train` | FIgLib | 1.958 | 984 | 17 site |
| `test` | Pyro-SDIS | 2.475 | 1.974 | 8 kule |
| `test` | FIgLib | 1.956 | 973 | 16 site |

Kurallar:

- Pyro-SDIS **kule bazında** bölünür: bir kulenin bütün kameraları aynı tarafa gider. Kule
  anahtarı, kamera adından sondaki bütün sayılar atılarak ve kuruluş adı yok sayılarak
  bulunur (213 kamera kaydı → 26 kule).
- `yolo_val`, YOLO tarafındaki kulelerden (kule, gün) bazında ayrılır; erken durdurma içindir.
- FIgLib YOLO eğitimine girmez (kutusu yok). Siteleri `lgbm_train` ile `test` arasında
  bölünür.
- Üç taraf ayrıdır çünkü YOLO kendi eğitim görsellerinde olduğundan iyi çalışır. Doğrulayıcı,
  YOLO'nun görmediği görsellerin adaylarıyla eğitilmelidir ki testteki aday dağılımına
  benzesin.

Veri dengesizdir: 26 kulenin 7'si görsellerin %87'sini taşır. YOLO tarafının %70'i tek kule
(`brison`), `lgbm_train` ağırlıklı olarak `courmettes` ve `marguerite`, `test` ağırlıklı
olarak `croix-augas` ve `cabanelle`. Raporda genelleme iddiası bu sınırla birlikte yazılır.

### 4.3 Aday etiketleri (`target`)

| Görselin türü | Adayın `target` değeri |
|---|---|
| Kutulu (Pyro-SDIS dumanlı) | Bir gerçek kutuyla IoU ≥ 0.30 ise 1, değilse 0 |
| Dumansız (Pyro-SDIS yanlış alarm, FIgLib tutuşma öncesi) | 0 |
| Dumanlı ama kutusuz (FIgLib tutuşma sonrası) | NaN: etiketlenemez, doğrulayıcı eğitimine girmez |

## 5. Bileşenler: bugünkü hali

### 5.1 Aşama 1: `src/yolo_detector.py` (var)

- `yolo11s.pt` (COCO) ağırlığından ince ayar, tek sınıf (`smoke`). Ayarlar `src/config.py`'de:
  `YOLO_IMG_SIZE = 640`, `YOLO_CONF_THRESHOLD = 0.15`, `YOLO_IOU_NMS = 0.45`,
  `YOLO_INCLUDE_NEGATIVES = False`, `RANDOM_SEED = 42`.
- `generate_candidates(split)` her aday için bir satır yazar:
  `image_name, rel_path, label_rel_path, source, group, has_boxes, has_smoke, img_w, img_h,
  x1, y1, x2, y2, yolo_conf, max_gt_iou, target`. Kutu koordinatları piksel cinsindendir.
- `{split}_meta.json`: görsel sayısı ve gerçek kutu sayısı (recall paydası).
- Eksik: aday kapsama oranı (gerçek kutuların yüzde kaçı en az bir adayla yakalandı)
  yazdırılmıyor. Bu, doğrulayıcının ulaşabileceği recall tavanıdır. Planlı (#4).

### 5.2 Aşama 2a: `src/dip_features.py` (var, 28 özellik)

Bugün bütün özellikler tek fonksiyondadır (`extract_roi_dip_features`). Hedef yapı
[bölüm 6.1](#61-özellik-paketi-srcfeatures-6)'de.

| Grup | Özellikler | DIP işlemi |
|---|---|---|
| `color` (11) | `hsv_h_cos, hsv_h_sin, hsv_h_concentration, hsv_s_mean, hsv_s_std, hsv_v_mean, hsv_v_std, lab_l_mean, lab_a_mean, lab_b_mean, lab_b_std` | HSV ve LAB dönüşümü; ton dairesel olduğu için doygunluk ağırlıklı dairesel ortalama |
| `haze` (2) | `dark_channel_mean, dark_channel_std` | Dark Channel Prior: kanallar arası minimum, ardından 15×15 erozyon |
| `edges` (5) | `sobel_mag_mean, sobel_mag_std, laplacian_var, canny_density, border_grad_ratio` | Sobel 3×3, Laplacian, Canny (50, 150) |
| `texture` (6) | `glcm_contrast, glcm_homogeneity, glcm_energy, glcm_correlation, shannon_entropy, fft_hf_ratio` | 64×64'e küçültme; 32 seviyeli GLCM; 2B FFT'de yüksek frekans payı |
| `geometry` (3) | `norm_yc, aspect_ratio, rel_area` | Kutunun konumu ve biçimi |
| `context` (1) | `surround_v_diff` | Kutu ile çevresindeki halkanın gri ortalama farkı |

4 pikselden dar ya da kısa kutular özellik çıkarımında düşer (`None`).

### 5.3 Aşama 2b: `src/train_lgbm.py` (var)

- Girdi: `lgbm_train_features.csv`, `target`'ı NaN olmayan satırlar.
- LightGBM ikili sınıflandırma: 150 ağaç, `learning_rate 0.04`, `num_leaves 15`,
  `max_depth 4`, `class_weight="balanced"`.
- 5 katlı `StratifiedGroupKFold`, gruplar `group` sütunudur (kule ya da FIgLib sitesi). Aynı
  kulenin adayları bir katın iki yanına düşmez.
- Karar eşiği kat dışı (OOF) tahminlerde F1'i en yüksek yapan değerdir; meta dosyasına
  yazılır.
- `--no-yolo-conf`: `yolo_conf` sütunu olmadan eğitir (etiket `dip_only`).
- Çıktı: `models/lgbm_{tag}.pkl`, `models/lgbm_{tag}_meta.json`,
  `metrics/feature_importance_{tag}.csv`.

### 5.4 Değerlendirme: `src/evaluate.py` (var)

- **Kutu düzeyi** (kutulu ve dumansız görsellerde): TP, FP, FN, precision, recall, F1. Bir
  yöntemin tuttuğu kutular gerçek kutularla skor sırasına göre bire bir eşleştirilir
  (IoU ≥ 0.30).
- **Yanlış alarm oranı**: dumansız görsellerin yüzde kaçında en az bir kutu tutuldu. Kaynak
  başına ayrı (`false_alarm_rate_pyro_sdis`, `false_alarm_rate_figlib`).
- **Kutusuz duman karelerinde tespit oranı** (FIgLib tutuşma sonrası): en az bir kutu
  tutulan karelerin oranı.
- Eşik taraması (`pr_sweep.csv`): her yöntem için 0.05 adımla.
- `yolo_tuned` eşiği `lgbm_train` adaylarında kutu düzeyi F1'e göre seçilir; test'e
  dokunulmaz.
- Çıktı: `metrics/comparison_table.csv`, `pr_sweep.csv`, `test_predictions.csv`,
  `evaluation_report.json`. `models/` altındaki bütün `lgbm_*_meta.json` doğrulayıcıları
  kendiliğinden tabloya girer.

### 5.5 Diğer

| Dosya | İş |
|---|---|
| `src/config.py` | Yollar (`SOC_DATA_DIR`, `SOC_OUTPUT_DIR`) ve sabitler. Sabitler yalnızca burada |
| `src/boxes.py` | IoU, YOLO etiket dosyası okuma |
| `scripts/download_*.py` | Veri indirme. Colab'de bir kez; arşiv Drive'da |
| `scripts/make_splits.py` | Bölme üretimi. **Çalıştırılmaz** (bölüm 4.2) |
| `notebooks/colab_runner.ipynb` | Colab'de adımları sırayla çalıştırır |
| `tests/` | Sentetik görüntülerle birim testleri. Veri seti gerekmez |

## 6. Planlanan işler: teknik tasarım

### 6.1 Özellik paketi `src/features/` (#6)

Üç kişi aynı anda tek fonksiyona özellik eklerse her PR çakışır. Bu yüzden özellik kodu
gruplara göre dosyalara bölünür. **Yeni özellik eklemek = yeni dosya + listeye bir satır.**

```
src/features/
  __init__.py    MODULES, FEATURE_GROUPS, FEATURE_NAMES, extract_all(ctx)
  base.py        ImageContext, RoiContext, ring_window()
  color.py       grup "color"      mevcut 11 özellik
  haze.py        grup "haze"       mevcut 2 özellik; #12 ile trans_* eklenir
  edges.py       grup "edges"      mevcut 5 özellik
  texture.py     grup "texture"    mevcut 6 özellik
  geometry.py    grup "geometry"   mevcut 3 özellik
  context.py     grup "context"    mevcut surround_v_diff
  sky.py         grup "sky"        #10
  horizon.py     grup "horizon"    #11
  histogram.py   grup "histogram"  #13
src/preprocess.py  apply_clahe()   #14
```

Grup adı dosya adıyla aynıdır ve İngilizcedir (koddaki diğer adlar gibi).

Her özellik modülünün sözleşmesi:

```python
GROUP = "edges"                                  # ablasyon grubu
NAMES = ["sobel_mag_mean", "sobel_mag_std", ...]  # sabit sıra

def extract(ctx):
    """ctx: RoiContext. Tam olarak NAMES'teki anahtarları, float değerlerle döndürür."""
```

Ortak bağlam (`base.py`):

```python
class ImageContext:              # görüntü başına bir kez kurulur
    bgr                          # uint8, H×W×3
    gray, hsv, lab               # ilk istendiğinde hesaplanır ve saklanır
    def cached(self, key, fn):   # tam görüntü haritaları: fn(self) bir kez çalışır

class RoiContext:                # aday başına bir kez kurulur
    image                        # ImageContext
    x1, y1, x2, y2               # int, görüntü sınırına kırpılmış
    bgr, gray, hsv, lab          # kutunun kırpıntıları

def ring_window(ctx, pad=SURROUND_PAD):
    """Kutunun çevresindeki halka: (pencere dilimi, halka maskesi). Halka tanımı tek yerde."""
```

Kurallar:

- Tam görüntü işlemleri (gökyüzü maskesi, ufuk, iletim haritası) `ctx.image.cached(...)` ile
  görüntü başına bir kez hesaplanır; aynı görüntünün adayları paylaşır. Özellik modülleri
  `base.py`'yi değiştirmez.
- Tanımsız değer `np.nan` olarak döner (örnek: ufuk bulunamadı). LightGBM eksik değeri
  kendisi işler; 0 uydurulmaz. Mevcut 28 özelliğin davranışı değişmez.
- 4 pikselden küçük kutuda `extract_all` bugünkü gibi `None` döndürür.
- Parametreler modülün başında adlandırılmış sabittir ve yanında gerekçesi yazar. Rapor 4.1
  her işlem için "neden bu parametre" sorusunu soruyor.
- `dip_features.py` komut satırı aracı olarak kalır. `extract_roi_dip_features(img, box)` ve
  `FEATURE_NAMES` eski adlarıyla çalışmaya devam eder, böylece `train_lgbm.py` ve mevcut
  testler değişmez.
- **Değerler birebir aynı kalmalı.** Bölmeden önce eski fonksiyonla birkaç sabit tohumlu
  sentetik görüntüde özellikler hesaplanır ve `tests/data/features_golden.json` olarak
  saklanır; test yeni kodun aynı değerleri (1e-9 toleransla) verdiğini doğrular.

Yeni bir özellik birleştiğinde `FEATURE_NAMES` değişir. Özellik tabloları yeniden üretilir
(`python src/dip_features.py`) ve doğrulayıcılar yeniden eğitilir; eski `.pkl` dosyaları
geçersizdir.

Her yeni özellik için ortak "bitti" şartı: modül `src/features/` altında ve `MODULES`
listesinde; sentetik görüntüyle birim testi var; 20 gerçek görüntüde görsel kontrol yapıldı
ve figürü `outputs/figures/` altına kaydedildi; özellik tablosunda değerler doluyor.

### 6.2 Gökyüzü maskesi: `sky.py` (#10)

Şartnamedeki *segmentation* ve *morphological processing* başlıklarını karşılar; ufuk
özelliklerinin temelidir.

Aranan bölge **arazinin üstü**dür: gökyüzü ve bulut birlikte. Bulut beyaz ya da gridir;
yalnızca "mavi kırmızıdan büyük" kuralı bulutu maskenin dışında bırakır, bu yüzden
kullanılmaz.

Başlangıç yöntemi (uygulayan kişi görsel kontrolle ayarlar):

1. Parlaklık kanalında (V ya da B) Otsu eşiği.
2. Düşük Sobel büyüklüğü şartı: gökyüzü ve bulut düzdür, arazi dokuludur.
3. Morfolojik kapama ve açma; çekirdek boyutları gerekçeli.
4. Görüntünün üst kenarına bağlı en büyük bileşen.

Özellikler: `sky_fraction` (kutunun gökyüzünde kalan oranı), `sky_fraction_ring` (çevre
halkasındaki oran).

Bilinen zor durumlar, görsel kontrolde özellikle bakılacak:

- Vadiyi dolduran sis ya da bulut denizi: maske ufkun altına taşar.
- Gece ve şafak kareleri: Otsu anlamsız sonuç verir. Karanlık karede özellikler NaN olur.
- FIgLib'de balıkgözü lens yüzünden köşeler siyahtır, üstte zaman damgası ve logo vardır.

### 6.3 Ufuk ve zemine değme: `horizon.py` (#11)

Projenin ana fikri: duman yerden yükselir, bulut ufkun üstünde serbest durur.

- Her sütunda gökyüzü maskesinin alt sınırı ufuk profilini verir; medyan filtreyle
  yumuşatılır. Harita `ctx.image.cached("horizon", ...)` ile saklanır.
- Özellikler: `bottom_to_horizon` (kutunun alt kenarı ile o sütunlardaki ufuk arasındaki
  fark, görüntü yüksekliğine bölünmüş; pozitif = ufkun altına iniyor), `touches_ground`
  (0/1), `above_horizon_ratio` (kutunun ufkun üstünde kalan oranı).
- Görsel kontrol: ufuk çizgisi çizilmiş 20 örnek.

Sınır: vadide araziye değen alçak bulut (örnek: `brison-127_2024-06-25`) bu özelliklerle tek
başına ayrılmaz. Diğer gruplarla birlikte çalışması beklenir.

### 6.4 İletim haritası: `haze.py` (#12)

Mevcut `dark_channel_mean` yalnızca kutunun içinde ve atmosferik ışıkla normalize edilmeden
hesaplanıyor. He, Sun ve Tang'ın iletim tahmini tam görüntüde yapılır:

- Tam görüntüde dark channel (15×15).
- Atmosferik ışık `A`: dark channel'ın en parlak %0.1 pikselinin görüntüdeki ortalama rengi.
- `t(x) = 1 − ω · dark(I / A)`, `ω = 0.95`.
- Özellikler: `trans_mean`, `trans_std` (kutu içi), `trans_diff_ring` (kutu ortalaması −
  halka ortalaması).
- Figür: bir duman ve bir bulut örneğinde iletim haritası.

### 6.5 Histogram mesafeleri: `histogram.py` (#13)

Şartnamedeki *histogram operations* başlığını karşılar. Soru: kutunun içi çevresinden ne
kadar farklı?

- Kutu ve çevre halkası için H-S histogramı ve gri histogram (`cv2.calcHist`, halka için
  maske ile), normalize edilmiş.
- `cv2.compareHist`: `hist_bhatta_hs` (Bhattacharyya), `hist_chi2_gray` (ki-kare).
- Birim test: aynı bölge için mesafe ≈ 0, farklı renkte bölge için belirgin biçimde büyük.

### 6.6 CLAHE ön işleme: `src/preprocess.py` (#14)

Şartnamedeki *intensity transformations* başlığını karşılar; pus ve düşük kontrasta karşıdır.

- `apply_clahe(bgr)`: LAB'ın L kanalına CLAHE; `clipLimit` ve `tileGridSize` gerekçeli.
- `python src/dip_features.py --clahe`: özellikler CLAHE uygulanmış görüntüden çıkarılır ve
  `features/{split}_features_clahe.csv` olarak yazılır. Bayraksız çıktı değişmez.
- Doğrulayıcının meta dosyasına hangi özellik dosyasıyla eğitildiği yazılır; `evaluate.py`
  her doğrulayıcıyı kendi varyantının test özellikleriyle çalıştırır.
- Önce/sonra figürü (rapor 6.2 "before/after DIP" istiyor).

### 6.7 Deneyler ve figürler (#18–#23)

| # | İş | Tasarım |
|---|---|---|
| 18 | Karışıklık matrisi ve kaynak kırılımı | `evaluate.py`'ye: görüntü düzeyinde karışıklık matrisi (dumanlı/dumansız × alarm var/yok) ve görüntü düzeyi P/R/F1; bütün metrikler Pyro-SDIS ve FIgLib için ayrı |
| 19 | Ablasyon | `train_lgbm.py --drop-group <grup>` ve `--only-group <grup...>`; etiketler `drop_<grup>`, `only_<grup>`. Özellikler bir kez hesaplanır, yalnızca LightGBM yeniden eğitilir. Tablo: her grup çıkarılınca ve tek başınayken F1, recall, yanlış alarm oranı; YOLO güveni var/yok; CLAHE açık/kapalı |
| 20 | PR eğrisi ve çalışma noktası | `yolo` ile doğrulayıcı tek grafikte. Sunumun ana sayısı: sabit recall'da (ör. 0.90) yanlış alarm oranı farkı |
| 21 | Özellik önemi ve SHAP | Gain önemi (ilk 15). SHAP: `model.predict(X, pred_contrib=True)`; ek kütüphane gerekmez |
| 22 | Görselleştirme | `src/visualize.py`: DIP adımları paneli (orijinal → HSV/LAB → Sobel → dark channel/iletim → gökyüzü maskesi ve ufuk → CLAHE); tahmin görselleri (kabul yeşil, ret kırmızı, kaçırılan gerçek kutu sarı); aynı sahnede YOLO ile YOLO+doğrulayıcı yan yana |
| 23 | Hata vakaları | En kötü 12 yanlış alarm ve 12 kaçırılan duman; kategoriler (alçak bulut, sis/pus, toz, güneş parlaması, uzak/küçük duman, gece) ve sayıları |

Figürler `outputs/figures/` altına, tek komutla yeniden üretilebilir biçimde yazılır.

### 6.8 Deney günlüğü ve tekrarlanabilirlik (#7, #31, #4)

- `docs/deneyler.md` (#7): her koşu için tarih, commit, komut, ayar, sonuç, kısa yorum.
  **Rapora ve slaytlara giren her sayı bu dosyadan gelir.**
- #31: `requirements.txt` sürümleri sabitlenir (Colab'den `pip freeze`), tohumlar `config.py`
  içinde tek yerde, temiz bir Colab oturumunda sıfırdan bir tur.
- #4: aday dosyaları paylaşılan bir Drive klasörüne konur; özellik yazanlar YOLO'yu
  kendileri eğitmeden gerçek adaylarla çalışır. Aday kapsama oranı yazdırılır.

### 6.9 Opsiyonel (M3 bitmeden başlanmaz)

| # | İş |
|---|---|
| 35 | Kural tabanlı baz çizgisi: "tamamen ufkun üstündeki adayları reddet". Makine öğrenmesinin basit kurala göre ne kattığını gösterir |
| 36 | Aday kırpıntılarında küçük CNN (MobileNetV3) ile karşılaştırma. En az bir gün ve GPU ister |
| 37 | Zamansal fark özelliği: aynı kameranın ardışık kareleri arasında kutu içi fark enerjisi |

## 7. Rapor ve sunum planı

Rapor yapısı şartnamede sabittir. Her bölümün kaynağı:

| Rapor bölümü | İçerik | Besleyen işler |
|---|---|---|
| Title Page | Proje adı, grup adı, isimler ve numaralar, COMP 4360, hoca, tarih | #1, #8 |
| Abstract (150–200 kelime) | Problem, yaklaşım, DIP ve AI yöntemleri, ana sonuç | #28 |
| Introduction | Problem, motivasyon, kapsam, katkılar | #17, #16 |
| 4.1 DIP Pipeline | Her işlem: ne yapar, neden seçildi, parametreler; özellik grupları tablosu; hat şeması | #24 ← #10–#14 |
| 4.2 AI/ML Component | YOLO11s ince ayarı ve kaybı (CIoU + BCE + DFL), LightGBM doğrulayıcı, metrikler | #25 |
| Experimental Setup | Donanım, kütüphaneler, ön işleme, kule bazlı bölme | #26 ← #15, #31 |
| 6.1 Quantitative | Ana tablo, ablasyon, karışıklık matrisleri, PR eğrisi | #27 ← #18–#21 |
| 6.2 Qualitative | DIP önce/sonra, tahmin görselleri, hata vakaları | #27 ← #14, #22, #23 |
| 6.3 Discussion | Yorum, güçlü ve zayıf yanlar, beklenmeyen bulgular | #27 |
| Conclusion & Future Work | Ne yapıldı, ne çalıştı, ne geliştirilebilir | #28 |
| References (APA) | Her figür, yöntem, makale ve veri seti atıflı | #16 |

Sunum (50 puan) akışı (#9, #29, #30, #33): problem → veri → hat şeması → DIP adımları
görsel olarak → sonuçlar → hata vakaları → sonuç. Slayttaki figürler ve sayılar rapordakiyle
aynıdır.

Raporda öne çıkarılacak özgün noktalar: kule bazlı sızıntısız bölme ve bunun neden gerektiği;
baz çizgisinin eşiği ayarlanmış YOLO olması; "ufkun altı / üstü" fikrinin ölçülebilir
özelliklere çevrilmesi; ablasyonla her DIP grubunun katkısı.

## 8. İş listesi

Durum ve sahiplik panodadır. Bu tablo yalnızca kapsamı ve sırayı gösterir. "Başlar" bir işe
ne zaman girilebileceğini söyler.

| # | Görev | Alan | Milestone | Başlar | Tasarım |
|---|---|---|---|---|---|
| 1 | Hoca onayı, sunum formatı, grup adı | yönetim | M1 | hemen | §2 |
| 2 | Ekip erişimi ve kurulum | yönetim | M1 | hemen | KURULUM.md |
| 3 | YOLO11s eğitimi | pipeline | M1 | hemen | §5.1, §10 |
| 4 | Aday üretimi ve paylaşım | pipeline | M1 | #3 bitince | §5.1, §6.8 |
| 5 | Temel hat uçtan uca | pipeline | M1 | #4 bitince | §3 |
| 6 | Özellik kodunu modüllere bölme | pipeline | M1 | hemen | §6.1 |
| 7 | Deney günlüğü | deney | M1 | hemen | §6.8 |
| 8 | Rapor iskeleti ve araç seçimi | rapor | M1 | hemen | §7 |
| 9 | Slayt iskeleti ve hikâye akışı | sunum | M1 | hemen | §7 |
| 10 | Gökyüzü segmentasyonu | özellik | M2 | #6 bitince | §6.2 |
| 11 | Ufuk çizgisi, zemine değme | özellik | M2 | #10 bitince | §6.3 |
| 12 | İletim haritası | özellik | M2 | #6 bitince | §6.4 |
| 13 | Histogram karşılaştırma özellikleri | özellik | M2 | #6 bitince | §6.5 |
| 14 | CLAHE ön işleme | özellik | M2 | #6 bitince | §6.6 |
| 15 | Veri seti istatistikleri ve örnek görseller | deney | M2 | hemen | §4 |
| 16 | Literatür ve kaynaklar (APA) | rapor | M2 | hemen | §7 |
| 17 | Introduction | rapor | M2 | hemen | §1, §7 |
| 18 | Karışıklık matrisi ve kaynak kırılımı | deney | M3 | #5 bitince | §6.7 |
| 19 | Ablasyon deneyleri | deney | M3 | M2 bitince | §6.7 |
| 20 | PR eğrisi ve çalışma noktası | deney | M3 | #19 bitince | §6.7 |
| 21 | Özellik önemi ve SHAP | deney | M3 | #19 bitince | §6.7 |
| 22 | Görselleştirme scripti | deney | M3 | #4 bitince | §6.7 |
| 23 | Hata vakaları analizi | deney | M3 | #20, #22 bitince | §6.7 |
| 24 | Methodology 4.1: DIP pipeline | rapor | M4 | #10–#14 ilerledikçe | §5.2, §6, §7 |
| 25 | Methodology 4.2: AI/ML | rapor | M4 | hemen | §5.1, §5.3, §7 |
| 26 | Experimental Setup | rapor | M4 | hemen | §4, §7 |
| 27 | Results ve Discussion | rapor | M4 | M3 bitince | §7 |
| 28 | Conclusion, Future Work, Abstract | rapor | M4 | #27 bitince | §7 |
| 29 | Slayt içerikleri | sunum | M4 | figürler geldikçe | §7 |
| 30 | Demo materyali | sunum | M4 | #22 bitince | §7 |
| 31 | Tekrarlanabilirlik | pipeline | M4 | hemen | §6.8 |
| 32 | Son okuma ve `report.pdf` | rapor | M5 | #24–#28 bitince | §2, §7 |
| 33 | Prova ve `presentation.pdf` | sunum | M5 | #29 bitince | §7 |
| 34 | Teslim paketi (zip) | yönetim | M5 | #32, #33 bitince | §2 |
| 35 | Kural tabanlı baz çizgisi | deney, opsiyonel | — | M3 bitince | §6.9 |
| 36 | Küçük CNN karşılaştırması | deney, opsiyonel | — | M3 bitince | §6.9 |
| 37 | Zamansal fark özelliği | özellik, opsiyonel | — | M3 bitince | §6.9 |

GitHub etiketleri: `alan:yonetim`, `alan:pipeline`, `alan:ozellik`, `alan:deney`, `alan:rapor`,
`alan:sunum`, `opsiyonel`.

Kod işleri: #3–#7, #10–#15, #18–#23, #31, #35–#37. Yazı ve sunum işleri: #8, #9, #16, #17,
#24–#30, #32, #33. Colab'deki eğitim ve tam veri üzerindeki koşuları insan çalıştırır.

## 9. Verilmiş kararlar ve gerekçeleri

Bu kararlar ekipçe konuşulmadan değiştirilmez.

| # | Karar | Gerekçe |
|---|---|---|
| K1 | İki aşama; YOLO aday eşiği 0.15 | Kaçırılan duman geri getirilemez, fazla aday elenebilir |
| K2 | YOLO, COCO ağırlığından (`yolo11s.pt`) başlar. Pyronear'ın yayımladığı duman modelleri kullanılmaz | O modeller Pyronear verisiyle eğitildi; test görsellerimizi görmüş olabilir |
| K3 | Dumansız görseller YOLO eğitimine girmez | YOLO bulutu da aday göstermeye devam etsin ki doğrulayıcının öğreneceği gerçek yanlış alarm olsun |
| K4 | Kule bazlı bölme; `manifest.csv` repo'da ve sabit | Aynı kulenin kareleri neredeyse aynıdır. İlk sürümde 7 kule iki tarafa düşmüş, Pyro-SDIS test görsellerinin %22'si eğitimde görülen kulelerden gelmişti (16.12.2026'da düzeltildi) |
| K5 | YOLO, doğrulayıcı ve test için üç ayrı taraf | Bölüm 4.2 |
| K6 | Eşleşme eşiği IoU 0.30 | Dumanın keskin kenarı yok; kutunun nereye çizildiği yüksek IoU'da keyfi |
| K7 | Baz çizgisi, eşiği `lgbm_train`'de ayarlanmış YOLO | İlk notebook doğrulayıcıyı ayarsız YOLO ile kıyaslıyordu; bu adil değil |
| K8 | Doğrulayıcı LightGBM; grup bazlı CV; `class_weight="balanced"` | Tablo verisinde güçlü ve hızlı, özellik önemi yorumlanabilir; yanlış alarmlar azınlıkta |
| K9 | Veri: Pyro-SDIS v2.0 ve FIgLib. Roboflow verisi bırakıldı | Bölüm 4.1 |
| K10 | FIgLib tutuşma sonrası kareler etiketsiz sayılır | Kutu yok; adayın duman mı yanlış alarm mı olduğu bilinemez |
| K11 | Rapora giren her sayı `docs/deneyler.md`'den gelir | Sayının hangi commit ve ayardan çıktığı izlenebilsin |
| K12 | Kod ve kod yorumları İngilizce; ekip belgeleri ve commit mesajları Türkçe | Rapor İngilizce, ekip Türkçe konuşuyor |
| K13 | Repo not verilene kadar private | Dersin intihal kuralı |

## 10. Açık kararlar

Karar verilene kadar "varsayılan" geçerlidir. Ajanlar bu maddelerde kendi başına seçim
yapmaz.

| # | Konu | Seçenekler | Varsayılan |
|---|---|---|---|
| A1 | YOLO giriş boyutu ve epoch | 640 / 25 epoch (şimdiki) ya da 1280 / ~40 epoch, batch 8. Kutuların %27'si görüntü alanının %0.05'inden küçük; 640'ta ~10 piksele iniyor. İlk koşuda recall 0.51'de kaldı ve eğitim bittiğinde hâlâ iyileşiyordu | 640 / 25 |
| A2 | FIgLib'in yeri | Şimdiki gibi `lgbm_train` + `test`, ya da yalnızca `test`. FIgLib eğitime yalnızca negatif veriyor ve görüntüleri ayırt edilebilir (damga, logo, balıkgözü); doğrulayıcı "FIgLib'e benziyorsa yanlış alarm" kestirmesini öğrenebilir | şimdiki |
| A3 | Görsellere gömülü kırmızı çerçeve | En az bir Pyro-SDIS dumansız görselinde piksellere çizilmiş kırmızı dikdörtgen var. Tarama sonucu bekleniyor. Yaygınsa: etkilenen görselleri çıkarmak ya da çizgiyi onarmak | dokunma |
| A4 | Rapor aracı | Overleaf, Google Docs ya da Word (#8) | — |
| A5 | Grup adı, sunum süresi ve formatı, hoca onayı | #1 | — |
| A6 | FIgLib'de tespit oranını tutuşmadan sonraki dakikaya göre raporlamak | Tutuşmadan sonraki ilk dakikalarda duman çoğu karede görünmüyor; tek bir oran yanıltıcı olur. #18'e eklenmesi önerisi | eklenmedi |

## 11. Bilinen sorunlar ve riskler

- **İlk YOLO koşusu geçersiz.** 16.12.2026'daki koşu sızıntılı bölmeyle yapıldı (640, 25
  epoch: P 0.69, R 0.51, mAP50 0.56, mAP50-95 0.25). Fikir verir, rapora girmez. Düzeltilmiş
  bölmeyle yeniden eğitilecek (#3).
- **Küçük dumanlar.** 12.137 kutunun 3.315'i görüntü alanının %0.05'inden küçük. Aşama 1
  recall'unu sınırlar (A1).
- **Etiket koordinatları.** 21 kutu görüntü sınırının dışına taşıyor. `load_gt_boxes`
  kırpmadığı için bu kutularda IoU biraz düşük çıkar; okurken kırpılmalı.
- **Kaynak kestirmesi.** FIgLib kareleri Pyro-SDIS'ten görsel olarak ayırt edilebilir (A2).
- **Veri dengesizliği.** Görsellerin %87'si 7 kulede (bölüm 4.2).
- **Küçük adaylar düşüyor.** 4 pikselden küçük adaylar özellik aşamasında tablodan çıkar ve
  bütün yöntemlerin değerlendirmesinden kaybolur. Sayısı raporlanmalı.
- **Takvim.** Yedi gün. M2'den sonra yeni özellik eklenmez; opsiyonel işlere M3 bitmeden
  başlanmaz. Sunum ve rapor notun %80'idir, iskeletleri M1'de başlar.

## 12. Ajanlar için çalışma kuralları

Bir ekip üyesi sana bu repo'da iş verdiyse:

1. **Okuma sırası.** Bu dosyada bölüm 1, 3, 9, 10 ve işinle ilgili bölüm (bölüm 8'deki
   "Tasarım" sütunu). Sonra [KURULUM.md](KURULUM.md) içinde "Yapılmayacaklar" ve "Ajanlar
   için notlar".
2. **Hangi iş.** İnsan sana bir issue numarası verir. Kendi başına iş seçme, kapsamı
   genişletme, issue durumunu değiştirme. Kapsam belirsizse sor.
3. **Dal.** `ozellik/<kısa-ad>` dalında çalış. İnsan açıkça istemedikçe **commit ve push
   yapma**; değişiklikleri bırak, insan inceleyip kendi atar.
4. **Dokunulmayacaklar.** `splits/manifest.csv`, `scripts/make_splits.py`, `.gitignore`,
   `notebooks/colab_runner.ipynb` ve `src/config.py`'deki bölüm 9 sabitleri izinsiz
   değişmez. Bölüm 10'daki açık kararlarda seçim yapma.
5. **Veri yok.** Veri seti ve model ağırlıkları repo'da değildir, büyük olasılıkla
   çalıştığın makinede de yoktur. Testleri sentetik görüntülerle yaz. Tam veri üzerindeki
   koşuları insan Colab'de yapar; ona çalıştıracağı komutu ve bakacağı çıktıyı söyle.
6. **Test.** `python -m pytest -q` geçmeli. Yeni davranış için test ekle. Mevcut
   özelliklerin değerlerini değiştiren bir değişiklik yapıyorsan önce söyle.
7. **Kod.** Kod ve yorumlar İngilizce. Sabitler adlandırılmış ve gerekçeli. Yeni bağımlılık
   eklemeden önce sor. Yollar yalnızca `config.py` üzerinden.
8. **Sayı uydurma.** Çalıştırmadığın bir deneyin sonucunu yazma. Rapora girecek sayılar
   yalnızca `docs/deneyler.md`'den alınır.
9. **Gizli bilgiler.** Token, API anahtarı ya da kişisel veri yazma, yazdırma, commit etme.
10. **Bitirirken.** Ne değişti, hangi testler eklendi, insanın Colab'de neyi çalıştırıp
    neye bakması gerektiğini ve bu dosyada güncellenmesi gereken yeri kısa bir özetle yaz.

Örnek istem:

```
DESIGN.md'yi (bölüm 12 ve 6.4) ve KURULUM.md'yi oku. Issue #12'yi (iletim haritası)
ozellik/iletim dalında yap: src/features/haze.py içine trans_mean, trans_std,
trans_diff_ring ekle, sentetik görüntüyle test yaz, python -m pytest -q geçsin.
Commit atma.
```
