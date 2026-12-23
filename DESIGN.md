# Duman mı Bulut mu: tasarım belgesi

Son güncelleme: 23.12.2026 · Teslim: 23.12.2026 Çarşamba 23:59 · Sunum: 24.12.2026 Perşembe (10–15 dk)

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

**Yaklaşım.** Üç adımlı bir hat:

1. **Aday üretimi (AI).** YOLO11s bilerek düşük bir eşikte çalışır ve "duman olabilir" dediği
   kutuları verir. Amaç dumanı kaçırmamaktır; fazla kutu sorun değildir.
2. **Tek fotoğraf (DIP + ML).** Her aday kutu için klasik görüntü işleme özellikleri çıkarılır,
   LightGBM bu özelliklerle "gerçek duman / yanlış alarm" kararı verir. Küçük bir CNN kutunun kırpıntısına
   bakar; YOLO'nun güveniyle birlikte ikinci görüş verir (K33, bölüm 5.7).
3. **Kamera hafızası.** Kule kamerası sabittir: yeni bir kutu, aynı yerin birkaç dakika önceki
   hâliyle karşılaştırılır. Hep orada duran tepe ya da pus alarm vermez, yeni çıkan duman verir
   (K28, bölüm 5.6). **Projenin ana farkı budur** (22.12.2026).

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
| `yolo_cnn` | YOLO + kırpıntı CNN'i, eşiği `yolo_tuned` ile aynı recall için `lgbm_train`'de seçilmiş (bölüm 5.7) |
| `memory_hold` | YOLO + kamera hafızası; yalnız FIgLib dizilerinde ölçülür (bölüm 5.6, K32) |

Doğrulayıcı YOLO'yu geçemezse bu da bir sonuçtur: sayılar olduğu gibi raporlanır, nedeni
ablasyon ve hata analiziyle açıklanır. Sonucu iyi göstermek için bölme, eşik ya da test seti
değiştirilmez.

**Kapsam dışı.** Alev tespiti, öğrenen video modeli (hafıza kuralı öğrenmesizdir, K28), gerçek
zamanlı çalışma, yeni veri etiketleme, piksel düzeyinde duman segmentasyonu.

## 2. Teslim, puanlama ve takvim

Şartname: dersin verdiği `COMP 4360 – Final Project.pdf` (repo'da değil). Özeti:

- Proje DIP ve AI/ML'i birlikte kullanmalı, tekrarlanabilir olmalı.
- Zip adı `FinalProject_<GrupAdı>.zip`. İçinde `src/` (bütün kaynak kod), `report.pdf`,
  `presentation.pdf`. **Sunumdan önce** yüklenir; geç teslim notlanmaz. Zip'teki `src/`
  klasörüne repo'nun tamamı konur (K18).
- Puanlama: sunum 50, rapor 30, özgünlük ve emek 20.
- Rapor en az 5 sayfa, yapısı sabit ([bölüm 7](#7-rapor-ve-sunum-planı)), kaynaklar APA.
- Hoca konuyu onayladı. Sunum 10–15 dakika. Rapor ve slaytlar İngilizce (K17). Grup adı
  henüz belirlenmedi (#1).

Şartnamenin istediği DIP başlıkları ve bizdeki karşılıkları:

| Şartname başlığı | Bizdeki karşılığı | Durum |
|---|---|---|
| Color space conversions | HSV ve LAB özellikleri | var |
| Spatial filtering | Sobel, Laplacian, Canny; dark channel'daki minimum filtre | var |
| Feature extraction | GLCM, entropi, FFT, geometri, çevre farkı | var |
| Segmentation | Eşiklemeyle gökyüzü maskesi | var (#10) |
| Morphological processing | Maske temizleme (açma, kapama); dark channel'da erozyon | var (#10) |
| Histogram operations | Kutu ile çevresi arasında histogram mesafeleri; Otsu eşiği; CLAHE | var (#13) |
| Intensity transformations | CLAHE (yalnız görselleştirme; özelliklere girmez) | var (#14) |

Takvim (20.12.2026'da yeniden yapıldı). İlk plandaki 17 ve 19 Aralık hedefleri ilerleme
olmadan geçti; iki iş günü kaldı. Panodaki milestone tarihleri 21.12.2026'da bu tabloya göre
güncellendi.

| Gün | Bitmiş olması gereken |
|---|---|
| 20 Ara Pazar gece | YOLO düzeltilmiş bölmeyle yeniden eğitildi, adaylar üretildi ve Drive'da paylaşıldı; işler bölüşüldü |
| 21 Ara Pazartesi | Yeni DIP özellikleri (#10–#14), temel hat ve deneyler (#5, #18–#22) çalıştı, sayılar `docs/deneyler.md`'de. Rapor iskeleti, Introduction, Methodology 4.2, Experimental Setup ve literatür yazıldı; slayt iskeleti hazır. **Bu günden sonra yeni özellik eklenmez** |
| 22 Ara Salı | Hata vakaları, Results, Discussion, Conclusion, Abstract ve slaytlar bitti; canlı demo (yetiştiyse) ve yedeği denendi; prova yapıldı; `report.pdf`, `presentation.pdf` hazır; zip yüklendi |
| 23 Ara Çarşamba | Son okuma, prova; zip 23:59'dan önce yüklenir |
| 24 Ara Perşembe | Sunum |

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
        │
        ▼
[Kamera hafızası] src/memory.py
   FIgLib dizilerindeki adaylar + önceki kareler ──► metrics/memory_table.csv, memory_ci.csv, memory_new_places.csv
```

Bütün çıktılar `SOC_OUTPUT_DIR` altındadır (Colab'de Drive, yerelde `outputs/`) ve git'e
girmez. Komut sırası:

```
python src/yolo_detector.py --train --epochs 50 --batch 16   # GPU, 2,5-3,5 saat; 6 GB bellekte --batch 6
python src/yolo_detector.py                                   # yalnız adaylar, eğitilmiş ağırlıkla (~5 dk)
python src/dip_features.py
python src/train_lgbm.py
python src/train_lgbm.py --no-yolo-conf
python src/evaluate.py
python src/crop_cnn.py --train                                # GPU, ~30 dk
python src/memory.py --collect && python src/memory.py
```

## 4. Veri

### 4.1 Kaynaklar

| Kaynak | İçerik | Bizdeki rolü |
|---|---|---|
| **Pyro-SDIS v2.0** (Pyronear, Hugging Face `pyronear/pyro-sdis`) | 12.378 görsel (incelenen örneklerde 1280×720). 10.744'ü dumanlı (12.137 YOLO kutusu). 1.634'ü dumansız: Pyronear sisteminin gerçek yanlış alarmları | YOLO eğitimi, doğrulayıcı eğitimi, test |
| **FIgLib** (HPWREN) | 200 yangın dizisinden örneklenmiş 3.914 kare, genişlik 1280'e küçültülmüş. Kutu yok; yalnızca "tutuşmadan önce / sonra" bilgisi var | Yalnız test (K15): dumansız karelerde yanlış alarm oranı, tutuşma sonrası karelerde görüntü düzeyinde tespit oranı |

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
| `test` | Pyro-SDIS | 2.475 | 1.974 | 8 kule |
| `test` | FIgLib | 3.914 | 1.957 | 33 site |

Kurallar:

- Pyro-SDIS **kule bazında** bölünür: bir kulenin bütün kameraları aynı tarafa gider. Kule
  anahtarı, kamera adından sondaki bütün sayılar atılarak ve kuruluş adı yok sayılarak
  bulunur (213 kamera kaydı → 26 kule).
- `yolo_val`, YOLO tarafındaki kulelerden (kule, gün) bazında ayrılır; erken durdurma içindir.
- FIgLib eğitime hiç girmez, tamamı `test`'tedir (K15). Testte Pyro-SDIS (aynı ülke, görülmemiş
  kuleler) ve FIgLib (başka ülke, başka kameralar) sonuçları ayrı raporlanır.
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
  `YOLO_IMG_SIZE = 1024`, `YOLO_CONF_THRESHOLD = 0.15`, `YOLO_IOU_NMS = 0.45`,
  `YOLO_PATIENCE = 0` (erken durdurma kapalı), `YOLO_INCLUDE_NEGATIVES = True`,
  `RANDOM_SEED = 42`.
- `generate_candidates(split)` her aday için bir satır yazar:
  `image_name, rel_path, label_rel_path, source, group, has_boxes, has_smoke, img_w, img_h,
  x1, y1, x2, y2, yolo_conf, max_gt_iou, target`. Kutu koordinatları piksel cinsindendir.
- Aday üretiminin sonunda **kapsama oranı** yazdırılır: gerçek kutuların yüzde kaçı en az bir
  adayla (IoU ≥ 0.30) yakalandı. Doğrulayıcı aday eleyebilir ama yeni kutu üretemez; bu oran
  son sistemin recall tavanıdır. Görüntü alanının %0.05'inden küçük kutular
  (`SMALL_BOX_AREA_FRAC`) için ayrıca yazdırılır; giriş boyutunun bedeli burada görünür (K14, K31).
- `{split}_meta.json`: `images`, `gt_boxes` (recall paydası), `covered`, `small`,
  `small_covered` ve hesabın ayarları.

### 5.2 Aşama 2a: `src/dip_features.py` (var, 28 özellik + `src/features/` modülleri = 38)

28 özellik bu dosyada, tek fonksiyondadır (`extract_roi_dip_features`). Yeni gruplar
`src/features/` altına ayrı dosyalar olarak eklenir; iskeleti kuruldu
([bölüm 6.1](#61-yeni-özelliklerin-yeri-6-kuruldu)).

| Grup | Özellikler | DIP işlemi |
|---|---|---|
| `color` (11) | `hsv_h_cos, hsv_h_sin, hsv_h_concentration, hsv_s_mean, hsv_s_std, hsv_v_mean, hsv_v_std, lab_l_mean, lab_a_mean, lab_b_mean, lab_b_std` | HSV ve LAB dönüşümü; ton dairesel olduğu için doygunluk ağırlıklı dairesel ortalama |
| `haze` (2, +3 `haze.py`'de) | `dark_channel_mean, dark_channel_std`; `trans_mean, trans_std, trans_diff_ring` | Dark Channel Prior: kanallar arası minimum, ardından 15×15 erozyon; iletim haritası (bölüm 6.4) |
| `edges` (5) | `sobel_mag_mean, sobel_mag_std, laplacian_var, canny_density, border_grad_ratio` | Sobel 3×3, Laplacian, Canny (50, 150) |
| `texture` (6) | `glcm_contrast, glcm_homogeneity, glcm_energy, glcm_correlation, shannon_entropy, fft_hf_ratio` | 64×64'e küçültme; 32 seviyeli GLCM; 2B FFT'de yüksek frekans payı |
| `geometry` (3) | `norm_yc, aspect_ratio, rel_area` | Kutunun konumu ve biçimi |
| `context` (1) | `surround_v_diff` | Kutu ile çevresindeki halkanın gri ortalama farkı |

4 pikselden dar ya da kısa kutular özellik çıkarımında düşer (`None`).

### 5.3 Aşama 2b: `src/train_lgbm.py` (var)

- Girdi: `lgbm_train_features.csv`, `target`'ı NaN olmayan satırlar.
- LightGBM ikili sınıflandırma: 150 ağaç, `learning_rate 0.04`, `num_leaves 15`,
  `max_depth 4`, `class_weight="balanced"`.
- 5 katlı `StratifiedGroupKFold`, gruplar `group` sütunudur (kule). Aynı
  kulenin adayları bir katın iki yanına düşmez.
- Karar eşiği, kat dışı (OOF) olasılıklarla `lgbm_train` üzerinde **kutu düzeyi F1**'i en
  yüksek yapan değerdir; `yolo_tuned` eşiği de aynı kuralla seçilir (K20). Kuralın uygulandığı
  tablo etiket dosyalarını okur; dosyalar eksikse komut hata verir (Data hücresi).
- Meta dosyasında: eşik ve kuralı, kat dışı AUC, `yolo_conf_auc` (YOLO güveninin tek başına
  AUC'si; doğrulayıcının geçmesi gereken sayı), eşikteki kutu düzeyi ve aday düzeyi
  precision/recall/F1.
- `--no-yolo-conf`: `yolo_conf` sütunu olmadan eğitir (etiket `dip_only`).
- `--drop-group G`, `--only-group G`, `--ablation`: ablasyon (#19, bölüm 6.7).
- **Ana doğrulayıcı** (K22): `--ablation` sonunda `with_conf` ve `drop_<grup>` modelleri
  arasından kat dışı kutu düzeyi F1'i en yüksek olan seçilir (eşitlikte AUC). Yalnızca
  `yolo_conf` içeren modeller adaydır; seçim `lgbm_train`'de yapılır, test'e bakılmaz.
- **Kademeli karar** (K23): ana doğrulayıcının üstüne "`yolo_conf ≥ t_conf` ya da
  `p ≥ t_prob` ise tut" kuralı. YOLO'nun emin olduğu kutu doğrulayıcıya sorulmadan geçer;
  doğrulayıcı yalnızca düşük güvenli adayları kurtarır. İki eşik aynı kat dışı olasılıklarla,
  kutu düzeyi F1'e göre birlikte aranır (`t_conf` 0.15–0.90, `t_prob` 0.00–0.98 ve "hiçbirini
  kurtarma" = 1.01). `t_prob = 1.01` çıkarsa doğrulayıcı hiçbir şey katmıyor demektir ve kural
  ayarlı YOLO'ya döner. Tutulan kutular eşleştirmede `yolo_conf` sırasıyla dizilir.
- **YOLO'nun recall'undaki eşik** (K27): ana doğrulayıcının, kat dışı kutu recall'u ayarlı YOLO'nun
  `lgbm_train`'deki recall'undan aşağı düşmeyen en yüksek eşiği. Bu kural YOLO'nun emin olduğu kutuyu
  da eleyebilir.
- Çıktı: `models/lgbm_{tag}.pkl`, `models/lgbm_{tag}_meta.json`,
  `metrics/feature_importance_{tag}.csv`; `--ablation` ile ayrıca `models/main_verifier.json`
  (ana modelin etiketi, kademeli kararın iki eşiği, YOLO'nun recall'undaki eşik ve kat dışı P/R/F1).

### 5.4 Değerlendirme: `src/evaluate.py` (var)

- **Kutu düzeyi** (kutulu ve dumansız görsellerde): TP, FP, FN, precision, recall, F1. Bir
  yöntemin tuttuğu kutular gerçek kutularla skor sırasına göre bire bir eşleştirilir
  (IoU ≥ 0.30).
- **Yanlış alarm oranı**: dumansız görsellerin yüzde kaçında en az bir kutu tutuldu. Kaynak
  başına ayrı (`false_alarm_rate_pyro_sdis`, `false_alarm_rate_figlib`).
- **Kutusuz duman karelerinde tespit oranı** (FIgLib tutuşma sonrası): en az bir kutu
  tutulan karelerin oranı.
- **Görüntü düzeyi karışıklık matrisi** (#18): her yöntem için Pyro-SDIS, FIgLib ve toplam;
  TP/FN/FP/TN ve görüntü düzeyi P/R/F1. Bir dumanlı görselde herhangi bir kutu tutulduysa
  tespit sayılır; bu yüzden kutu düzeyinden cömerttir. `yolo_tuned`, `verifier_main` ve
  `cascade` için figür.
- **Ana doğrulayıcı ve kademeli karar** (K22, K23): `main_verifier.json` varsa tabloya iki
  satır eklenir: `verifier_main` (ana model, kendi eşiğiyle) ve `cascade`. Dosyadaki eşik ya
  da F1 modelin meta dosyasıyla uyuşmuyorsa (model sonradan yeniden eğitilmiş) iki satır da
  atlanır ve konsola yazılır. `cascade` eşik taramasına girmez; iki eşiği zaten sabittir.
- **YOLO'nun recall'unda doğrulayıcı** (K27): `verifier_equal_recall` satırı; eşiği `lgbm_train`'den gelir.
- **Ufuk kuralı** (K25): `rule_horizon` satırı; taramada YOLO eşiği değişir, kural sabit kalır.
- **Eşik taraması** (`pr_sweep.csv`): 0.02'lik ızgara ve yöntemin kendi skorlarının %1'lik
  dilimleri; aynı recall'da karşılaştırma için sık olmalıdır.
- **FIgLib'de zamana göre alarm oranı** (#18, K21): tutuşmadan önceki kareler (hepsi yanlış
  alarm) ve tutuşmadan sonra (0, 5], (5, 10], (10, 20], (20, 40] dakikalık dilimler.
- **Aday kapsaması**: test kutularının adaylarda yakalanan payı (recall tavanı) ve Aşama 2'ye
  geçemeyen aday sayısı.
- Eşik taraması (`pr_sweep.csv`): her yöntem için 0.05 adımla.
- `yolo_tuned` eşiği `lgbm_train` adaylarında kutu düzeyi F1'e göre seçilir; test'e
  dokunulmaz.
- Çıktı: `metrics/comparison_table.csv`, `pr_sweep.csv`, `image_confusion.csv`,
  `figlib_detection_by_time.csv`, `ablation_table.csv`, `test_predictions.csv`,
  `evaluation_report.json` (`main_verifier` alanıyla); `figures/confusion_<yöntem>.png`. `models/` altındaki bütün
  `lgbm_*_meta.json` doğrulayıcıları kendiliğinden tabloya girer. Konsola temel dört yöntem
  ve ablasyon özeti yazılır; ablasyon modellerinin bütün satırları CSV'lerdedir.

### 5.5 Diğer

| Dosya | İş |
|---|---|
| `src/config.py` | Yollar (`SOC_DATA_DIR`, `SOC_OUTPUT_DIR`) ve sabitler. Sabitler yalnızca burada |
| `src/boxes.py` | IoU, YOLO etiket dosyası okuma |
| `src/features/common.py` | Özellik modüllerinin ortak yardımcıları (bölüm 6.1) |
| `scripts/feature_check.py` | Bir özellik modülünün gerçek görsellerde görsel kontrolü (bölüm 6.1) |
| `scripts/data_stats.py` | Bölme tablosu, duman kutularının boyutu ve görüntüdeki yüksekliği (`figures/data_overview.png`, #15) |
| `docs/deneyler.md` | Deney günlüğü; rapordaki her sayının kaynağı (bölüm 6.8) |
| `scripts/download_*.py` | Veri indirme. Colab'de bir kez; arşiv Drive'da |
| `scripts/make_splits.py` | Bölme üretimi. **Çalıştırılmaz** (bölüm 4.2) |
| `notebooks/colab_runner.ipynb` | Colab'de adımları sırayla çalıştırır |
| `tests/` | Sentetik görüntülerle birim testleri. Veri seti gerekmez |

### 5.6 Kamera hafızası: `src/memory.py` ve `src/motion.py` (var, #37)

YOLO her kareye tek başına bakar; dumana benzeyen sabit bir tepe her karede yeniden alarm verir.
Kural (K28), her aday kutu (güven ≥ 0.15) için:

| Adım | Tanım |
|---|---|
| hafıza | aynı kameranın önceki 3 karesinde (yaklaşık 12 dakika) kutuyla örtüşen adayların en yüksek güveni; yoksa 0 |
| yenilik | güven − hafıza |
| başlama | yenilik ≥ eşik ise alarm başlar |
| sürdürme | YOLO aynı yerde bir şey görmeye devam ettikçe alarm açık kalır; büyüyen duman kendi hafızasıyla susturulmaz |

**Son sistem sade kuraldır (K32).** Aşağıdaki iki ekleme ilk YOLO'yla kazandırmıştı, 1024 piksellik YOLO'yla ek
kazanç vermedi; tabloda ayrı satır olarak durur. Fark görüntüsü demoda ve raporda kararı açıklamak için kullanılır.

**İki ekleme (K29):**

| Ekleme | Tanım |
|---|---|
| zayıf kutular | 0.15 altındaki kutular alarm başlatamaz; ama 0.05'ten itibaren hafızaya girer, 0.10'dan itibaren süren alarmı açık tutar |
| piksel değişimi | alarm başlaması için kutunun içi, önceki karelere göre çevresinden en az 1.2 kat fazla değişmiş olmalı. Adımlar: faz korelasyonuyla kare hizalama, kutunun üç katı genişlikte kırpma, çevreye göre ışık eşitleme, kare çıkarma, iç/çevre oranı |

`python src/memory.py --collect` bu iki veriyi üretir (YOLO model başına bir kez, görüntüler gerekir) ve
`features/figlib_memory.csv`'ye yazar. `python src/memory.py` ayar, tablo ve figürleri yapar.

- Her dizinin ilk 3 karesi yalnızca hafızayı doldurur; bütün yöntemlerin ölçümünden çıkarılır.
- **Yalnız FIgLib'de ölçülür.** Gerçek zaman dizisi yalnız orada var; Pyro-SDIS'in dumansız
  görüntüleri tek kare. Hafıza boşken kural YOLO'nun kendisidir, bu yüzden Pyro sonuçları değişmez.
- **Eşik seçimi:** 33 site ada göre sıralanır ve birer atlayarak ikiye ayrılır (17 ayar, 16 sınama).
  Sonuç sınama yarısından okunur. İki ayar raporlanır: `as_yolo` (yanlış alarm veren dizi payı ayarlı
  YOLO'yu geçmeyen en düşük eşik) ve `budget` (bu pay en çok %10; YOLO da kendi eşiğini aynı bütçeyle
  alır). Ana karşılaştırma `budget`tır: yöntemler aynı sayıda yanlış alarmda kıyaslanır. `splits/manifest.csv` değişmez.
- **Ölçüler:** tutuşmadan önce alarm veren kare ve dizi payı; tutuşmadan sonra alarm veren kare payı;
  ilk alarmı 5, 10, 20 ve 40 dakika içinde gelen yangın payı. Aralıklar siteler çekilerek (K26).
- FIgLib'de kutu yok: tutuşmadan sonra sabit bir tepeye verilen alarm da "tespit" sayılır. Bunun etkisi
  sıkı sayımla ölçülür (`memory_new_places.csv`): yalnızca YOLO'nun tutuşmadan önce hiç aday vermediği
  yerlerdeki alarmlar sayılır. Bütün yöntemler aynı biçimde sayılır; bu da dumanı gösterdiğinin kanıtı değildir.
- `yolo_hold` satırı yalnızca sürdürmenin, `memory` yalnızca hafızanın, `memory_weak` zayıf kutuların etkisini
  gösterir; son sistem `memory_hold`'dur (K32).
- Figürler: `memory_curve.png` (yakalanan yangın ve yanlış alarm), `memory_timeline.png` (107 yangının
  hepsi, dakika dakika).

### 5.7 Kırpıntı CNN'i: `src/crop_cnn.py` (var, #36, K33)

ConvNeXt-Tiny (ImageNet ağırlığı) her aday kutuya iki kez bakar: yakından (uzun kenarın 1.6 katı) ve çevresiyle
(4 katı), ikisi de 224×224. İki görünümün özellikleri birleştirilir, tek katman olasılık verir. Eğitim
`lgbm_train` kuleleriyle 5 kat, 4 epoch; gerçek dumana kısmen değen yanlış kutular eğitime girmez. Son puan, YOLO
güveni ile CNN olasılığının logit'leri üzerinde bir lojistik regresyondur. `--train` beş ağı
`models/crop_cnn_<k>.pt`, kuralı `models/crop_cnn.json` olarak yazar; demo ikisini de okur. Test ölçümü:
`metrics/crop_cnn_ci.csv`.

## 6. Planlanan işler: teknik tasarım

### 6.1 Yeni özelliklerin yeri (#6, kuruldu)

Takvim kısaldığı için mevcut 28 özellik yeniden düzenlenmedi: `src/dip_features.py`'de olduğu
gibi durur ve değerleri değişmedi (iskelet kurulurken 200 rastgele kutuda eski kodla birebir
aynı çıktı doğrulandı). Yeni özellik grupları ayrı dosyalara yazılır. İskelet 21.12.2026'da
kuruldu; yeni bir grup eklemek için **yalnızca yeni dosya eklenir**, başka dosyaya dokunulmaz.

```
src/dip_features.py   mevcut 28 özellik + src/features altındaki modülleri kendiliğinden yükler;
                      FEATURE_GROUPS, FEATURE_NAMES
src/features/
  common.py           ortak yardımcılar: dark_channel, ring_window, cached        (var)
  sky.py              grup "sky"        gökyüzü maskesi ve 2 özellik      #10
  horizon.py          grup "horizon"    sky.py'nin maskesinden ufuk        #11
  haze.py             grup "haze"       iletim haritası, trans_*           #12
  histogram.py        grup "histogram"  histogram mesafeleri               #13
src/preprocess.py     apply_clahe()                                        #14
scripts/feature_check.py   bir modülün haritasını gerçek görsellerin üstüne çizer   (var)
```

Yükleme: `dip_features.py`, `EXTRA_MODULE_NAMES = ("sky", "horizon", "haze", "histogram")`
listesindeki adlardan dosyası **var olanları** bu sırayla içe aktarır (sıra sabit: `horizon`,
`sky`'ın önbelleğe koyduğu maskeyi okur). Dosya yoksa atlanır; sözleşmeye uymayan modül
içe aktarılırken açık bir hata verir.

Her yeni modülün sözleşmesi:

```python
GROUP = "sky"                            # ablasyon grubu
NAMES = ["sky_fraction", "sky_fraction_ring"]   # sabit sıra

def extract(img_bgr, box, cache):
    """img_bgr: tam BGR görüntü (uint8). box: (x1, y1, x2, y2), görüntüye kırpılmış tam sayı
    piksel. cache: aynı görüntünün bütün adaylarına verilen dict.
    Tam olarak NAMES'teki anahtarları float değerlerle döndürür."""

def debug_image(img_bgr, boxes):
    """Modülün haritasını (maske, ufuk çizgisi...) görüntünün üstüne çizip BGR görüntü döndürür.
    scripts/feature_check.py bunu çağırır."""
```

`FEATURE_GROUPS` (`dip_features.py`): grup adı → özellik adları. Mevcut 28 özellik:
`color` 11, `haze` 2, `edges` 5, `texture` 6, `geometry` 3, `context` 1 (bölüm 5.2).
Yeni modüllerin özellikleri kendi `GROUP`'una eklenir (`trans_*` → `haze`). `FEATURE_NAMES`,
mevcut 28'in ardına modüllerin `NAMES`'ini yükleme sırasıyla ekler. Ablasyon `FEATURE_GROUPS`'u
kullanır (#19).

Kurallar:

- `src/features/` altındaki modüller `dip_features`'i **içe aktarmaz** (döngüsel import olur).
  Ortak her şey `features/common.py`'de durur: `ring_window(img_shape, box)` kutunun
  çevresindeki halkayı verir (`surround_v_diff` ile aynı tanım), `cached(cache, key, fn)` bir
  haritayı görüntü başına bir kez hesaplatır.
- Tam görüntü işlemleri (gökyüzü maskesi, ufuk, iletim haritası) `cache` içinde tutulur;
  `build_feature_table` her yeni görüntüde yeni bir `cache` açar.
- Tanımsız değer `np.nan` olarak döner (örnek: ufuk bulunamadı). LightGBM eksik değeri kendisi
  işler; 0 uydurulmaz.
- 4 pikselden küçük kutuda satır bugünkü gibi düşer (`None`).
- Parametreler modülün başında adlandırılmış sabittir ve yanında gerekçesi yazar. Rapor 4.1
  her işlem için "neden bu parametre" sorusunu soruyor.
- `extract_roi_dip_features(img, box)` eski çağrı biçimiyle çalışmaya devam eder; `cache`
  isteğe bağlı üçüncü parametredir.

Görsel kontrol (Colab'de, veri gerekir):
`python scripts/feature_check.py --module sky --n 20` komutu `lgbm_train`'den her seferinde
aynı 12 dumanlı ve 8 dumansız görseli seçer, modülün `debug_image` çıktısını
`outputs/figures/check_sky/` altına yazar.

Yeni bir özellik birleştiğinde `FEATURE_NAMES` değişir. Özellik tabloları yeniden üretilir
(`python src/dip_features.py`) ve doğrulayıcılar yeniden eğitilir; eski `.pkl` dosyaları
geçersizdir.

Her yeni özellik için ortak "bitti" şartı: modül `src/features/` altında; sentetik görüntüyle
birim testi var; `feature_check.py` ile gerçek görsellerde görsel kontrol yapıldı; özellik
tablosunda değerler doluyor.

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

Durum: kod var (#40; 22.12.2026'da düzeltildi, K24).

- Her sütunda gökyüzü maskesinin **en alttaki** pikseli ufku verir (alttan tarama; yukarıdan
  tarama bulut ve yazı deliklerinde takılıyordu). Çizgi, pikseller Otsu eşiğinin parlak
  tarafında kaldıkça aşağı devam eder; ufka yakın dokulu bulutlar böyle geçilir. Medyan
  filtreyle yumuşatılır. Profil görüntü başına bir kez hesaplanır ve `cache`'te saklanır.
- 27 elle işaretlenmiş karede ortanca hata görüntü yüksekliğinin yaklaşık %1'i; ayrıntı ve
  sınırlar [docs/kaynak-notlari.md](docs/kaynak-notlari.md) bölüm 1'de.
- Özellikler: `bottom_to_horizon` (kutunun alt kenarı ile o sütunlardaki ufuk arasındaki
  fark, görüntü yüksekliğine bölünmüş; pozitif = ufkun altına iniyor), `touches_ground`
  (0/1; kutunun altı ufkun en fazla %1 üstünde bitiyorsa da 1), `above_horizon_ratio` (kutunun ufkun üstünde kalan oranı).
- Görsel kontrol: ufuk çizgisi çizilmiş 20 örnek.

Sınır: vadide araziye değen alçak bulut (örnek: `brison-127_2024-06-25`) bu özelliklerle tek
başına ayrılmaz. Diğer gruplarla birlikte çalışması beklenir.

### 6.4 İletim haritası: `haze.py` (#12)

Durum: kod var (22.12.2026). 21 Aralık'tan sonra özellik eklenmeyecekti; bu grup baştan planlıydı ve
son koşudan önce Arhan'ın kararıyla eklendi. Özellikler mevcut `haze` grubuna girer (2 + 3).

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
kadar farklı? Durum: kod var (22.12.2026).

- Kutu ve çevre halkası için H-S histogramı ve gri histogram (`cv2.calcHist`, halka için
  maske ile), normalize edilmiş.
- `cv2.compareHist`: `hist_bhatta_hs` (Bhattacharyya, 0–1), `hist_chi2_gray` (simetrik ki-kare,
  `HISTCMP_CHISQR_ALT`, 0–4). H-S 30×32, gri 32 kutu.
- Birim test: aynı bölge için mesafe ≈ 0, farklı renkte bölge için belirgin biçimde büyük.

### 6.6 CLAHE ön işleme: `src/preprocess.py` (#14)

Şartnamedeki *intensity transformations* başlığını karşılar; pus ve düşük kontrasta karşıdır.

- `apply_clahe(bgr)`: LAB'ın L kanalına CLAHE; `clipLimit` ve `tileGridSize` gerekçeli.
- `python src/dip_features.py --clahe`: özellikler CLAHE uygulanmış görüntüden çıkarılır ve
  `features/{split}_features_clahe.csv` olarak yazılır. Bayraksız çıktı değişmez.
- Doğrulayıcının meta dosyasına hangi özellik dosyasıyla eğitildiği yazılır; `evaluate.py`
  her doğrulayıcıyı kendi varyantının test özellikleriyle çalıştırır.
- Önce/sonra figürü (rapor 6.2 "before/after DIP" istiyor).

Durum (22.12.2026): `apply_clahe` yazıldı (L kanalı, `clipLimit 2.0`, 8×8 karo) ve DIP
panelinde (#22) kullanılıyor. `--clahe` özellik varyantı yapılmadı.

### 6.7 Deneyler ve figürler (#18–#23)

| # | İş | Tasarım |
|---|---|---|
| 18 | Karışıklık matrisi ve kaynak kırılımı (kod var) | `evaluate.py`: görüntü düzeyinde karışıklık matrisi (dumanlı/dumansız × alarm var/yok) ve görüntü düzeyi P/R/F1, Pyro-SDIS, FIgLib ve toplam; FIgLib'de zamana göre alarm oranı; aday kapsaması (bölüm 5.4) |
| 19 | Ablasyon (kod var) | `train_lgbm.py --ablation`: `with_conf`, `dip_only` ve her grup için `drop_<grup>` (YOLO güveni + o grup hariç her şey) ile `only_<grup>` (yalnız o grup, YOLO güveni yok). Tek tek: `--drop-group`, `--only-group`. Özellikler bir kez hesaplanır, yalnızca LightGBM yeniden eğitilir. `evaluate.py` `metrics/ablation_table.csv`'yi yazar: F1, recall, iki kaynakta yanlış alarm oranı ve `with_conf`'a göre fark. CLAHE açık/kapalı karşılaştırması #14'ün işidir |
| 20 | PR eğrisi ve çalışma noktası (kod var) | `src/plots.py`: `pr_curve.png`, `far_vs_recall.png` (YOLO, ana doğrulayıcı, yalnız DIP, ufuk kuralı; kademeli karar tek nokta), `operating_points.csv`. Hedef recall'lar 0.40, 0.50, 0.60 (kapsama 0.634 tavan olduğu için 0.90 seçilemez) ve kademeli kararın recall'u. Eğri kuralları: docs/kaynak-notlari.md bölüm 3 |
| 21 | Özellik önemi ve SHAP (kod var) | `src/plots.py`: gain (ilk 15), ortalama mutlak SHAP (özellik ve grup), `shap_mean_abs_<etiket>.csv` (yön sütunuyla). Ana doğrulayıcı, `with_conf` ve `dip_only` için; ek kütüphane yok (`pred_contrib=True`) |
| 22 | Görselleştirme (kod var) | `src/visualize.py`. `--predictions N`: test'ten N sahne; solda ayarlı YOLO (mavi), sağda YOLO + doğrulayıcı (kabul yeşil, ret kırmızı), gerçek kutu sarı. Sahneler dört kümeden seçilir: elenen yanlış alarm, kabul edilen duman, elenen duman, geçen yanlış alarm. `--dip-panel-auto N` ya da `--dip-panel <yol> --box x1 y1 x2 y2`: bir adayın DIP adımları (girdi, kırpıntı, HSV doygunluk, Sobel, dark channel, CLAHE; `haze.py`, `sky.py`, `horizon.py`, `histogram.py` varsa iletim haritası, gökyüzü maskesi ve ufuk, kutu ile halkanın gri histogramı). Doğrulayıcı `main_verifier.json`'daki ana model ve kademeli karardır; dosya yoksa `with_conf`. `predict_image` tek görselde bütün akışı çalıştırır, demo (#30) bunu kullanır |
| 23 | Hata vakaları (kod var) | `src/failures.py`: son kararın (kademeli) hataları. 12 yanlış alarm, 6 reddedilen, 6 YOLO'nun hiç önermediği duman; görüntü başına bir, kule başına en fazla iki örnek. `failure_summary.json` bütün test için hataların kaynağını sayar: kaçan duman aşama 1'den mi 2'den mi; yanlış kutu dumansız görüntüde mi, dumanın üstünde gevşek mi (0 < IoU < 0.30), ikinci kutu mu. Kategoriler `failure_cases.csv`'ye elle yazılır, yeniden koşuda korunur |

Figürler `outputs/figures/` altına, tek komutla yeniden üretilebilir biçimde yazılır.

### 6.8 Deney günlüğü ve tekrarlanabilirlik (#7, #31, #4)

- `docs/deneyler.md` (#7, var): her koşu için tarih, commit, komut, ayar, sonuç, kısa yorum.
  **Rapora ve slaytlara giren her sayı bu dosyadan gelir.** Uzun çıktılar `docs/loglar/`
  altına metin dosyası olarak konur ve kayıttan bağlanır.
- #31: `requirements.txt` sürümleri sabitlenir (Colab'den `pip freeze`), tohumlar `config.py`
  içinde tek yerde, temiz bir Colab oturumunda sıfırdan bir tur.
- #4: YOLO modeli, aday dosyaları ve veri arşivi Arhan'ın Drive'ındaki ortak klasördedir
  (link ve kullanımı: KURULUM.md 2.5). Özellik yazanlar YOLO'yu kendileri eğitmeden aynı
  model, aynı adaylar ve aynı görüntülerle çalışır. Aday kapsama oranı yazdırılır.

### 6.9 Canlı demo, opsiyonel işler ve kesilenler

| # | İş | Durum |
|---|---|---|
| 35 | Kural tabanlı baz çizgisi: "tamamen ufkun üstündeki adayları reddet". Makine öğrenmesinin basit kurala göre ne kattığını gösterir | Yalnızca 21 Ara akşamı vakit kalırsa |
| 36 | Aday kırpıntılarında küçük CNN; DIP özellikleriyle birlikte ve tek başına | Yeniden açıldı (22.12.2026): önce `lgbm_train`'de ölçülür, kazancı varsa girer |
| 37 | Kamera hafızası: aynı kameranın önceki kareleriyle karşılaştırma | Yeniden açıldı ve yazıldı (22.12.2026): bölüm 5.6, K28 |

**Canlı demo (#30) kapsamdadır ve önemlidir; yetiştiği sürece yapılır** (20.12.2026 kararı).
Sunumda seçilmiş 3–4 sahnede sistem canlı çalıştırılır: YOLO'nun adayları ve doğrulayıcının
her aday için kabul/ret kararı gösterilir. Aynı sahnelerin hazır görselleri (ya da kısa bir
video) yedek olarak slaytlarda durur; demo sunum anında takılırsa ya da yetişmezse sunum
yedekle devam eder. Demo, sunum bilgisayarında internetsiz çalışan bir pencere
uygulamasıdır (K19): kullanıcı bir fotoğraf seçer, uygulama adayları ve her birinin
"duman / yanlış alarm" kararını olasılığıyla gösterir. Bir kutuya ya da tablodaki satırına
tıklanınca "neden?" penceresi açılır: o kutunun DIP adımları ve kararı en çok iten özellikler
(SHAP). Karar `visualize.predict_image`
ile verilir, yani rapordaki figürlerle aynı koddur.

Durum (22.12.2026): kod var (`src/demo.py`, `tests/test_demo.py`). Sunum bilgisayarında
gerekenler: Python, `pip install -r requirements.txt` (YOLO CPU'da da çalışır), Drive'dan
`outputs/models/` (`yolo_best.pt`, `main_verifier.json`, ana modelin `lgbm_*.pkl` ve
`_meta.json` dosyaları), isteğe bağlı `outputs/metrics/evaluation_report.json` ("YOLO alone"
görünümü için ayarlı eşik) ve `outputs/demo/` altına sahneler. `python src/demo.py --check`
eksik dosyaları listeler. Kullanım: ok tuşları sahneler arasında gezer, boşluk tuşu "YOLO alone"
ile "YOLO + verifier" arasında geçer, `o` ya da düğme ile başka bir fotoğraf açılır.

**Dizi modu** (`python src/demo.py --sequence <klasör>`, 22.12.2026): bir FIgLib yangınını kare kare oynatır,
solda yalnız YOLO, sağda bizim sistem (bölüm 5.6). Kutular ve kararlar `memory.py`'deki aynı fonksiyonlardan
gelir, eşikler `outputs/metrics/memory.json`'dan okunur; YOLO bu modda hep işlemcide çalışır. Tuşlar: boşluk
oynatır, oklar tek kare gider, `T` YOLO'nun eşiğini değiştirir (ayarlı / aynı yanlış alarm bütçesi), `D` bir
kutunun piksel değişimini gösterir. Alarm vermeyen kutunun yanında nedeni yazar: `seen before` (yenilik eşiğin
altında), `no pixel change`, `too weak` (orada bir şey yoktu ama güven düşük). Gerekenler: `yolo_best.pt`,
`outputs/metrics/memory.json` ve `outputs/demo/sequences/<dizi>`; `--check` son ikisini denetlemez. Tutuşmadan
sonra sabit bir nesneye verilen alarm da "ilk alarm" sayılır; sunumda söylenmeli.

**Sunumda kullanılan demo: tarayıcıdaki uygulama** (`python src/web_demo.py`, K30, 22.12.2026). İnternetsiz
çalışır, yalnızca bu bilgisayara açıktır (`127.0.0.1`). Üç bölümü vardır:

- **Watch room:** paketteki kameralar aynı anda oynar. Yandaki tablo üç yöntemin (YOLO, sıkı eşikli YOLO, bizim
  sistem) o ana kadarki yanlış alarmlarını ve bulduğu yangınları gösterir; satıra tıklayınca ekran o yönteme geçer.
  Kayıtlar farklı günlerdendir, yangının başladığı dakikaya göre hizalanmıştır.
- **One fire:** tek kamera kare kare; kutunun şimdiki ve bir önceki hâli, fark görüntüsü ve kararın nedeni.
- **Check a photo:** yüklenen fotoğraf canlı işlenir (`predict_image`); cevap, onu iten özellikler ve DIP adımları.

İlk iki bölüm sunum anında hiçbir şey hesaplamaz: yangınlar önceden **paket** hâline getirilir
(`--build <ad> <dizi klasörleri> --title "..."` → `outputs/demo/packages/<ad>/`). Paketteki kutular ve kararlar
`memory.py`'den gelir; YOLO ya da `memory.json` değişince paketler yeniden kurulmalıdır. Yangınlar elle seçilir ve
sonuç diye sunulmaz; sonuç, ayrılmış 107 yangının tablosudur. "Fires found" sayımında, yangından önce de yanlış alarm
verilen yerdeki alarm bulunmuş sayılmaz (üç yöntem için de); rapordaki tablo ise tutuşmadan sonraki her alarmı
sayar, iki sayı bu yüzden farklı çıkabilir. Açılıştaki soru `outputs/demo/quiz/quiz.json`'dan, örnek fotoğraflar
`outputs/demo/photos/`'tan okunur. tkinter penceresi (`src/demo.py`) yedektir.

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

Sunum (50 puan, 10–15 dk) akışı (#9, #29, #30, #33): problem → veri → hat şeması → DIP
adımları görsel olarak → sonuçlar → canlı demo (§6.9) → hata vakaları → sonuç. Slayttaki
figürler ve sayılar rapordakiyle aynıdır.

Raporda öne çıkarılacak özgün noktalar: kule bazlı sızıntısız bölme ve bunun neden gerektiği;
baz çizgisinin eşiği ayarlanmış YOLO olması; "ufkun altı / üstü" fikrinin ölçülebilir
özelliklere çevrilmesi; ablasyonla her DIP grubunun katkısı.

## 8. İş listesi

Durum ve sahiplik panodadır. Bu tablo yalnızca kapsamı ve sırayı gösterir. "Başlar" bir işe
ne zaman girilebileceğini söyler. "Milestone" panodaki gruplamadır; günler için bölüm 2'deki
takvime bakın.

| # | Görev | Alan | Milestone | Başlar | Tasarım |
|---|---|---|---|---|---|
| 1 | Hoca onayı, sunum formatı, grup adı | yönetim | M1 | hemen | §2 |
| 2 | Ekip erişimi ve kurulum | yönetim | M1 | hemen | KURULUM.md |
| 3 | YOLO11s eğitimi | pipeline | M1 | hemen | §5.1, K14 |
| 4 | Aday üretimi ve paylaşım | pipeline | M1 | #3 bitince | §5.1, §6.8 |
| 5 | Temel hat uçtan uca | pipeline | M1 | #4 bitince | §3 |
| 6 | Yeni özelliklerin yeri (sadeleştirilmiş) | pipeline | M1 | hemen | §6.1 |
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
| 30 | Canlı demo (yetiştiği sürece) ve yedek örnek sahneler | sunum | M4 | #22 bitince | §6.9, §7 |
| 31 | Tekrarlanabilirlik | pipeline | M4 | hemen | §6.8 |
| 32 | Son okuma ve `report.pdf` | rapor | M5 | #24–#28 bitince | §2, §7 |
| 33 | Prova ve `presentation.pdf` | sunum | M5 | #29 bitince | §7 |
| 34 | Teslim paketi (zip) | yönetim | M5 | #32, #33 bitince | §2 |
| 35 | Kural tabanlı baz çizgisi | deney, opsiyonel | — | vakit kalırsa | §6.9 |
| 36 | Küçük CNN doğrulayıcı (yeniden açıldı) | deney | M3 | #37 bitince | §6.9 |
| 37 | Kamera hafızası (yeniden açıldı) | deney | M3 | #20 bitince | §5.6, K28 |

GitHub etiketleri: `alan:yonetim`, `alan:pipeline`, `alan:ozellik`, `alan:deney`, `alan:rapor`,
`alan:sunum`, `opsiyonel`.

Kod işleri: #3–#7, #10–#15, #18–#23, #31, #35. Yazı ve sunum işleri: #8, #9, #16, #17,
#24–#30, #32, #33. Colab'deki eğitim ve tam veri üzerindeki koşuları insan çalıştırır.

## 9. Verilmiş kararlar ve gerekçeleri

Bu kararlar ekipçe konuşulmadan değiştirilmez.

| # | Karar | Gerekçe |
|---|---|---|
| K1 | İki aşama; YOLO aday eşiği 0.15 | Kaçırılan duman geri getirilemez, fazla aday elenebilir |
| K2 | YOLO, COCO ağırlığından (`yolo11s.pt`) başlar. Pyronear'ın yayımladığı duman modelleri kullanılmaz | O modeller Pyronear verisiyle eğitildi; test görsellerimizi görmüş olabilir |
| K3 | Dumansız görseller YOLO eğitimine girmez (K31 ile değişti) | YOLO bulutu da aday göstermeye devam etsin ki doğrulayıcının öğreneceği gerçek yanlış alarm olsun |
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
| K14 | YOLO giriş boyutu 640, 25 epoch, erken durdurma kapalı (20.12.2026; boyut ve epoch K31 ile değişti) | 1280 yaklaşık 2 saat sürer ve Colab'de kopma riski taşır; takvim izin vermiyor. Bedeli küçük ve uzak dumanlarda düşük recall; kapsama oranında küçük kutular ayrı raporlanır (bölüm 5.1). Erken durdurma (patience 7) 20.12.2026 koşusunu küçük ve gürültülü doğrulama seti yüzünden 13. epoch'ta kesti; mozaiğin kapandığı son 10 epoch'a hiç gelinmedi |
| K15 | FIgLib'in tamamı test'te (20.12.2026) | Eğitime yalnızca dumansız kare katabiliyordu ve kareleri kolay ayırt ediliyor (zaman damgası, logo, balıkgözü köşeler); doğrulayıcı "FIgLib'e benziyorsa yanlış alarm" kestirmesini öğrenebilirdi. Test'te başka ülkedeki kameralarla temiz bir genelleme ölçüsü olur |
| K16 | Piksellere gömülü kırmızı çerçeveli görseller olduğu gibi kalır | 26 Pyro-SDIS görselinde var; hepsi YOLO tarafının dumansız görselleri ve K3 yüzünden hiçbir aşama okumuyor. `YOLO_INCLUDE_NEGATIVES` açılırsa önce bunlar çıkarılmalı |
| K17 | Rapor ve slaytlar İngilizce (21.12.2026) | Şartname İngilizce ve rapor başlıklarını İngilizce veriyor |
| K18 | Teslim zip'indeki `src/` klasörüne repo'nun git'te izlenen bütün dosyaları konur (`git archive`); veri, çıktılar ve model ağırlıkları girmez (21.12.2026) | Şartname "bütün kaynak kod `src/` içinde" diyor; kod `scripts/`, `splits/` ve `tests/` olmadan çalıştırılamaz ve tekrarlanamaz (#34) |
| K19 | Canlı demo, sunum bilgisayarında internetsiz çalışan bir pencere uygulamasıdır: `src/demo.py`, tkinter (21.12.2026; 22.12.2026'da komut satırından pencereye çevrildi) | Sunum anında Colab oturumu ya da internet koparsa demo durur; yerel uygulama bu riski taşımaz. tkinter Python ile gelir, yeni bağımlılık gerekmez. Model dosyaları ve örnek sahneler sunumdan önce bilgisayara indirilir (#30) |
| K20 | Doğrulayıcının eşiği `yolo_tuned` ile aynı kuralla seçilir: `lgbm_train`'de kutu düzeyi F1, kat dışı olasılıklarla (21.12.2026) | Önceki kural aday düzeyi F1'di. Adayların yaklaşık %70'i gerçek duman olduğu için "hepsini tut" tek başına F1 0.83 veriyordu; 21.12 koşusunda iki doğrulayıcının eşiği de aralığın en altına (0.05) düştü ve neredeyse hiçbir aday elenmedi. Aynı dumana düşen ikinci kutu aday düzeyinde "gerçek duman", kutu düzeyinde yanlış pozitiftir. İki yöntem aynı ölçüyle, yalnızca eğitim verisinde ayarlanır; test'e bakılmaz |
| K21 | FIgLib'de tespit, tutuşmadan sonraki dakikaya göre dilimlenerek de raporlanır (21.12.2026, A6) | İlk dakikalarda duman çoğu karede görünmüyor; tek bir oran yanıltıcı olur. Tutuşma öncesi karelerin alarm oranı aynı tabloda yanlış alarm referansıdır |
| K22 | Ana doğrulayıcı elle seçilmez: `--ablation`'daki `with_conf` ve `drop_<grup>` modellerinden kat dışı kutu düzeyi F1'i en yüksek olan (22.12.2026) | 21.12 ablasyonunda `drop_geometry` hem AUC'de hem F1'de `with_conf`'u geçti. Seçimi test sonucuna bakarak yapmak test'i ayar verisine çevirir; kural yalnızca `lgbm_train`'i kullanır ve rapordaki bütün modellere aynı uygulanır |
| K23 | Raporun ana yöntemi kademeli karardır: `yolo_conf ≥ t_conf` ya da `p ≥ t_prob` ise tut (22.12.2026) | 21.12 koşusunda doğrulayıcının AUC'si (0.72) YOLO güveninin tek başına AUC'sinin (0.76) altında kaldı; adayları baştan sıralamak YOLO'nun bildiğini bozuyor. Kademeli kural YOLO'nun emin kararlarına dokunmaz, doğrulayıcıyı yalnızca düşük güvenli adaylarda kullanır. Doğrulayıcı hiçbir şey katmıyorsa kural ayarlı YOLO'ya iner, yani ondan kötü olamaz (`lgbm_train`'de). İkinci aşamanın düşük güvenli tespitleri yeniden değerlendirmesi literatürde de kullanılan bir yapıdır (#16) |
| K24 | Ufuk alttan taranır ve parlak bölge boyunca aşağı uzatılır; `touches_ground` payı iki yönlüdür (22.12.2026) | Yukarıdan tarama dokulu bulutta, FIgLib tarih yazısında ve anten direğinde duruyordu; bulut "zemine değiyor" sayılıyordu. Tasarım kararı test dışındaki 9 karede verildi, 18 karede kontrol edildi (docs/kaynak-notlari.md bölüm 1). Gökyüzü maskesi (`sky.py`) değişmedi |
| K25 | Tabloya öğrenmesiz bir satır eklenir: `rule_horizon` = ayarlı YOLO + "alt kenarı ufkun üstünde kalan kutuyu at" (22.12.2026, #35) | "Makine öğrenmesi basit bir kurala ne katıyor?" sorusunun cevabı. Kural elle yazılmıştır ve ayarlanan bir eşiği yoktur; ufuk bulunamazsa YOLO'ya uyar |
| K26 | Belirsizlik kule ve site bazında örneklenerek verilir (`src/uncertainty.py`): 2000 çekiliş, %95 aralık, ayarlı YOLO'ya göre eşleştirilmiş fark; ayrıca ana doğrulayıcı ile YOLO aynı recall'da (0.50) karşılaştırılır (22.12.2026) | Aynı kulenin görüntüleri bağımsız değil; görüntü bazlı aralık sahte bir kesinlik verirdi. Test'te 8 Pyro kulesi olduğu için aralık yaklaşıktır ve muhtemelen dardır; kule bazlı tabloyla birlikte okunur |
| K27 | Tabloya `verifier_equal_recall` eklenir: ana doğrulayıcı, `lgbm_train`'de ayarlı YOLO kadar duman bulan en yüksek eşikle (22.12.2026) | Projenin sorusu "aynı dumanı bulurken daha az yanlış alarm". Kademeli karar bunu ölçemez: `t_conf` ayarlı YOLO eşiğiyle aynı çıkınca yalnızca kutu ekler, YOLO'nun alarmını hiç silmez. Eşik test'ten değil eğitim kulelerinden seçilir. **Kural, 35 özellikli koşunun test sonucu görüldükten sonra yazıldı; raporda böyle belirtilir.** Demo ve figürler `--decision equal_recall` ile bu kuralı kullanabilir |
| K28 | Projenin ana farkı kamera hafızasıdır (`src/memory.py`): önceki 3 karede aynı yerde duran şey alarm başlatmaz, başlayan alarm YOLO orayı gördükçe sürer (22.12.2026, #37) | Tek kareye bakan doğrulayıcı ayarlı YOLO'yu F1'de belirgin geçemedi (38 özellikli koşu: fark sıfırdan ayrılmıyor). FIgLib'de ayarlı YOLO'nun tutuşma öncesi yanlış kutularının %84'ü daha önceki bir karede de aynı yerdeydi. **Kural ilk test sonuçları görüldükten sonra eklendi; raporda böyle belirtilir.** Kare sayısı (3) ve kural ayar sitelerinde seçildi. Sürdürme adımı, sürdürmesiz sürümün sınama sitelerindeki sonuçları görüldükten sonra eklendi; ekleme kararı ve eşiği ayar sitelerinden geldi |
| K29 | Hafızaya zayıf kutular ve piksel değişimi şartı eklendi; ana karşılaştırma aynı yanlış alarm bütçesinde (%10) yapılır (22.12.2026, #37) | Kutunun güveni kareden kareye oynar: sabit bir çatı da bir an "yeni" görünebilir. Pikselde iz bırakmayan şey duman değildir. Ayar sitelerinde sıkı eşiklerde kazandırdı. Aynı veride denenip bırakılanlar: iletim haritasıyla opaklık artışı (ayırt etmedi, AUC 0.52) ve öğrenen küçük modeller (lojistik regresyon, LightGBM; basit kuralı geçemedi) |
| K30 | Sunumdaki demo tarayıcıda açılan, internetsiz çalışan bir uygulamadır: `src/web_demo.py` ve `web/` (22.12.2026, #30). Yangınlar önceden hesaplanmış paketlerdir, yalnız yüklenen fotoğraf canlı işlenir | Farkımız zamanla görülür: birkaç kameranın aynı anda oynadığı bir ekran bunu tek fotoğraftan iyi anlatır. Sunucu Python'un kendi kütüphanesidir, yeni bağımlılık yoktur. Önceden hesaplanan paket sunumda beklemez ve takılmaz. K19'daki pencere yedek kalır |
| K31 | YOLO 1024 piksel, 50 epoch ve dumansız görsellerle yeniden eğitildi (22.12.2026). K3 ve K14'ün yerini alır | Pyronear'ın yayımladığı model de 1024 piksel ve 50 epoch. Test F1'i 0.533'ten 0.595'e çıktı, dumansız Pyro görsellerinde yanlış alarm %33.5'ten %18.2'ye indi. K16'daki 26 kırmızı çerçeveli dumansız görsel eğitim ve doğrulamada kaldı; test bölmesinde hiçbiri yok, raporda belirtilir |
| K32 | Son hafıza kuralı sade olanıdır (`memory.FINAL = "memory_hold"`): zayıf kutular ve piksel şartı yok (23.12.2026, #37) | Yeni YOLO'yla ayrılmış sitelerde `memory_full` daha çok dizide yanlış alarm verdi (%14.2'ye karşı %10.4), bulunan yangın aynı kaldı. **Seçim iki sürüm de ayrılmış sitelerde görüldükten sonra yapıldı**; raporda böyle yazılır ve ikisi de tabloda durur |
| K33 | Kırpıntıya bakan CNN, YOLO'nun güveniyle birlikte kullanılır (`src/crop_cnn.py`, 23.12.2026, #36) | Tek başına YOLO'dan zayıf (`lgbm_train` kat dışı AUC 0.68'e karşı 0.75), birlikte 0.79. Birleştirme kararı `lgbm_train`'de verildi, test'e sonra bakıldı. Kural K27'deki gibi: YOLO'nun recall'unu koruyan en yüksek eşik |

## 10. Açık kararlar

Karar verilene kadar "varsayılan" geçerlidir. Ajanlar bu maddelerde kendi başına seçim
yapmaz. A1–A3 20.12.2026'da (K14–K16), A7 ve A6 21.12.2026'da (K19, K21) karara bağlandı.
Ana doğrulayıcı ve kademeli karar 22.12.2026'da eklendi (K22, K23).

| # | Konu | Seçenekler | Varsayılan |
|---|---|---|---|
| A4 | Rapor aracı | Overleaf, Google Docs ya da Word (#8) | — |
| A5 | Grup adı | Zip adında gerekli: `FinalProject_<GrupAdı>.zip` (#1) | — |

## 11. Bilinen sorunlar ve riskler

- **İlk YOLO koşusu geçersiz.** 16.12.2026'daki koşu sızıntılı bölmeyle yapıldı (640, 25
  epoch: P 0.69, R 0.51, mAP50 0.56, mAP50-95 0.25). Fikir verir, rapora girmez. Düzeltilmiş
  bölmeyle 20.12.2026 gecesi yapılan koşu erken durdurmaya takıldı (13. epoch'ta durdu, en iyi
  epoch 6: P 0.53, R 0.43, mAP50 0.41, mAP50-95 0.18). Erken durdurma kapatılıp 21.12.2026'da
  25 epoch yeniden eğitildi; **geçerli koşu budur**, sayıları `docs/deneyler.md`'dedir.
- **Aday kapsaması recall'u sınırlıyor.** Geçerli koşuda Pyro-SDIS test kutularının %63.4'ü
  adaylarda var (`lgbm_train`'de %79.9); doğrulayıcı bunun üstüne çıkamaz. Test kuleleri daha
  zor ve küçük kutu payı daha yüksek. Raporda sonuçlar bu tavanla birlikte verilir; aday
  eşiğini (0.15) düşürmek K1'i değiştirir ve ekipçe konuşulur.
- **Küçük dumanlar.** 12.137 kutunun 3.315'i görüntü alanının %0.05'inden küçük. Aşama 1
  recall'unu sınırlar (K14); kapsama oranında ayrı görünür.
- **Etiket koordinatları.** 21 kutu görüntü sınırının dışına taşıyor. `load_gt_boxes`
  kırpmadığı için bu kutularda IoU biraz düşük çıkar; okurken kırpılmalı.
- **Kaynak kestirmesi.** FIgLib kareleri Pyro-SDIS'ten görsel olarak ayırt edilebilir; bu
  yüzden FIgLib yalnız testte (K15).
- **Veri dengesizliği.** Görsellerin %87'si 7 kulede (bölüm 4.2).
- **Küçük adaylar düşüyor.** 4 pikselden küçük adaylar özellik aşamasında tablodan çıkar ve
  bütün yöntemlerin değerlendirmesinden kaybolur. Sayısı raporlanmalı.
- **Takvim.** 16–20 Aralık arasında ilerleme olmadı, iki iş günü kaldı (bölüm 2). "21 Aralık'tan
  sonra yeni özellik yok" kuralı 22.12.2026'da ekip kararıyla K28 ve #36 için esnetildi. Sunum ve rapor notun %80'idir; yazı işleri sonuç beklemeden
  başlar.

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
