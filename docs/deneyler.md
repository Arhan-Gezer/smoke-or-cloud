# Deney günlüğü

Rapora ve slaytlara giren her sayı bu dosyadan alınır (DESIGN.md K11).
Her koşu için bir kayıt açılır; yeni kayıt en üste eklenir.
Geçersiz koşular silinmez, GEÇERSİZ diye işaretlenir.

## Kayıt şablonu

### YYYY-AA-GG · kısa ad
- **Durum:** geçerli / GEÇERSİZ (neden)
- **Commit:** `abc1234` (Colab'de Get the code hücresinin yazdığı satır)
- **Komut:** `python src/...`
- **Ayar:** varsayılandan farklı olan her şey; yoksa "varsayılan"
- **Çalıştıran ve ortam:** ad, Colab T4
- **Sonuç:** çıktı satırları olduğu gibi, kod bloğu içinde
- **Yorum:** bir iki cümle

## Kayıtlar

### 2026-12-22 öğle · Hata vakaları ve kule bazlı güven aralığı, 35 özellik (#13, #23)
- **Durum:** geçerli, ama son sayılar değil: iletim haritası (#12) eklenince Aşama 2 yeniden koşulacak.
- **Commit:** `9062990`
- **Komut:** `python src/failures.py`, `python src/uncertainty.py`; modeller ve tahminler bir önceki koşudan
- **Çalıştıran ve ortam:** Arhan, Colab
- **Tam çıktı:** [loglar/2026-12-22_hata_ve_aralik_35_ozellik.txt](loglar/2026-12-22_hata_ve_aralik_35_ozellik.txt)
- **Sonuç:** (seçilmiş satırlar)
  ```
  Kaçan duman 994 / 2049: YOLO hiç önermedi 749 (353'ü küçük kutu), önerildi ve elendi 245
  Yanlış kutu 808: dumansız görselde 514, dumanlı görselin başka yerinde 171, dumanın üstünde gevşek 111, ikinci kutu 12

  %95 aralık (2000 çekiliş, 8 Pyro kulesi ve 33 FIgLib sitesi)
  cascade - yolo_tuned       F1 +0.006 [-0.001, +0.009]   recall +0.014 [+0.003, +0.021]
                             FAR Pyro +0.012 [+0.003, +0.021]   FAR FIgLib +0.003 [+0.001, +0.006]
  rule_horizon - yolo_tuned  F1 +0.001 [-0.004, +0.011]   FAR Pyro -0.034 [-0.047, -0.003]
                             FAR FIgLib -0.019 [-0.039, -0.005]   tespit FIgLib -0.080 [-0.109, -0.055]
  recall 0.50'de doğrulayıcı - YOLO:
                             FAR Pyro -0.072 [-0.103, -0.033]   FAR FIgLib -0.011 [-0.045, +0.017]
                             tespit FIgLib -0.054 [-0.094, -0.022]

  lgbm_train ortalamaları    hist_bhatta_hs  hist_chi2_gray  touches_ground
  target 0 (yanlış alarm)             0.484           0.911           0.926
  target 1 (duman)                    0.465           0.890           0.967
  ```
- **Yorum:**
  - Kademeli karar ile ayarlı YOLO arasında F1 farkı belirsiz (aralık sıfırı içeriyor). Fark varsa da
    yönü belli: biraz daha çok duman, biraz daha çok yanlış alarm. Nedeni yapısal: `t_conf` ayarlı
    YOLO eşiğiyle aynı (0.32) çıktı, yani kademeli karar YOLO'nun kutularını hiç eleyemiyor, yalnızca
    yenilerini ekliyor. Bu yüzden K27 satırı eklendi.
  - Aynı recall'da doğrulayıcının Pyro'daki kazancı kule bazında da sıfırdan ayrılıyor. FIgLib'de
    yanlış alarm farkı belirsiz, tespit kaybı belirgin.
  - Tek bir yöntemin F1 aralığı çok geniş (0.30 ile 0.66 arası): kuleler çok farklı (cabanelle 0.76,
    haguenau 0.40). Yöntemler bu yüzden eşleştirilmiş farkla karşılaştırılır.
  - Yanlış kutuların 123'ü (111 + 12) gerçek dumanın üstünde; bunlar bulut değil, yer hatası.
  - İki histogram mesafesi duman ve yanlış alarmda neredeyse aynı. Yanlış alarmların %93'ü de ufka
    değiyor. İki grubun tek başına zayıf kalmasını bu iki satır açıklıyor.
  - En emin 12 yanlış alarmın içinde alçak bulut öne çıkmıyor; mercek parlaması, su yüzeyi ve gözle duman gibi
    görünen kutular var. Kategorileri bir kişi son koşudan sonra yazacak (#23).

### 2026-12-22 öğlen · Son koşu: 35 özellik, düzeltilmiş ufuk (#5, #11, #13, #18, #19, #20, #21, #22, #35)
- **Durum:** geçerli, ama son sayılar değil: iletim haritası (#12) eklenince Aşama 2 yeniden koşulacak.
- **Commit:** `e235782` (çıktıda commit satırı yok; 35 özellik ve `rule_horizon` satırı bu sürümde geldi)
- **Komut:** `python src/dip_features.py`, `python src/train_lgbm.py --ablation`, `python src/evaluate.py`,
  `python src/plots.py`, `python src/visualize.py --predictions 12 --dip-panel-auto 4`,
  `python scripts/horizon_check.py`
- **Ayar:** varsayılan; adaylar 2026-12-21 YOLO koşusundan
- **Çalıştıran ve ortam:** Arhan, Colab
- **Tam çıktı:** [loglar/2026-12-22_stage2_35_ozellik.txt](loglar/2026-12-22_stage2_35_ozellik.txt)
- **Sonuç:** (seçilmiş satırlar)
  ```
  Main verifier: drop_geometry (out-of-fold box F1 0.7368, AUC 0.7496)
  Cascade: keep if yolo_conf >= 0.32 or prob >= 0.38 | out-of-fold box P 0.7789 R 0.7329 F1 0.7552

  test                      TP    FP    FN       P       R      F1  FAR FIgLib  FAR Pyro  tespit FIgLib
  yolo_low                1300  1814   749  0.4175  0.6345  0.5036      0.3792    0.5369         0.6689
  yolo_tuned (0.32)       1027   776  1022  0.5696  0.5012  0.5332      0.1589    0.3353         0.4742
  rule_horizon            1001   700  1048  0.5885  0.4885  0.5339      0.1400    0.3014         0.3940
  verifier_dip_only       1300  1814   749  0.4175  0.6345  0.5036      0.3792    0.5369         0.6689
  verifier_with_conf      1297  1804   752  0.4183  0.6330  0.5037      0.3792    0.5349         0.6673
  verifier_main           1205  1315   844  0.4782  0.5881  0.5275      0.2621    0.4112         0.5677
  cascade                 1055   808   994  0.5663  0.5149  0.5394      0.1620    0.3473         0.4829

  aynı recall (0.50)     eşik   precision  recall  FAR Pyro  FAR FIgLib  tespit FIgLib
  yolo_low             0.3164      0.5661  0.5017    0.3373      0.1620         0.4803
  verifier_main        0.2900      0.5773  0.5012    0.2655      0.1507         0.4262
  rule_horizon         0.3019      0.5776  0.5032    0.3174      0.1507         0.4139

  At the same recall (cascade 0.515, YOLO alone 0.521), the share of smoke-free images with a false alarm goes
  from 35.9% to 34.7% (lower) on unseen Pyro-SDIS towers and from 17.2% to 16.2% (lower) on FIgLib.

  kat dışı AUC, tek grup:   edges 0.6232, texture 0.6112, color 0.5726, context 0.5720, haze 0.5714,
                            histogram 0.5393, geometry 0.5339, horizon 0.5186, sky 0.5165; yolo_conf 0.7553
  kat dışı AUC, grup çıkınca: with_conf 0.7094 (hiçbiri çıkmadan), geometry 0.7496, horizon 0.7300, color 0.7237,
                            context 0.7164, sky 0.7118, histogram 0.7057, haze 0.7029, texture 0.6999, edges 0.6912

  SHAP payı (ana model): yolo_conf 0.354, laplacian_var 0.083, hsv_v_mean 0.068, glcm_correlation 0.059,
                         surround_v_diff 0.046, hist_bhatta_hs 0.035
  Ufuk hatası (27 kare): bulunan 25, ortanca 0.010, ortalama 0.019
  ```
- **Yorum:**
  - **Kademeli karar ayarlı YOLO ile aynı düzeyde.** 28 duman kutusu fazla buluyor, 32 yanlış kutu
    ekliyor; F1 0.5332'den 0.5394'e çıkıyor. Alarm verilen dumansız görüntü Pyro'da 168'den 174'e,
    FIgLib'de 311'den 317'ye çıktı. "DIP yanlış alarmı düşürdü" cümlesi bu satırdan kurulamaz.
  - **Aynı recall'da eğriler ayrılıyor, ama yalnız Pyro'da.** Recall 0.50'de ana doğrulayıcı yanlış
    alarmı Pyro kulelerinde %33.7'den %26.5'e indiriyor. FIgLib'de yanlış alarm %16.2'den %15.1'e,
    tespit de %48.0'den %42.6'ya iniyor; orada kazanç yok. Doğrulayıcı yalnız Pyro kuleleriyle
    eğitildi. Bu eşikler test eğrisinden okundu, yani önceden seçilebilecek bir ayar değil, iki
    eğrinin karşılaştırmasıdır. Aralığı `src/uncertainty.py` verir.
  - **Ufuk düzeltmesi grubu zararlı olmaktan çıkardı** (tek başına 0.4803'ten 0.5186'ya) ama grup hâlâ
    çok zayıf, çıkarılınca model iyileşiyor. Elle yazılmış kural nedenini gösteriyor: ayarlı YOLO'nun
    776 yanlış kutusundan yalnızca 76 kadarı ufkun üstünde. Yanlış alarmların çoğu da ufka değiyor.
  - **Kural (`rule_horizon`)** yanlış kutuyu %10 azaltıyor, doğru kutuların %2.5'ini kaybediyor; F1 aynı.
    FIgLib'de tespit %47.4'ten %39.4'e düşüyor, yani uzak kameralarda pahalı bir kural.
  - **Özellikler YOLO güvenini tek başına geçmiyor:** ana modelin kat dışı AUC'si 0.7496, güvenin tek
    başına 0.7553. 28 ve 33 özellikli koşulardaki 0.7717 ve 0.7656 ile birlikte bakınca yeni gruplar
    kat dışı AUC'yi yükseltmedi. Eğitimde yalnız 8 kule var.
  - `with_conf` eşiği 0.05'e indi ve pratikte bütün adayları tutuyor; bu yüzden ana doğrulayıcı ve
    kademeli karar ayrıca seçiliyor (K22, K23).
  - Kontroller: karışıklık matrisinin 21 satırında toplamlar bölme sayılarıyla aynı; aynı recall
    tablosunda her satır hedefe ulaşıyor.

### 2026-12-22 sabah · 33 özellik, ana doğrulayıcı ve kademeli karar (#5, #18, #19, #22)
- **Durum:** geçerli, ama son sayılar değil: ufuk özellikleri bu koşuda hatalıydı (K24 öncesi).
- **Commit:** `a19a337`
- **Komut:** `python src/dip_features.py`, `python src/train_lgbm.py --ablation`,
  `python src/evaluate.py`, `python src/visualize.py --predictions 12 --dip-panel-auto 4`
- **Ayar:** varsayılan; adaylar 2026-12-21 YOLO koşusundan
- **Çalıştıran ve ortam:** Arhan, Colab
- **Tam çıktı:** [loglar/2026-12-22_stage2_33_ozellik.txt](loglar/2026-12-22_stage2_33_ozellik.txt)
- **Sonuç:** (seçilmiş satırlar)
  ```
  Main verifier: drop_geometry (out-of-fold box F1 0.7416, AUC 0.7656)
  Cascade: keep if yolo_conf >= 0.33 or prob >= 0.38 | out-of-fold box P 0.7826 R 0.7309 F1 0.7559

  test                      TP    FP    FN       P       R      F1  FAR FIgLib  FAR Pyro  tespit FIgLib
  yolo_low                1300  1814   749  0.4175  0.6345  0.5036      0.3792    0.5369         0.6689
  yolo_tuned (0.32)       1027   776  1022  0.5696  0.5012  0.5332      0.1589    0.3353         0.4742
  verifier_with_conf      1287  1682   762  0.4335  0.6281  0.5130      0.3444    0.5110         0.6490
  verifier_main           1225  1354   824  0.4750  0.5979  0.5294      0.2749    0.4212         0.5815
  cascade                 1043   800  1006  0.5659  0.5090  0.5360      0.1579    0.3413         0.4742

  kat dışı AUC: with_conf 0.7161, drop_geometry 0.7656, drop_horizon 0.7310, only_horizon 0.4803, only_sky 0.5165,
                yolo_conf tek başına 0.7553
  ```
- **Yorum:**
  - Kademeli karar ayarlı YOLO ile aynı düzeyde: 16 kutu daha buluyor, 24 yanlış kutu ekliyor;
    F1 0.5332'den 0.5360'a çıkıyor. Yanlış alarm Pyro'da 168'den 171 görüntüye çıktı, FIgLib'de
    311'den 309'a indi. Bu koşudan "DIP yanlış alarmı düşürdü" sonucu çıkmaz.
  - Ufuk grubu tek başına rastgeleden kötü (0.4803) ve çıkarılınca model iyileşiyor. Koşudan önce,
    test sonucuna bakılmadan görülen ve düzeltilen hatayla uyumlu (K24, kaynak-notlari bölüm 1).
  - Ana doğrulayıcı yine `drop_geometry`: 28 özellikli koşudaki seçim değişmedi.

### 2026-12-21 · Doğrulayıcı, düzeltilmiş eşik kuralı ve ablasyon (#5, #19)
- **Durum:** geçerli. Bu koşunun Evaluation çıktısı kaydedilmedi; test sayıları bir sonraki
  koşudan alınır.
- **Commit:** `88f81c2`
- **Komut:** `python src/dip_features.py`, `python src/train_lgbm.py`,
  `python src/train_lgbm.py --no-yolo-conf`, `python src/train_lgbm.py --ablation`
- **Ayar:** varsayılan; adaylar 2026-12-21 YOLO koşusundan
- **Çalıştıran ve ortam:** Arhan, Colab
- **Sonuç:** (meta dosyalarından seçilmiş satırlar ve ablasyon tablosu olduğu gibi)
  ```
  [lgbm_train] 5870 candidates x 28 features
  [test] 4793 candidates x 28 features
  with_conf: "n_features": 29, "threshold": 0.11, "oof_roc_auc": 0.7212, "yolo_conf_auc": 0.7553,
             "oof_box_precision": 0.6935, "oof_box_recall": 0.7767, "oof_box_f1": 0.7327
  dip_only:  "n_features": 28, "threshold": 0.01, "oof_roc_auc": 0.592, "yolo_conf_auc": 0.7553,
             "oof_box_precision": 0.6739, "oof_box_recall": 0.7985, "oof_box_f1": 0.731
  with_conf gain: yolo_conf 13385, laplacian_var 2945, glcm_correlation 2130, aspect_ratio 1905, hsv_v_mean 1525

  Ablation: 6 feature groups (color 11, haze 2, edges 5, texture 6, geometry 3, context 1), 5870 labelled candidates
            tag  n_features  folds  threshold  oof_roc_auc  oof_box_f1  oof_box_precision  oof_box_recall
      with_conf          29      5       0.11       0.7212      0.7327             0.6935          0.7767
       dip_only          28      5       0.01       0.5920      0.7310             0.6739          0.7985
     drop_color          18      5       0.15       0.7379      0.7331             0.7056          0.7628
     only_color          11      5       0.04       0.5726      0.7313             0.6773          0.7947
      drop_haze          27      5       0.12       0.7301      0.7329             0.6984          0.7709
      only_haze           2      5       0.07       0.5714      0.7310             0.6745          0.7977
     drop_edges          24      5       0.02       0.7101      0.7310             0.6739          0.7985
     only_edges           5      5       0.08       0.6232      0.7312             0.6754          0.7971
   drop_texture          23      5       0.07       0.7100      0.7315             0.6817          0.7893
   only_texture           6      5       0.19       0.6112      0.7312             0.6858          0.7830
  drop_geometry          26      5       0.21       0.7717      0.7405             0.7444          0.7366
  only_geometry           3      5       0.02       0.5339      0.7310             0.6739          0.7985
   drop_context          28      5       0.09       0.7259      0.7336             0.6890          0.7844
   only_context           1      5       0.22       0.5720      0.7320             0.6790          0.7941
  ```
- **Yorum:**
  - Kutu düzeyi kuralla (K20) `with_conf`'un eşiği 0.11'e çıktı ve aday eliyor. `dip_only`
    hâlâ hepsini tutuyor: P 0.6739 / R 0.7985 bütün adayları tutmanın değeri (`drop_edges` ve
    `only_geometry` satırları da aynı).
  - Doğrulayıcının AUC'si (0.7212) YOLO güveninin tek başına AUC'sinin (0.7553) altında:
    28 özelliği eklemek adayların sıralamasını YOLO'nunkinden kötüleştiriyor. Kademeli karar
    (K23) bu yüzden eklendi.
  - Kenar ve doku grupları çıkınca AUC düşüyor (0.7101, 0.7100): işe yarayan gruplar bunlar.
    Renk, pus ve bağlam çıkınca AUC biraz yükseliyor (0.7379, 0.7301, 0.7259).
  - Geometri (`norm_yc`, `aspect_ratio`, `rel_area`) çıkınca en iyi sonuç geliyor: AUC 0.7717,
    kutu F1 0.7405. Hipotez: bu üç özellik kulelerin kamera kadrajını ezberliyor, grup bazlı
    CV'de başka kuleye taşınmıyor. Sınanmadı.
  - Farklar küçük (kutu F1 0.7310–0.7405), 5 kat ve tek tohum; anlamlılık sınanmadı.
    Ana doğrulayıcı bu tablodan kuralla seçilir (K22).

### 2026-12-21 · Temel hat: 28 özellik, doğrulayıcı ve değerlendirme (#5)
- **Durum:** `yolo_low` ve `yolo_tuned` satırları, özellik tabloları ve AUC değerleri geçerli.
  Doğrulayıcı satırları GEÇERSİZ: o günkü eşik kuralı (aday düzeyi F1) iki doğrulayıcının
  eşiğini de 0.05'e indirdi ve neredeyse hiçbir aday elenmedi. Kural değiştirildi (K20).
- **Commit:** `963fbff`
- **Komut:** `python src/dip_features.py`, `python src/train_lgbm.py`,
  `python src/train_lgbm.py --no-yolo-conf`, `python src/evaluate.py` (Stage 2 ve Evaluation hücreleri)
- **Ayar:** varsayılan; adaylar 2026-12-21 YOLO koşusundan
- **Çalıştıran ve ortam:** Arhan, Colab
- **Sonuç:**
  ```
  [lgbm_train] 5870 candidates x 28 features
  [test] 4793 candidates x 28 features
  with_conf: "threshold": 0.05, "folds": 5, "oof_roc_auc": 0.7212, "oof_f1": 0.8265, "oof_precision": 0.7074, "oof_recall": 0.9937
  dip_only:  "threshold": 0.05, "folds": 5, "oof_roc_auc": 0.592, "oof_f1": 0.8223, "oof_precision": 0.7059, "oof_recall": 0.9848
  with_conf gain: yolo_conf 13385, laplacian_var 2945, glcm_correlation 2130, aspect_ratio 1905, hsv_v_mean 1525
  dip_only gain:  laplacian_var 2409, glcm_correlation 2396, aspect_ratio 2324, hsv_v_mean 2031, sobel_mag_mean 1734

  TEST: 6389 images | 2049 ground-truth smoke boxes | by source: {'figlib': 3914, 'pyro_sdis': 2475}
                        method   TP   FP   FN  precision  recall     F1  false_alarm_rate_figlib  negative_images_figlib  false_alarm_rate_pyro_sdis  negative_images_pyro_sdis  detection_rate_unboxed_smoke  unboxed_smoke_images
         yolo_low (conf>=0.15) 1300 1814  749     0.4175  0.6345 0.5036                   0.3792                    1957                      0.5369                        501                        0.6689                  1957
       yolo_tuned (conf>=0.32) 1027  776 1022     0.5696  0.5012 0.5332                   0.1589                    1957                      0.3353                        501                        0.4742                  1957
   verifier_dip_only (p>=0.05) 1300 1813  749     0.4176  0.6345 0.5037                   0.3792                    1957                      0.5369                        501                        0.6684                  1957
  verifier_with_conf (p>=0.05) 1296 1795  753     0.4193  0.6325 0.5043                   0.3751                    1957                      0.5369                        501                        0.6658                  1957
  ```
- **Yorum:**
  - Zincir uçtan uca çalıştı: bütün adayların özelliği çıktı (hiçbiri 4 pikselden küçük
    değil), iki doğrulayıcı da 5 katla eğitildi. `yolo_low`'un TP'si (1300) aday kapsamasıyla
    (1300/2049) aynı; adayların hepsini tutan yöntemde beklenen budur.
  - Eşik sorunu: `lgbm_train` adaylarının %70.6'sı (4143/5870) gerçek duman. "Hepsini tut"
    aday düzeyinde F1 = 2·0.706/1.706 = 0.83 verir; `oof_f1` 0.8265 bunu geçemiyor, bu yüzden
    eşik aralığın en altına düştü. Doğrulayıcı satırları `yolo_low` ile neredeyse aynı.
    Yeni kural: eşik, `yolo_tuned` gibi kutu düzeyi F1 ile seçilir (K20).
  - Ayırma gücü zayıf: kat dışı AUC YOLO güveniyle 0.72, olmadan 0.59. Kazançta `yolo_conf`
    açık ara önde. Mevcut 28 özellik duman ile yanlış alarmı az ayırıyor; yeni özelliklerden
    (#10–#13) önceki durum budur.
  - Geçilmesi gereken baz çizgisi `yolo_tuned` (eşik 0.32, `lgbm_train`'de seçildi): F1 0.533.
    Pyro-SDIS dumansız görsellerin %33.5'inde, FIgLib tutuşma öncesi karelerin %15.9'unda
    alarm veriyor.

### 2026-12-21 · YOLO eğitimi ve adaylar (#3, #4)
- **Durum:** geçerli. Aşama 2 ve değerlendirme bu adaylarla yapılır.
- **Commit:** `cb668c5`
- **Komut:** `python src/yolo_detector.py --train --epochs 25 --batch 32`
- **Ayar:** varsayılan (imgsz 640, erken durdurma kapalı, aday eşiği 0.15, NMS IoU 0.45, tohum 42)
- **Çalıştıran ve ortam:** Arhan, Colab T4 (Ultralytics 8.4.251, torch 2.14.1, Python 3.13)
- **Sonuç:**
  ```
  yolo_train: 3911 images
  yolo_val: 498 images
  25 epochs completed in 0.471 hours.
                   Class     Images  Instances      Box(P          R      mAP50  mAP50-95)
                     all        498        533      0.531      0.612      0.538       0.25
  [lgbm_train] 5870 candidates | true smoke 4143 | false alarm 1727 | unlabelled 0
  [lgbm_train] coverage 3956/4954 = 79.9% | small boxes 896/1255 = 71.4%
  [test] 4793 candidates | true smoke 1339 | false alarm 1775 | unlabelled 1679
  [test] coverage 1300/2049 = 63.4% | small boxes 395/748 = 52.8%
  ```
  Çıktının tamamı (epoch epoch): [loglar/2026-12-21_yolo_egitim.txt](loglar/2026-12-21_yolo_egitim.txt).
- **Yorum:**
  - Doğrulama satırı en iyi ağırlığa (`best.pt`) aittir ve en iyi ağırlık son epoch'tur:
    eğitim durduğunda model hâlâ iyileşiyordu. Daha uzun eğitim kazandırabilir; takvim
    yüzünden 25 epoch'ta bırakıldı (K14).
  - `coverage`, gerçek duman kutularının en az bir adayla (IoU ≥ 0.30) yakalanan payıdır ve
    doğrulayıcının ulaşabileceği en yüksek recall'dur. Pyro-SDIS test kutularının %63.4'ü
    adaylarda var; kalan %36.6'yı Aşama 2 geri getiremez.
  - Test kuleleri `lgbm_train` kulelerinden zor: kapsama %79.9'a karşı %63.4. Yalnızca küçük
    kutulardan gelmiyor. Küçük kutuların payı test'te %36.5 (748/2049), `lgbm_train`'de
    %25.3 (1255/4954); küçük olmayan kutularda da kapsama test'te %69.6 (905/1301),
    `lgbm_train`'de %82.7 (3060/3699).
  - Etiketli adaylarda gerçek duman payı `lgbm_train`'de %70.6 (4143/5870), test'te %43.0
    (1339/3114). Test'teki 1775 yanlış alarm (Pyro-SDIS adayları ve FIgLib'in tutuşma
    öncesi karelerindeki adaylar birlikte) doğrulayıcının eleyebileceği paydır.
  - `unlabelled 1679`: FIgLib'in tutuşma sonrası karelerindeki adaylar; kutu olmadığı için
    etiketlenemez (K10). `lgbm_train`'de 0 olması FIgLib'in artık yalnız testte durduğunu
    doğrular (K15).
  - `lgbm_train`'de kutu sayısının (4954) görsel sayısına (4954) eşit çıkması tesadüftür;
    payda kutu sayısıdır (4361 dumanlı görselde 4954 kutu).

### 2026-12-20 · YOLO, düzeltilmiş bölme, erken durdurma açık
- **Durum:** GEÇERSİZ (erken durdurma eğitimi 13. epoch'ta kesti; adaylar eski FIgLib yerleşimiyle üretildi)
- **Commit:** `9aeaa7d`
- **Komut:** `python src/yolo_detector.py --train --epochs 25 --batch 32`
- **Ayar:** imgsz 640, patience 7
- **Çalıştıran ve ortam:** Arhan, Colab T4
- **Sonuç:**
  ```
  yolo_train: 3911 images / yolo_val: 498 images
  13 epochs completed in 0.246 hours (best epoch 6)
  all 498 533  P 0.527  R 0.426  mAP50 0.405  mAP50-95 0.175
  [lgbm_train] 10144 candidates | true smoke 4033 | false alarm 4680 | unlabelled 1431
  [test] 4422 candidates | true smoke 1156 | false alarm 2160 | unlabelled 1106
  ```
- **Yorum:** Doğrulama seti küçük ve gürültülü olduğu için patience 7 erken kesti. Erken durdurma kapatıldı (K14).

### 2026-12-16 · YOLO, ilk koşu
- **Durum:** GEÇERSİZ (sızıntılı bölme: 7 kule iki tarafa düşmüştü)
- **Commit:** 16.12 sabahı, sızıntı düzeltmesinden (`fdfe0b1`) önceki sürüm
- **Komut:** `python src/yolo_detector.py --train --epochs 25 --batch 32`
- **Ayar:** imgsz 640, patience 7
- **Çalıştıran ve ortam:** Arhan, Colab T4
- **Sonuç:**
  ```
  yolo_train: 3814 images / yolo_val: 465 images
  25 epochs completed in 0.483 hours
  all 465 482  P 0.689  R 0.508  mAP50 0.562  mAP50-95 0.248
  [lgbm_train] 6450 candidates | true smoke 3773 | false alarm 1923 | unlabelled 754
  [test] 2952 candidates | true smoke 1433 | false alarm 857 | unlabelled 662
  ```
- **Yorum:** Hattın aday üretimine kadar çalıştığını gösterdi; sayılar rapora girmez.
