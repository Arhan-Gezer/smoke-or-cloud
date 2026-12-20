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
