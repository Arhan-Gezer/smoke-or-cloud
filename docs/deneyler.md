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

### 2026-12-23 · Hata vakalarının kategorileri (#23)
- **Durum:** geçerli. Raporun Tablo 11'i.
- **Girdi:** `failures.py` çıktısı (1024 piksellik YOLO, cascade): en emin 12 yanlış alarm (kule başına en çok 2) ve kaçan 12 duman
- **Yapan:** ilk ayrımı Claude görsellere bakarak yaptı; Furkan 24 görseli tek tek kontrol etti ve katıldı (21 gece değil, gündüz
  koyu orman fonunda soluk duman). Sonuçları da kendi Colab ortamında yeniden aldı: 8 satırın 8'i aynı (#31)
- **Sonuç:** (numaralar `failures_false_alarms.png` ve `failures_missed.png` üzerindeki numaralar)

  | Hata | Kutuda ne var | Sayı | Numaralar |
  |---|---|---|---|
  | Yanlış alarm | parlak zemin, kaya, patika ya da bina | 5 | 2, 9, 10, 11, 12 |
  | Yanlış alarm | gerçek duman ya da toza benziyor, etiket şüpheli | 4 | 1, 4, 5, 8 |
  | Yanlış alarm | yansıma ya da ışık izi | 3 | 3, 6, 7 |
  | Kaçan duman | çok küçük ve uzak | 5 | 13, 17, 20, 22, 24 |
  | Kaçan duman | karanlık sahne | 4 | 14, 15, 18, 21 |
  | Kaçan duman | soluk gökyüzü önünde soluk duman | 3 | 16, 19, 23 |
- **Yorum:**
  - On iki yanlış alarmın hiçbiri bulut değil.
  - 10 ve 12 aynı yangın dizisinde aynı parlak yamaç; YOLO onu 20 karenin 20'sinde de gösteriyor.
  - Örnekler rastgele seçilmedi, en uç vakalar. Hangi hataların olduğunu gösterir, ne sıklıkta olduğunu göstermez.

### 2026-12-23 · Veri istatistikleri (#15)
- **Durum:** geçerli
- **Komut:** `python scripts/data_stats.py`
- **Çalıştıran ve ortam:** Claude, 10.744 etiket dosyası üzerinde (GPU ve görsel gerekmez)
- **Sonuç:**
  ```
  boxes 12137 | under 0.05% of the image 3315 (27.3%) | median area 0.098% | centre in the middle half of the height 92.8%
  small per split: lgbm_train 25.3%, test 36.5%, yolo_train 25.3%, yolo_val 27.4%
  ```
- **Yorum:** Figür `figures/data_overview.png`, raporun Şekil 6'sı. Bölme çubukları Baran'ın raporundaki şekilden geliyor.

### 2026-12-23 · Kamera hafızası, sıkı sayım (#37)
- **Durum:** geçerli. Aşağıdaki hafıza kaydının kontrolü; ana tablo değişmedi.
- **Commit:** `ozellik/rapor-final` dalı
- **Komut:** `python src/memory.py` (yeni çıktı: `metrics/memory_new_places.csv`)
- **Ayar:** eşikler ve siteler aşağıdaki hafıza kaydıyla aynı. Tutuşmadan sonra yalnızca YOLO'nun tutuşmadan önce
  hiç aday vermediği yerlerdeki alarmlar sayılır
- **Çalıştıran ve ortam:** Claude, kayıtlı test tahminleri üzerinden (GPU gerekmez)
- **Tam çıktı:** [loglar/2026-12-23_hafiza_yeni_yerler.txt](loglar/2026-12-23_hafiza_yeni_yerler.txt)
- **Sonuç:** (107 yangın, `budget`)
  ```
  bulunan yangın     5 dk    10 dk   20 dk   40 dk
  yolo_tuned        0.215   0.430   0.561   0.645
  memory_hold       0.299   0.514   0.636   0.710
  fark             +0.084  +0.084  +0.075  +0.065
  %95 aralık       [+0.038, +0.131]  [+0.045, +0.141]  [+0.040, +0.115]  [+0.030, +0.114]   hepsi sıfırdan ayrılıyor
  ```
- **Yorum:**
  - "Alarm gerçekten dumanı mı gösteriyor" sorusunun kontrolü. İki yöntem de 10 dakikada 5'er yangın kaybediyor, fark aynı kalıyor.
  - Bu sayım demo yangınlarına bakarken akla geldi, yani sonuçlar bilindikten sonra eklendi.
  - Eski yerin önünde çıkan gerçek duman da atılır; kalan alarmların dumanı gösterdiği yine kanıtlanmış olmaz.
  - `as_yolo` ayarında (YOLO'nun olağan eşiği) iki yöntemin farkı burada da belirsiz: 10 dakikada 0.533'e karşı 0.542.

### 2026-12-23 · Kırpıntı CNN'i YOLO ile birlikte (#36, K33)
- **Durum:** geçerli, rapordaki sayılar bunlar.
- **Commit:** `ozellik/yeni-yolo` dalı; adaylar 1024 piksellik YOLO'dan
- **Komut:** `python src/crop_cnn.py --train`
- **Ayar:** ConvNeXt-Tiny, 5 kat (kule), 4 epoch, batch 16, tohum 42
- **Çalıştıran ve ortam:** Arhan, kendi bilgisayarı (RTX 3060), yaklaşık 20 dakika
- **Sonuç:**
  ```
  lgbm_train kat dışı AUC: YOLO 0.751 | CNN 0.687 | birlikte 0.789      eşik 0.43

  test                 TP   FP   FN      P      R     F1   Pyro YA   FIgLib YA   FIgLib tespit
  yolo_tuned         1145  656  904  0.636  0.559  0.595     0.182       0.130           0.460
  yolo_cnn           1177  579  872  0.670  0.574  0.619     0.164       0.106           0.438

  yolo_cnn - yolo_tuned, kuleler çekilerek %95 aralık
    F1               +0.024 [+0.013, +0.039]   sıfırdan ayrılıyor
    recall           +0.016 [+0.002, +0.024]   sıfırdan ayrılıyor
    Pyro YA          -0.018 [-0.036, +0.000]   fark belirsiz
    FIgLib YA        -0.024 [-0.050, -0.004]   sıfırdan ayrılıyor
    FIgLib tespit    -0.022 [-0.038, -0.006]   sıfırdan ayrılıyor
  ```
- **Yorum:**
  - Tek fotoğrafta ayarlı YOLO'yu F1'de belirgin geçen ilk yöntem. Bedeli FIgLib'de 2.2 puan daha az tespit.
  - CNN tek başına YOLO'dan zayıf. Birlikte kullanma kararı `lgbm_train` AUC'sine bakarak verildi, test'e sonra bakıldı.
  - Aynı ayarla bir gece önce yapılan ilk koşu (ağırlıklar kaydedilmemişti) aynı F1'i verdi: 0.619
    [+0.013, +0.042]. O koşuda recall farkı belirsiz, Pyro yanlış alarmı farkı belirgindi (-0.022).

### 2026-12-23 · Kamera hafızası, 1024 piksellik YOLO ile (#37, K32)
- **Durum:** geçerli, rapordaki sayılar bunlar.
- **Commit:** `ozellik/yeni-yolo` dalı; YOLO bir alttaki koşudan
- **Komut:** `python src/memory.py --collect` (girdi boyutu 1024), sonra `python src/memory.py`
- **Ayar:** hafıza 3 kare; eşikler 17 ayar sitesinde seçildi, sonuç 16 sınama sitesinden okunur
- **Çalıştıran ve ortam:** Arhan, kendi bilgisayarı (RTX 3060)
- **Tam çıktı:** [loglar/2026-12-23_hafiza_yeni_yolo.txt](loglar/2026-12-23_hafiza_yeni_yolo.txt)
- **Sonuç:** (107 yangın; `budget`: yanlış alarm veren dizi ayar sitelerinde en çok %10)
  ```
  yöntem                   eşik   yanlış alarmlı dizi   yanlış alarmlı kare   sonra alarm veren kare   10 dk   40 dk
  yolo_tuned (as_yolo)     0.19                 0.311                 0.156                    0.459   0.626   0.822
  yolo_tuned (budget)      0.44                 0.094                 0.046                    0.310   0.477   0.682
  memory_hold              0.23                 0.104                 0.031                    0.356   0.561   0.766
  memory_weak              0.21                 0.094                 0.030                    0.372   0.533   0.710
  memory_full              0.01                 0.142                 0.040                    0.411   0.551   0.748

  memory_hold - yolo_tuned (budget), siteler çekilerek %95 aralık
    yanlış alarmlı dizi      +0.009 [-0.048, +0.070]   fark belirsiz
    10 dakikada bulunan      +0.084 [+0.025, +0.151]   sıfırdan ayrılıyor
    40 dakikada bulunan      +0.084 [+0.029, +0.149]   sıfırdan ayrılıyor
  ```
- **Yorum:**
  - Hafıza güçlü YOLO'yla da kazandırıyor, ama fark ilk YOLO'dakinden küçük.
  - Zayıf kutular ve piksel şartı (K29) bu YOLO'yla ek kazanç vermedi; `memory_full` daha çok dizide yanlış alarm
    veriyor. Son sistem sade hafızadır (K32). **Bu seçim iki sürüm de sınama sitelerinde görüldükten sonra
    yapıldı;** raporda böyle yazılır ve bütün satırlar gösterilir.
  - Ayarlı YOLO'nun tutuşma öncesi yanlış kutularının %87'si (277'nin 242'si, 33 site) daha önceki bir karede de
    aynı yerdeydi.

### 2026-12-22 gece · 1024 piksellik YOLO ve bütün zincir (K31)
- **Durum:** geçerli, rapordaki sayılar bunlar.
- **Commit:** `c414783`; girdi boyutu 1024, `YOLO_INCLUDE_NEGATIVES = True`
- **Komut:** `python src/yolo_detector.py --train --epochs 50 --batch 6`, sonra `dip_features.py`,
  `train_lgbm.py --ablation`, `evaluate.py`, `plots.py`, `failures.py`, `uncertainty.py`
- **Çalıştıran ve ortam:** Arhan, kendi bilgisayarı (RTX 3060 Laptop, 6 GB), 2.4 saat eğitim
- **Tam çıktı:** [loglar/2026-12-22_yolo_1024.txt](loglar/2026-12-22_yolo_1024.txt) ve
  [loglar/2026-12-22_stage2_yeni_yolo.txt](loglar/2026-12-22_stage2_yeni_yolo.txt)
- **Sonuç:**
  ```
  yolo_train: 4207 images / yolo_val: 742 images     50 epochs completed in 2.418 hours
                   all        742        533      0.659      0.582      0.562      0.279
  [lgbm_train] 4956 candidates | true smoke 3962 | false alarm 994   coverage 76.8%
  [test]       3251 candidates | true smoke 1254 | false alarm 789   coverage 59.8%

  yöntem (test)                     TP   FP   FN      P      R     F1   Pyro YA   FIgLib YA   FIgLib tespit
  yolo_tuned (conf>=0.19)         1145  656  904  0.636  0.559  0.595     0.182       0.130           0.460
  rule_horizon                    1111  612  938  0.645  0.542  0.589     0.170       0.118           0.394
  verifier_main (p>=0.05)         1225  818  824  0.600  0.598  0.599     0.206       0.159           0.491
  verifier_equal_recall (p>=0.11) 1224  761  825  0.617  0.597  0.607     0.198       0.147           0.480
  cascade                         1155  663  894  0.635  0.564  0.597     0.182       0.131           0.462
  ```
- **Yorum:**
  - İlk YOLO'ya (640 piksel, 25 epoch) göre F1 0.533'ten 0.595'e çıktı, dumansız Pyro görsellerinde yanlış alarm
    %33.5'ten %18.2'ye indi. Test'teki yanlış alarm adayları %56 azaldı, kapsama 3.6 puan düştü.
  - DIP doğrulayıcısı bu YOLO'nun üstüne F1 eklemiyor (cascade farkı +0.003 [-0.001, +0.006]). Aynı recall'da (0.50)
    Pyro'da yanlış alarmı hâlâ indiriyor: %15.4'ten %12.4'e [-4.2, -2.0]; FIgLib'de fark belirsiz, tespit 4.4 puan az.
  - `lgbm_train`'deki 994 yanlış alarmın 487'si gerçek dumana kısmen değiyor: konum hatası, bulut değil.

### 2026-12-22 gece · Hafıza: zayıf kutular ve piksel değişimi (#37, K29)
- **Durum:** geçerli, ama son sayılar değil: 1024 piksellik YOLO ile yeniden ölçüldü (2026-12-23 kaydı).
- **Commit:** `ozellik/piksel-degisimi` dalı; YOLO 2026-12-21 koşusundan
- **Komut:** `python src/memory.py`. Zayıf kutular Colab'de (işlemci), piksel değişimi kayıtlı 160×160 kırpıntılardan
  hesaplandı; bundan sonra `--collect` ikisini de üretir.
- **Tam çıktı:** [loglar/2026-12-22_hafiza_zayif_kutu_piksel.txt](loglar/2026-12-22_hafiza_zayif_kutu_piksel.txt)
- **Sonuç:** (sınama siteleri: 16 site, 107 yangın; `budget`: yanlış alarm veren dizi en çok %10, eşikler ayar sitelerinden)
  ```
  yöntem          eşik   yanlış alarmlı dizi   yanlış alarmlı kare   sonra alarm veren kare   10 dk   40 dk
  yolo_tuned      0.58                 0.094                 0.048                    0.234   0.355   0.598
  memory_hold     0.29                 0.113                 0.033                    0.382   0.514   0.738
  memory_weak     0.27                 0.132                 0.035                    0.414   0.514   0.710
  memory_full     0.18                 0.104                 0.044                    0.451   0.579   0.766

  memory_full - yolo_tuned, siteler çekilerek %95 aralık
    yanlış alarmlı dizi      +0.009 [-0.065, +0.088]   fark belirsiz
    10 dakikada bulunan      +0.224 [+0.156, +0.310]   sıfırdan ayrılıyor
    40 dakikada bulunan      +0.168 [+0.079, +0.279]   sıfırdan ayrılıyor
  ```
- **Yorum:**
  - Aynı yanlış alarm düzeyinde 10 dakikada bulunan yangın %35.5'ten %57.9'a çıkıyor.
  - Farkın tam büyüklüğü YOLO noktasının yerine duyarlı: YOLO eğrisi bu bölgede dik, dizi payı %10.4 olunca
    10 dakikada bulunan %43'e kadar çıkıyor. Raporda eğri de gösterilecek.
  - `as_yolo` ayarında (daha çok yanlış alarm) piksel şartı ek kazanç vermiyor; kazanç sıkı eşiklerde.
  - Opaklık artışı ayırt etmedi, öğrenen küçük modeller basit kuralı geçemedi (ikisi de ayar sitelerinde ölçüldü).
  - Bilinen zayıflık: YOLO büyüyen dumanda güvenini kaybederse alarm düşüyor ve hafıza dumanı "eski" sayıyor
    (20241007_Posta3Fire, 33. dakika; alarm 9. dakikada başlamıştı). Alarmı bir iki kare boşlukta da açık tutmak ayar
    sitelerinde ölçüldü: ilk alarm süreleri değişmedi, yanlış alarmlı kare biraz arttı; eklenmedi.

### 2026-12-22 akşam · Kamera hafızası (#37, K28)
- **Durum:** geçerli. CNN doğrulayıcı (#36) ya da 1280 girdi eklenirse adaylar değişir ve yeniden koşulur.
- **Commit:** `ozellik/kamera-hafizasi` dalı; girdi bir alttaki koşunun `test_predictions.csv` dosyası
- **Komut:** `python src/memory.py`
- **Ayar:** hafıza 3 kare; eşik 17 ayar sitesinde seçildi, sonuç 16 sınama sitesinden okunur
- **Çalıştıran ve ortam:** yerel, GPU gerekmez (kayıtlı tahminler üzerinde)
- **Tam çıktı:** [loglar/2026-12-22_kamera_hafizasi.txt](loglar/2026-12-22_kamera_hafizasi.txt)
- **Sonuç:** (sınama siteleri: 16 site, 107 yangın; tutuşmadan önce 733 kare)
  ```
  yöntem                eşik   yanlış alarmlı kare   yanlış alarmlı dizi   sonra alarm veren kare   10 dk   40 dk
  yolo_tuned            0.32                 0.184                 0.377                    0.476   0.673   0.813
  yolo_hold             0.32                 0.226                 0.377                    0.553   0.673   0.813
  memory                0.18                 0.055                 0.274                    0.157   0.607   0.850
  memory_hold           0.18                 0.091                 0.274                    0.466   0.645   0.860

  memory_hold - yolo_tuned, siteler çekilerek %95 aralık
    yanlış alarmlı kare      -0.093 [-0.165, -0.017]   sıfırdan ayrılıyor
    yanlış alarmlı dizi      -0.104 [-0.204, -0.011]   sıfırdan ayrılıyor
    sonra alarm veren kare   -0.010 [-0.070, +0.050]   fark belirsiz
    10 dakikada bulunan      -0.028 [-0.103, +0.058]   fark belirsiz
    40 dakikada bulunan      +0.047 [-0.016, +0.116]   fark belirsiz
  ```
- **Yorum:**
  - Sınama sitelerinde yanlış alarmlı kare 135'ten 67'ye indi; bulunan yangınlarda belirgin bir fark yok.
    Ayarlı YOLO'ya karşı ilk belirgin kazanç budur.
  - Nedeni: ayarlı YOLO'nun tutuşma öncesi yanlış kutularının %84'ü (320'nin 269'u, 33 sitenin hepsi)
    daha önceki bir karede de aynı yerdeydi.
  - Sürdürme olmadan (`memory`) büyüyen duman kendi hafızasıyla susuyor: tutuşmadan sonra alarm veren
    kare %47.6'dan %15.7'ye düşüyor. Sürdürme bunu geri getiriyor.
  - İlk 5 dakikada hafızalı sistem biraz geride (0.514'e karşı 0.458), aralık sıfırı içeriyor.
  - FIgLib'de kutu yok: tutuşmadan sonra sabit bir tepeye verilen alarm da tespit sayılıyor. Bu YOLO'nun
    lehine.
  - Kural ilk test sonuçları görüldükten sonra eklendi. Sürdürmesiz sürüm sınama sitelerinde birkaç
    eşikle ölçüldü, sürdürme ondan sonra ayar sitelerine bakılarak eklendi. Raporda ikisi de yazılacak.

### 2026-12-22 akşam · 38 özellik, iletim haritasıyla (#12, #18–#23)
- **Durum:** geçerli, ama son sayılar değil: #36 ya da 1280 girdi eklenirse yeniden koşulacak.
- **Commit:** `df2620e` (çıktıda commit satırı yok; 38 özellik ve `verifier_equal_recall` bu sürümde geldi)
- **Komut:** `dip_features.py`, `train_lgbm.py --ablation`, `evaluate.py`, `plots.py`, `visualize.py` (iki karar
  kuralıyla), `failures.py`, `uncertainty.py`, `feature_check.py --module haze` ve `--module sky`
- **Ayar:** varsayılan; adaylar 2026-12-21 YOLO koşusundan
- **Çalıştıran ve ortam:** Arhan, Colab
- **Tam çıktı:** [loglar/2026-12-22_stage2_38_ozellik.txt](loglar/2026-12-22_stage2_38_ozellik.txt)
- **Sonuç:** (seçilmiş satırlar)
  ```
  Main verifier: drop_geometry (out-of-fold box F1 0.7358, AUC 0.7482; yolo_conf AUC 0.7553)
  Cascade: keep if yolo_conf >= 0.32 or prob >= 0.5
  Equal recall: keep if prob >= 0.21

  test                      TP    FP    FN       P       R      F1  FAR FIgLib  FAR Pyro  tespit FIgLib
  yolo_low                1300  1814   749  0.4175  0.6345  0.5036      0.3792    0.5369         0.6689
  yolo_tuned (0.32)       1027   776  1022  0.5696  0.5012  0.5332      0.1589    0.3353         0.4742
  rule_horizon            1001   700  1048  0.5885  0.4885  0.5339      0.1400    0.3014         0.3940
  verifier_main (0.17)    1226  1316   823  0.4823  0.5983  0.5341      0.2560    0.4172         0.5575
  cascade                 1028   776  1021  0.5698  0.5017  0.5336      0.1589    0.3353         0.4742
  verifier_equal_recall   1157  1067   892  0.5202  0.5647  0.5415      0.2100    0.3613         0.5054

  recall 0.50'de doğrulayıcı - YOLO:
      FAR Pyro -0.080 [-0.106, -0.044]   FAR FIgLib -0.031 [-0.059, -0.011]   tespit FIgLib -0.081 [-0.116, -0.052]
  only_haze AUC 0.5620 (iki özellikle 0.571, beşle 0.562)
  ```
- **Yorum:**
  - Kademeli karar ayarlı YOLO'ya indi: test'te yalnızca bir kutu fazla tutuyor. `t_prob` 0.50'ye çıktığı
    için doğrulayıcı neredeyse hiç kutu ekleyemiyor.
  - `verifier_equal_recall` F1'i 0.008 yukarıda ama aralık sıfırı içeriyor [-0.035, +0.043]; FIgLib'de yanlış
    alarmı da artırıyor. Eğitim kulelerinde eşitlenen recall test'te eşit çıkmadı (0.565'e karşı 0.501).
  - İletim haritası tek başına ayırt etmiyor ve genel sonucu iyileştirmiyor. Rapora "denedik, katkısı yok"
    diye girer.
  - Tek kareye bakan doğrulayıcıyla ayarlı YOLO belirgin geçilemedi. K28 bu yüzden eklendi.

- **Aynı recall'da (0.50), ilk YOLO** (tam çıktının "Same recall" tablosu; rapor 6.3 ve slayt 12): ana doğrulayıcı yanlış
  alarmı Pyro'da %33.7'den %25.7'ye (-0.080 [-0.106, -0.044]), FIgLib'de %16.2'den %13.1'e (-0.031 [-0.059, -0.011]) indiriyor.
  FIgLib'de tespit %48.0'den %39.9'a düşüyor.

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
