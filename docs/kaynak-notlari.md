# Kaynak notları

Kodu yazarken okuduğumuz kaynaklar, bizdeki karara nasıl etki ettikleri ve kendi küçük
ölçümlerimiz. Rapordaki kaynakça buradan beslenir. Buradaki ölçümler sonuç tablosuna girmez;
rapora giren sayılar yalnızca `docs/deneyler.md`'den alınır.

## 1. Ufuk çizgisi (`src/features/horizon.py`, #11)

**Fikrin dayanağı.** Bulutu ufka göre ayırmak kule ve İHA görüntülerinde bilinen bir yöntem:

- Çetin ve Günay (2015), US 9,047,515 B2: kamera görüntüsünde gökyüzü ile kara sınırı bulunur;
  gri bölge gökyüzündeyse yok sayılır, karada ya da sınırdaysa alarm adayıdır.
  https://patents.google.com/patent/US9047515
- Abramov ve ark. (2024), *Fire* 7(3), 89: ufkun üstü kırpılınca yangın ve duman tespit
  doğruluğunun yaklaşık %11 arttığını bildiriyorlar. Ufku yerel kontrasttan buluyorlar.
  https://doi.org/10.3390/fire7030089
- Xiong ve Yan (2019), *Journal of Forest Science* 65(4), 150–159: mavi kanalda otomatik eşik
  (sınıflar arası varyans, yani Otsu) ve sütun şeritleriyle ufuk; amaç bulutu elemek. Ufka
  yakın pusun gökyüzüne kaydığını kendileri de yazıyor. https://doi.org/10.17221/82/2018-JFS
- Shen ve Wang (2013), *Int. J. Advanced Robotic Systems* 10: gradyan eşiğini enerji
  fonksiyonuyla seçen gökyüzü bulma. Bulut kenarları gradyan yöntemlerini zorluyor; bizim
  maskede de aynı sorun çıktı. https://doi.org/10.5772/56884

**Bizde çıkan sorun.** İlk sürüm her sütunda yukarıdan inip gökyüzü olmayan ilk pikselde
duruyordu. Dokulu bulut, FIgLib'in tarih yazısı ve anten direği maskede delik açtığı için çizgi
bulutların üstüne kaçıyordu; bulut "zemine değiyor" sayılıyordu.

**Çözüm.** (1) Sütun alttan taranır: ufuk en alttaki gökyüzü pikselinin altıdır. (2) Çizgi,
Otsu eşiğinin parlak tarafında kaldıkça aşağı devam eder; ufka yakın dokulu bulutlar maskede
olmasa da geçilir. (3) `touches_ground` payı iki yönlü: kutunun altı ufkun en fazla %1 üstünde
bitiyorsa değiyor sayılır, çünkü uzak duman tam ufukta başlar ve çizginin kendi hatası da bu
mertebededir.

**Ölçüm (22.12.2026).** `Final/colab'ten gelenler/inceleme_30` içindeki 30 karenin 27'sinde
gerçek ufuk üç sütunda (genişliğin 1/6, 1/2, 5/6'sı) gözle işaretlendi; gece (27), sis (19) ve
sınırı seçilemeyen bir kare (18) dışarıda. Hata, görüntü yüksekliğinin oranıdır. Tasarım kararı
yalnızca test dışındaki 9 kareye bakılarak verildi; kalan 18 kare kontrol içindir.

| Küme | Sürüm | Ufuk bulunan | Ortalama hata | Ortanca hata | Hatası < 0.03 |
|---|---|---|---|---|---|
| Tasarım (9) | #40 (`a19a337`) | 9 | 0.100 | 0.101 | 3 |
| Tasarım (9) | yeni | 9 | 0.026 | 0.009 | 6 |
| Kontrol (18) | #40 (`a19a337`) | 12 | 0.050 | 0.017 | 8 |
| Kontrol (18) | yeni | 16 | 0.015 | 0.011 | 14 |

İşaretler `docs/horizon_points.csv`'de, ölçüm `python scripts/horizon_check.py` ile Colab'de
tekrarlanır. Tablodaki sayılar inceleme kopyalarıyla (yeniden sıkıştırılmış JPEG) alındı; ham
veride küçük farklar çıkabilir. Rapora Colab çıktısı girer.

Sınırlar: işaretleme gözle ve tek kişi tarafından yapıldı (hassasiyet yaklaşık ±0.01). Payın iki
yönlü olması gerektiği üç test karesinde (05, 07, 12) görüldü; pay değeri (%1) değiştirilmedi.
Ufkun hemen altı parlak pusla kaplıysa çizgi yaklaşık 0.05 aşağı kayabiliyor (21, 26). Bulutla
tamamen kaplı iki karede (24, 29) ufuk hâlâ bulunamıyor ve özellikler NaN kalıyor.

## 2. Histogram mesafeleri (`src/features/histogram.py`, #13)

- Swain ve Ballard (1991), *Int. J. Computer Vision* 7, 11–32: renk histogramı, görüş açısı ve
  kısmi örtülme değişse de nesneyi tanıtacak kadar kararlı. https://doi.org/10.1007/BF00130487
- Collins, Liu ve Leordeanu (2005), *IEEE TPAMI* 27(10): nesneyi **hemen çevresindeki** arka
  plandan en iyi ayıran özellik, onu takip etmek için de en iyisidir. Kutu ile halkayı
  karşılaştırma fikri bununla aynı. https://www.cs.cmu.edu/~rcollins/Pub/iccv03.html
- OpenCV `compareHist` belgesi: Bhattacharyya ve simetrik ki-kare (`HISTCMP_CHISQR_ALT`)
  formülleri. https://docs.opencv.org/4.x/d8/dc8/tutorial_histogram_comparison.html

Karar: ton-doygunluk için Bhattacharyya (0–1), gri için simetrik ki-kare (0–4). Düz
`HISTCMP_CHISQR` yalnızca birinci histograma böldüğü için kutu ile halkanın yeri değişince sonuç
da değişir; o yüzden kullanılmadı. Mevcut `surround_v_diff` iki ortalamayı karşılaştırır;
ortalaması aynı, dağılımı farklı bir kutuyu göremez (testi: `tests/test_histogram.py`).

## 3. Eğriler ve aynı recall'da karşılaştırma (`src/plots.py`, #20)

- Davis ve Goadrich (2006), ICML: sınıflar dengesizken PR eğrisi ROC'tan daha bilgilendirici;
  PR uzayında iki nokta arasını düz çizgiyle doldurmak yanlış, çünkü aradaki noktalara
  ulaşılamayabilir. https://doi.org/10.1145/1143844.1143874
- Reinke ve ark. (2021), arXiv:2104.05642: nesne tespitinde gerçek negatif tanımlı olmadığı
  için klasik ROC eğrisi çizilemez. https://arxiv.org/abs/2104.05642
- Serbest yanıtlı ROC (FROC): tıbbi görüntülemede duyarlılığa karşı görüntü başına yanlış
  işaret sayısı çizilir. https://pmc.ncbi.nlm.nih.gov/articles/PMC2041901

Kararlar: (1) İki figür var: kutu düzeyinde PR ve recall'a karşı "dumansız görüntülerin yüzde
kaçında alarm var". İkincisi FROC fikrinin operatör gözüyle hâli. (2) Eğri sık ölçülmüş
eşiklerden geçer (0.02'lik ızgara + yöntemin kendi skorlarının %1'lik dilimleri); tabloya yalnız
**ölçülmüş** eşikler girer, ara değer hesaplanmaz. (3) Yöntemler aynı recall'da karşılaştırılır;
kademeli kararın recall'u da bir hedef olarak eklenir, sunumun ana cümlesi buradan çıkar.

## 4. Özellik önemi ve SHAP (`src/plots.py`, #21)

- Lundberg, Erion ve Lee (2018), arXiv:1802.03888: gain gibi yaygın önem ölçüleri tutarsız
  olabilir (özelliğin etkisi artarken puanı düşebilir); SHAP değerleri tutarlıdır ve ağaçlar için
  hızlı hesaplanır, LightGBM'e de eklenmiştir. https://arxiv.org/abs/1802.03888

Karar: gain da SHAP da verilir. SHAP için `pred_contrib=True` yeter, yeni kütüphane yok. Tabloya
bir de `direction` sütunu konur: özelliğin değeri ile SHAP katkısı arasındaki sıra korelasyonu
(+1'e yakın: yüksek değer dumana iter; −1'e yakın: yanlış alarma iter). Önem, nedensellik demek
değildir ve birbirine benzeyen özellikler payı aralarında bölüşür; bu yüzden ablasyonla birlikte
okunur. Demodaki "neden?" penceresi aynı değerleri tek kutu için gösterir.

## 5. Kural tabanlı baz çizgisi (`rule_horizon`, #35)

Çetin ve Günay'ın (bölüm 1) kuralının sade hâli: ayarlı YOLO'nun kutularından alt kenarı ufkun
belirgin biçimde üstünde bitenler atılır. Ufuk bulunamazsa kutu tutulur. Öğrenme yoktur; bu satır,
öğrenen doğrulayıcının basit bir kurala ne kattığını gösterir.

## 6. Kule bazlı güven aralığı (`src/uncertainty.py`)

- MacKinnon, Nielsen ve Webb (2022), arXiv:2205.03285: veri kümelere ayrılıyorsa gözlemler değil
  kümeler yeniden örneklenir. Güvenilir sonuç için sabit bir küme sayısı eşiği olmadığını, küme
  büyüklükleri dengesizse etkin sayının daha da düştüğünü yazıyorlar.
  https://arxiv.org/abs/2205.03285

Karar: Pyro-SDIS kuleleri ve FIgLib siteleri kendi içlerinde yeniden çekilir, bütün yöntemler aynı
çekilişte hesaplanır (eşleştirilmiş fark). 8 test kulesinden ikisi görüntülerin çoğunu tuttuğu için
aralık yaklaşıktır; "fark var" demek için kule bazlı tabloya da bakılır.

## 7. İletim haritası (`src/features/haze.py`, #12)

- He, Sun ve Tang (2009, CVPR; 2011, TPAMI): pus modeli `I = J·t + A·(1 − t)`. Pussuz bir dış mekân
  karesinde her küçük bölgede en az bir renk kanalı çok koyudur; pus bu değeri yükseltir ve `t` buradan
  tahmin edilir. `omega = 0.95`, 15×15 pencere ve "en parlak %0.1" makaledeki değerlerdir. Varsayımın
  gökyüzünde ve beyaz yüzeylerde tutmadığını kendileri de yazıyorlar.
  https://doi.org/10.1109/CVPR.2009.5206515 · https://doi.org/10.1109/TPAMI.2010.168

Karar: guided filter ile inceltme yok, çünkü haritanın kutu içindeki ortalaması alınıyor. Gökyüzü hep
"puslu" çıktığı için kutu, çevresindeki halkayla da karşılaştırılıyor (`trans_diff_ring`).

Kendi kontrolümüz (30 gerçek kare): arazi yüksek, gökyüzü ve bulut düşük iletimli; uzak sırtlar
yakındakilerden daha düşük. Beyaz çatılar da düşük iletimli çıkıyor, bu beklenen bir hata. Görüntü başına
yaklaşık 25 ms.

## 8. Yapılmayan ama okunan fikirler

- **Zamansal süreklilik.** 22.12.2026'da kapsama alındı ve yazıldı: `src/memory.py`, DESIGN.md bölüm 5.6 ve K28.

## 9. Kamera hafızası (`src/memory.py`, #37)

- Dewangan ve ark. (2022), SmokeyNet: FIgLib'i tanıtan makale. Sabit kameranın ardışık karelerini öğrenen
  bir ağla (CNN, LSTM ve görüntü dönüştürücü) birlikte kullanır. https://arxiv.org/abs/2112.08598
- arXiv:2311.10116: şimdiki kareyi iki dakika önceki kareyle birleştirip ağa verir.
  https://arxiv.org/abs/2311.10116

Zaman bilgisini ilk kullanan biz değiliz; bizim farkımız eğitim gerektirmeyen, dedektörün kutuları
üzerinde çalışan ve açıklanabilen bir kural olması. Sonuçlarımız o makalelerdekilerle doğrudan
karşılaştırılamaz: kareler, bölmeler ve ölçüler farklı.

## 10. Bu işte normal başarı ne? (22.12.2026 taraması)

FIgLib'de kare düzeyinde sonuçlar. Hepsi FIgLib'in kendi kareleriyle eğitilmiş; bizim YOLO FIgLib'i hiç görmedi.

| Sistem | Doğruluk | F1 | Kesinlik | Recall |
|---|---|---|---|---|
| SmokeyNet, 2 kare (arXiv:2112.08598) | %83.5 | %82.6 | %89.8 | %76.5 |
| Faster R-CNN, tek kare (aynı makale) | %71.6 | %66.9 | %81.3 | %56.9 |
| İnsan, 62 görüntü (aynı makale) | %78.5 | %82.8 | %93.5 | %74.4 |
| Bizim ayarlı YOLO (22.12 koşusu, bütün kareler) | %65.8 | %58.1 | %74.9 | %47.4 |

- **Başka veriye geçince düşüş normal.** Umirzakova ve Muksimova (2026), Sensors 26(19):6020: FIgLib'de eğitilen
  YOLO11, PyroNear-2025'te %63.8, SKLFS-WildFire'da %59.5 recall veriyor.
- **Olay düzeyi.** ecoevorxiv 11915: 170 bin kareyle (FIgLib 2016–2021 dahil) eğitilen RT-DETR-L, 2023–2025'in 144
  dizisinden 111'inde dumanı buluyor (%77), ortalama 7.0 dakikada; 6 yanlış alarm.
- Pyronear'ın yayımladığı YOLO11s 1024 piksel ve 50 epoch ile eğitilmiş (bizimki 640 ve 25).
  https://huggingface.co/pyronear/yolo11s_sensitive-detector
- **Zaman bilgisi işe yarıyor.** PyroNear2025 (arXiv:2402.05349): çok düşük eşikli (0.01) dedektörün kutularını
  art arda karelerle doğrulamak recall'u 0.775'ten 0.853'e çıkarıyor, kesinlik 0.805'ten 0.793'e iniyor.
  Pyronear'ın yeni modeli kutuları zamanda bağlayıp DINOv2 ile sınıflandırıyor.
- **Klasik arka plan çıkarma da katkı veriyor.** SmokeyNet'in küçük sürümüne MOG2 kanalı eklenince F1 80.7'den
  82.7'ye çıkıyor.
- Sensors 2026 makalesinin dört işareti: beklenenden sapma, opaklık artışı, hareket tutarlılığı, kalıcılık.

Bizim sayılarla bire bir karşılaştırma yapılamaz: test dizileri, kare aralığı (bizde yaklaşık 4 dakika) ve
eğitim verisi farklı.
