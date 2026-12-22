# AGENTS.md

Yapay zekâ ajanları (Claude Code, Codex, Cursor vb.) için talimatlar. İnsanlar için kılavuz:
[KURULUM.md](KURULUM.md).

## Proje

COMP 4360 final projesi, "Duman mı Bulut mu". Kule kamerası görüntülerinde YOLO11s düşük
eşikle duman adayları üretir; her aday kutu klasik görüntü işleme özellikleri ve LightGBM ile
"gerçek duman / yanlış alarm" diye doğrulanır. Kamera hafızası (`src/memory.py`)
öncesinde de aynı yerde duran şey için alarm verilmesini önler. Teslim 23.12.2026 23:59, sunum 24.12.2026.

## İşe başlamadan önce oku

1. [DESIGN.md](DESIGN.md): bölüm 12 (çalışma kuralları), 1, 3, 9, 10 ve sana verilen işin
   bölümü. Hangi bölüm olduğu, bölüm 8'deki tablonun "Tasarım" sütununda yazar.
2. [KURULUM.md](KURULUM.md): "Yapılmayacaklar" ve "Ajanlar için notlar".

## Kurallar

- İnsan açıkça istemedikçe **commit ve push yapma**. `ozellik/<kısa-ad>` dalında çalış,
  değişiklikleri bırak; insan inceleyip kendi atar.
- Sana verilen issue'nun kapsamında kal. Kendi başına iş seçme, kapsamı genişletme, issue
  durumunu değiştirme. Kapsam belirsizse sor.
- Şunları izinsiz değiştirme: `splits/manifest.csv`, `scripts/make_splits.py`, `.gitignore`,
  `notebooks/colab_runner.ipynb`, `src/config.py`'deki sabitler.
- DESIGN.md bölüm 10'daki açık kararlarda kendi başına seçim yapma; sor.
- Veri seti ve model ağırlıkları repo'da yok. Testleri sentetik görüntülerle yaz. Tam veri
  üzerindeki koşuları insan Colab'de yapar: ona çalıştıracağı komutu ve bakacağı çıktıyı söyle.
- Çalıştırmadığın bir deneyin sonucunu yazma. Rapora girecek sayılar yalnızca
  `docs/deneyler.md`'den alınır (DESIGN.md bölüm 6.8).
- Token, API anahtarı ya da kişisel veri yazma, yazdırma, commit etme.
- Kod ve kod yorumları İngilizce; ekip belgeleri ve commit mesajları Türkçe.
- Yeni bağımlılık eklemeden önce sor. Dosya yolları yalnızca `src/config.py` üzerinden.
- Tasarımı değiştiren iş DESIGN.md'yi de günceller.

Ayrıntı ve gerekçeler DESIGN.md'dedir. Bu dosya ile DESIGN.md ayrışırsa DESIGN.md geçerlidir.

## Komutlar

```
pip install numpy pandas opencv-python-headless scikit-image scikit-learn lightgbm pyarrow tqdm requests pytest
python -m pytest -q
```

İlk satır testler için yeten hafif kurulumdur (YOLO ve torch olmadan). Her değişiklikten sonra
testler geçmeli; yeni davranış için test eklenir. Importlar `src/` ve `scripts/` köklüdür
(`pytest.ini`), örnek: `from config import DATA_DIR`.

## Bitirirken

Kısa bir özet yaz: ne değişti, hangi testler eklendi, insanın Colab'de neyi çalıştırıp neye
bakması gerektiği, DESIGN.md'de güncellenen ya da güncellenmesi gereken yer.
