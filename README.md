# TechnicalBookTranslator-TR

İngilizce, Almanca, Çince ve Japonca teknik PDF kitapları (elektrik, elektronik, makine, mekatronik,
programlama, imalat/kalıphane) sayfa düzenini, formülleri, kod bloklarını ve şekilleri bozmadan
**Türkçeye** çeviren modüler bir Python paketi.

Metin düz metne dökülüp yeniden dizilmez: her metin bloğu PDF'teki kutusunda (bbox) değiştirilir,
şekiller ve vektörler olduğu gibi kalır. Çıktı tek dilli PDF ya da yan yana çift dilli PDF
(solda orijinal, sağda Türkçe) olarak üretilir.

> **Durum:** **v1.6.0** — Faz 1 (CLI) ve Faz 2 (OCR, yerel Web arayüzü, otomatik sözlük,
> tablo ve görsel içi metin çevirisi) + hız ve kalite optimizasyonları + **çoklu kaynak dil
> (en / de / zh / ja: İngilizce / Almanca / Çince / Japonca) ve imalat alanı** + **profesyonel `Baslat.bat`, önbellek/disk
> temizliği (`techbook-tr clean`) ve kapsamlı kararlılık/güvenlik düzeltmeleri** tamamlandı ✅.
> `Baslat.bat` (Windows tek tık, Flash Attention + temiz kapanış), `techbook-tr web` ve
> `techbook-tr translate` ile uçtan uca dijital ve taranmış PDF çevirisi hazır.

## Özellikler

| Katman | Ne yapar | Durum |
| --- | --- | --- |
| `schemas` | Katmanlar arası veri sözleşmeleri (Pydantic v2): `DocumentIR`, blok/satır/span, çeviri birimleri, sözlük, inceleme ve QA kayıtları | ✅ |
| `ingestion` | PDF analizi, blok tipleme, okuma sırası, şekil/tablo bölgeleri, alan profilleri | ✅ |
| `protection` | Formül, kod, URL, referans ve birimleri yer tutucularla maskeleme; çeviri sonrası bütünlük denetimi | ✅ |
| `glossary` | Terim çıkarımı, alan başına kalıcı onaylı terim listesi (seed glossary), harici inceleme paketi, paket bazlı terim eşleştirme | ✅ |
| `translation` | 2 geçişli çeviri (sözlük + bağlam), 400–600 kelimelik etiketli paketler, onarım | ✅ |
| `reconstruction` | Türkçe metni bbox'a yerleştirme, font yedekleme, taşmada otomatik sığdırma, checkpoint'li akış | ✅ |
| `media` | Gömülü ve taranmış diyagram/şekil/CAD çizimlerindeki açıklamaları görselde çevirme (`--translate-images`, EN/ZH/JA): RapidOCR ile tespit, arka plan temizleme, Türkçe basım, bozuk fontlu vektör bölge kurtarma | ✅ |
| `qa` | Kalite kapıları, orijinal ↔ çıktı piksel farkı, `qa_report.json` + `qa_report.html`, `needs_review.json`, `--resume` | ✅ |
| `web` | Yerel FastAPI web arayüzü (`techbook-tr web`): canlı SSE takip, sözlük/inceleme editörü, açık/koyu tema, depolama & önbellek temizliği (`techbook-tr clean`) | ✅ |

### Ingestion
- PyMuPDF ile satır/span çıkarımı. Harf aralıklı başlıklar ("U N I T 1"), kerning kaynaklı
  sahte boşluklar ("c ontroller") ve küçük puntolu kesirler (2½) düzeltilir.
- Blok türleri: başlık, paragraf, madde, altyazı, formül, sözel formül, kod, şema etiketi,
  şekil yazısı, tablo, dizin girdisi, telif, sayfa numarası, üst bilgi.
- Çevrilmeyenler: ≤4 karakterli klemens kodları (L1, T2, OL), 5 pt altı telif satırları, dikey
  yazılar, kod blokları, tablolardaki sayı/birim/parça kodu hücreleri (tablo başlık ve açıklama
  hücreleri çevrilir: bkz. "Tablo hücresi çevirisi").
- Sütun algılama, sarmalamalı paragraflar için satır bantları (`line_bands`), dizin sayfaları,
  kesirli denklemlerin doğrusal metni ("(a − b) / (c) × 100").
- Alan profilleri: `electrical`, `electronics`, `mechanical`, `mechatronics`, `programming`,
  `manufacturing` (İmalat ve Kalıphane; v1.3.0) (etiket, değer, birim ve çağrı kalıpları).
  Kitaba göre daraltılabilir.

### Protection
- Öncelik: URL > kod/komut > referans > matematik > birim.
- Birimler **yalnızca önünde sayı varken** ve büyük/küçük harf duyarlı maskelenir
  (`4.7 kΩ`, `250 MPa`, `Ø12`, `±0.05 mm`); "in the motor" veya "A motor" asla maskelenmez.
  Sözel birimler (pounds, inches, foot-pounds) çeviriye bırakılır.
- "Figure 1-7" gibi referanslar korunur ve geri konurken "Şekil 1-7" olarak yazılır.
- Kalın/italik vurgular `<b>`/`<i>` etiketleriyle taşınır.
- `IntegrityValidator`: yer tutucular, stil etiketleri ve yer tutucu dışındaki **tüm sayılar**
  kaynak ↔ hedef arasında çoklu küme olarak karşılaştırılır (`0.05` = `0,05`). Kaybolan sayı
  hatadır.

## Mimari

```
PDF ─► ingestion ─► DocumentIR ─► protection ─► translation ─► reconstruction ─► PDF (TR / çift dilli)
                      │               ▲              │
                      └── glossary ───┘              └──► qa (needs_review.json)
```

```
src/techbook_tr/
  config.py          ayarlar ve LLM profilleri (TECHBOOK_ önekli ortam değişkenleri)
  schemas/           veri sözleşmeleri
  domains/           alan profilleri ve kuralları
  ingestion/         PyMuPDF backend, blok tipleme, okuma sırası, şekiller
  protection/        desenler, maskeleme, bütünlük doğrulama
scripts/
  inspect_ir.py      blok listesi + renkli kutu çizimleri (PNG)
  inspect_mask.py    maskeli metinler ve yer tutucular
  dump_raw.py        bir sayfa bölgesinin ham PyMuPDF verisi (tanı)
tests/
  fixtures/          sentetik test kitabı üreticisi (6 sayfa)
  unit/, integration/
```

## Hızlı kurulum (tek komut)

Windows 10/11, PowerShell. Git ve Python 3.12+ kuruluysa (`winget install Git.Git Python.Python.3.12`):

```powershell
git clone https://github.com/MuhammedEminKilinc/TechnicalBookTranslator-TR.git; cd TechnicalBookTranslator-TR; powershell -ExecutionPolicy Bypass -File .\kurulum.ps1
```

`kurulum.ps1` `.venv` oluşturur, paketi web arayüzüyle kurar ve sürümü doğrular. Sonra
`.\Baslat.bat` ile arayüzü açın (LLM'siz deneme için `.\Baslat.bat --demo`). Yerel modeli de
indirmek için betiği `-Model` ile çalıştırın (`ollama pull qwen3:8b`). Adım adım kurulum aşağıdadır.

## Ekran görüntüleri

Görüntüler LLM'siz demo modunda (`techbook-tr web --fake`), sentetik örnek kitapla alınmıştır;
"Son çevrilen" satırındaki metin demo çıktısıdır, gerçek çeviri kalitesini göstermez.

![Yeni çeviri ekranı: PDF yükleme, alan, kaynak dil, çıktı modu ve sözlük seçenekleri](docs/screenshots/yeni-ceviri.png)

![Canlı takip: 5 aşamalı ilerleme, kalite puanı ve QA özeti](docs/screenshots/canli-takip.png)

## Kurulum (adım adım)

Aşağıdaki adımlar Windows 10/11 (PowerShell) içindir; Linux/macOS komutları her adımın
altında verilmiştir. Proje **Python 3.12** ile ve **yalnızca kendi `.venv` sanal ortamında**
çalışır; başka projelerin sanal ortamlarını kullanmayın.

### 1. Python 3.12'yi kurun

Bilgisayarda birden fazla Python olabilir; önemli olan 3.12'nin bulunması.

```powershell
winget install Python.Python.3.12
py -3.12 --version          # Python 3.12.x yazmalı
```

Linux/macOS: `python3.12 --version` (yoksa dağıtımın paket yöneticisi, `pyenv` veya python.org).

### 2. Git'i kurun ve repoyu indirin

```powershell
winget install Git.Git
cd <calisma_klasoru>
git clone https://github.com/MuhammedEminKilinc/TechnicalBookTranslator-TR.git
cd TechnicalBookTranslator-TR
```

### 3. Proje sanal ortamını (`.venv`) oluşturun ve etkinleştirin

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version            # (.venv) içinde Python 3.12.x
```

PowerShell betik çalıştırmayı engellerse bir kez şunu çalıştırın, sonra etkinleştirmeyi tekrarlayın:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Linux/macOS:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### 4. Paketi ve geliştirme bağımlılıklarını kurun

```powershell
python -m pip install --upgrade pip
pip install -e ".[dev]"
# Web arayüzü için (FastAPI + Uvicorn; Redis/Docker/Node gerekmez):
pip install -e ".[dev,web]"
```

### 5. Kurulumu testlerle doğrulayın

```powershell
pytest -q
```

Tüm testler geçmeli (gerçek kitap testleri kitap verilmediği için "skipped" görünür).

### 6. (İsteğe bağlı) Gerçek kitapla test

Telifli kitaplar repoya girmez; `books/` klasörü `.gitignore` içindedir.

```powershell
mkdir books
# PDF'i (veya birkaç sayfalık kesitini) books\ içine kopyalayın, sonra:
$env:TECHBOOK_REAL_BOOK = "books\ornek_kitap.pdf"
pytest tests/integration/test_real_book.py -v -s
python scripts/inspect_ir.py books\ornek_kitap.pdf --out books\inspect
```

Linux/macOS: `TECHBOOK_REAL_BOOK=books/ornek_kitap.pdf pytest tests/integration/test_real_book.py -v -s`

### 7. (Adım 5'ten itibaren) Yerel model: Ollama + qwen3:8b

```powershell
winget install Ollama.Ollama
ollama --version
ollama pull qwen3:8b
ollama run qwen3:8b "Merhaba" --think=false     # kısa deneme
ollama ps                                       # PROCESSOR sütunu 100% GPU olmalı
```

Varsayılan profil `local` olduğu için ek ayar gerekmez (açıkça seçmek için
`$env:TECHBOOK_PROFILE = "local"`).

8 GB VRAM'de `qwen3:8b` yaklaşık 5,6 GB kullanır. `ollama ps` CPU'ya taşma gösteriyorsa diğer
GPU kullanan uygulamaları kapatın.

### 8. (İsteğe bağlı) API profili

```powershell
$env:ANTHROPIC_API_KEY = "..."        # anahtarı repoya veya dosyaya yazmayın
$env:TECHBOOK_PROFILE = "api"
```

### 9. (İsteğe bağlı) Taranmış PDF: bölge tespiti + OCR ekleri

OCR (RapidOCR, ONNX) CPU'da çalışır ve VRAM'e dokunmaz. DocLayout-YOLO, CUDA destekli PyTorch
ister; yeni nesil NVIDIA GPU'larda (sm_120) PyPI'deki Windows torch'u CPU sürümüdür, bu yüzden önce
CUDA index'inden kurun:

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install -e ".[layout,ocr]"
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

DocLayout-YOLO kurulu değilse taranmış sayfalar bölge tespiti olmadan tam sayfa OCR ile okunur
(uyarı verilir; şekiller korunmaz, iki sütun ayrımı zayıftır). Model ağırlığı ilk kullanımda
Hugging Face'ten indirilir.

### Sorun giderme

| Belirti | Çözüm |
| --- | --- |
| `py -3.12` bulunamıyor | 1. adımı tekrarlayın, terminali kapatıp açın |
| `Activate.ps1` çalışmıyor | 3. adımdaki `Set-ExecutionPolicy` komutu |
| `python --version` 3.12 değil | `.venv` etkin değil; `.\.venv\Scripts\Activate.ps1` |
| Türkçe karakterler konsolda bozuk | `$env:PYTHONIOENCODING = "utf-8"` |
| `ollama ps` CPU gösteriyor | GPU'yu kullanan diğer uygulamaları kapatın; daha küçük model deneyin |

## Kullanım (geliştirme araçları)

```bash
# Bir PDF'in blok analizini incele
python scripts/inspect_ir.py kitap.pdf --out inspect --pages 0,1,2

# Maskelenmiş metinleri ve yer tutucuları incele
python scripts/inspect_mask.py kitap.pdf --out inspect --domains electrical,electronics

# Bir sayfa bölgesinin ham verisini dök
python scripts/dump_raw.py kitap.pdf --page 5 --clip 40,340,500,400 --chars --drawings
```

### Terim sözlüğü (Adım 4)

```bash
# 1) Adayları çıkar (LLM'siz), alan tohum sözlükleriyle glossary.json kur, inceleme paketi üret
techbook-tr glossary kitap.pdf --domain electrical,mechanical --out glossary.json --pack inceleme.md

# 2) inceleme.md içeriğini harici bir sohbete yapıştır, dönen JSON'u onayli.json olarak kaydet
techbook-tr glossary kitap.pdf --domain electrical,mechanical --out glossary.json --glossary onayli.json

# 3) (isteğe bağlı) kalan yeni terimleri yerel modelle çevir (Ollama qwen3:8b açık olmalı)
techbook-tr glossary kitap.pdf --domain electrical,mechanical --out glossary.json --translate
```

- Adaylar: dizin (`INDEX_ENTRY`), başlık, şekil yazısı, gövdedeki sık 1–3 kelimelik tamlamalar, sayıdan sonraki birim kısaltmaları (`ft`, `hp`, `lb-ft`).
- Tohum sözlükler `src/techbook_tr/glossary/seeds/<alan>.json` (kilitli, onaylı) + kalıcı kişisel tohum sözlüğünüz (aşağıda). LLM'e giden en fazla terim `--max-terms` (varsayılan 150).
- Kilitli/insan onaylı terimleri LLM asla değiştirmez; LLM yalnızca karşılığı olmayan yeni terimleri küçük partilerle görür.

### Otomatik kitap sözlüğü, onaylı duraklatma ve kalıcı kişisel sözlük (Faz 2 Adım 4)

```powershell
# Karşılıksız yeni terimleri (en çok 150) çeviriden önce yerel modelle otomatik çevir
techbook-tr translate kitap.pdf --auto-glossary --max-glossary-terms 150

# Analiz + sözlükten sonra dur; glossary.json'u inceleyip düzeltin, sonra çeviriyi başlatın
techbook-tr translate kitap.pdf --auto-glossary --pause-after-glossary
techbook-tr translate kitap.pdf --resume          # bayraksız --resume = sözlük onaylandı

# Kitapta onayladığınız (kilitli) terimleri kalıcı kişisel sözlüğe kaydet
techbook-tr glossary kitap.pdf --domain electrical --out .techbook_tr\kitap\glossary.json --save-seed
```

- **Otomatik sözlük (`--auto-glossary`, web'de "Otomatik kitap sözlüğü"):** `glossary` aşamasında
  `extractor.py`'nin bulduğu ve tohum/onaylı sözlükte karşılığı olmayan terimler, puana göre en
  önemli `--max-glossary-terms` (varsayılan 150) tanesi, `LLMTermTranslator` ile (local profilde
  `qwen3:8b`, 15'erli partiler) çevrilip `glossary.json`'a `extracted` kökenli olarak eklenir.
  Her parti ilerleme yayınlar (`Sözlük: 60 / 150 yeni terim çevriliyor…`). Durdur/kesinti olursa
  ara sözlük `glossary.partial.json`'da kalır; `--resume` yalnızca kalan terimleri çevirir.
  Önceden kurulmuş (ör. elle düzenlenmiş) bir `glossary.json`'a `--resume --auto-glossary`
  verilirse mevcut terimlere dokunulmaz, yalnızca eksikler eklenir.
- **Sözlük onayında duraklatma (`--pause-after-glossary`, web'de "Çeviriden önce sözlüğü
  incele"):** analiz + sözlük bitince iş durur. CLI'da `glossary.json` yolunu yazdırıp çıkar;
  web'de iş "Sözlük onayı bekliyor" (`awaiting_glossary`) durumuna geçer, Sözlük sekmesinde
  terimleri düzeltip **"Onayla ve Çeviriye Başla"**ya basınca çeviri `--resume` ile başlar
  (analiz ve sözlük yeniden yapılmaz).
- **Kalıcı kişisel tohum sözlük:** proje kaynak kodunun dışında, `~/.techbook_tr/seeds/<alan>.json`
  (Windows: `%USERPROFILE%\.techbook_tr\seeds`). `load_seeds` paket tohumlarıyla otomatik
  birleştirir, aynı terimde **sizin karşılığınız kazanır**; bir kitapta onayladığınız terim
  sonraki tüm kitaplarda kilitli tohum olarak gelir. Kaydetme: CLI'da `glossary --save-seed
  [--seed-domain mechanical]` (kitapta kilitli ve tohumdan aynen gelmemiş terimler), web'de
  "★ Onaylıları kalıcı sözlüğe kaydet" veya satırdaki ☆ (tek terim; kitapta da kilitlenir).
  Dizini değiştirmek için `--seed-dir` ya da `TECHBOOK_GLOSSARY__USER_SEED_DIR`.

### Çeviri motoru (Adım 5)

`techbook_tr.translation`: birimler `[b001]` etiketli 400–600 kelimelik paketlere bölünür, önceki 2 çevrilmiş birim ve yalnızca pakette geçen sözlük satırları prompt'a eklenir. `local` profil `ollama_chat/qwen3:8b` ile normal çeviride `think=False`, onarımda `think=True` gönderir. Yanıtlar `.techbook_tr/cache.sqlite` içinde içerik-hash ile önbelleklenir. Yer tutucu, `<b>/<i>`, sayı veya sözlük denetiminden geçemeyen birim hedefli onarıma girer; yine geçemezse orijinal metin korunur ve `needs_review.json`'a yazılır (karar verilen maddeler yeniden çalıştırmada LLM'siz uygulanır).

```bash
pytest -m live -s tests/live   # yerel Ollama qwen3:8b ile kısa canlı test
```

### PDF çevirisi (Adım 6)

```powershell
# Tek dilli; yalnızca 3. sayfa, canlı qwen3:8b, PNG önizleme
techbook-tr translate books\kitap.pdf -o out\kitap_tr.pdf --pages 3 --domain electrical --preview out\png
# Yan yana çift dilli (sol orijinal, sağ Türkçe)
techbook-tr translate books\kitap.pdf -o out\kitap_bi.pdf --bilingual --pages 1-6
# LLM'siz deneme (sahte çevirmen; yerleşimi denetlemek için)
techbook-tr translate books\kitap.pdf -o out\deneme.pdf --fake
```

Seçenekler: `--glossary` (kitap sözlüğü; yoksa tohum sözlükler), `--profile local|api`,
`--keep-all` (seçilmeyen sayfaları da çevrilmeden koy), `--work-dir`, `--resume`,
`--qa-pages` (raporda ayrıca görseli istenen sayfalar), `--preview` (tüm sayfaların PNG'si).
`-o` verilmezse çıktı `<work_dir>/output.pdf` olur.

Yeniden oluşturma kuralları: yalnızca çevrilen span'ler saydam redaction ile silinir
(`fill=False`; PyMuPDF'te `fill=None` beyaz kutu boyar), çizim ve görüntüler korunur. Metin
`line_bands` boyunca sarmalanır, şekillerin üstüne binmez; sığmazsa sırasıyla satır aralığı
(≥1.0) → ölçek (≥0.75, ≥6.5 pt) → komşu boşluğa genişleme uygulanır. Fontlar `assets/fonts/`
(Noto Sans, Noto Serif, JetBrains Mono; SIL OFL 1.1). Serif gövde bloklarında satır aralığı
tabanı 1.15'tir (Noto Serif ğ/ş/ç kuyrukları alt satıra değmesin); 1.0'a yalnızca ölçek ve
genişleme de yetmezse inilir. Kaynak blok tamamen BÜYÜK HARF ise Türkçe çeviri de yer tutucular
dışında Türkçe büyük harfe (i→İ) çevrilir.

### Görsel içi metin çevirisi (Faz 2 Adım 6)

Dijital PDF'lerde gömülü PNG/JPEG diyagram, akış şeması ve teknik şekillerin içindeki İngilizce
açıklamalar (`COOLING FAN`, `INPUT SIGNAL`, `CARBON BRUSH`) görsel çizgileri bozulmadan Türkçeye
çevrilir. Varsayılan **kapalıdır**; web arayüzünde "Görsel içi metinleri çevir" kutusu.

```powershell
techbook-tr translate kitap.pdf --translate-images --pages 41-44 --preview onizleme
```

- **Kapsam:** dijital/karma sayfalardaki gömülü şekil görselleri ve (v1.2.0) taranmış sayfalardaki
  şekil bölgeleri: bölge 300 DPI kırpık olarak yeniden okunur, yalnızca doğal dil etiketleri çevrilir
  (sayı, birim, model kodu ve firma adı dokunulmaz), Türkçe metin serif fontla basılıp kırpık
  sayfaya geri yerleştirilir. Sayfayı kaplayan arka plan taramaları ikinci kez işlenmez.
  Döndürülmüş/aynalı yerleşimli, alfa kanallı ve maske görseller atlanır.
- **Seçici tespit:** RapidOCR (güven ≥ 0,70). Şema/pin/klemens kodları (`R1`, `C4`, `VCC`, `GND`,
  `10k`, `±0.05`, `12V`), tek/iki harfli etiketler, dikey yazılar (yükseklik > 2 × genişlik) ve
  telif damgaları (`©`) dokunulmaz; yalnızca anlamlı doğal dil içeren yatay açıklamalar çevrilir.
  Alt alta hizalı satırlar tek açıklama olarak çevrilir.
- **Temizleme (ek GPU modeli yok):** kutu çevresi tek renkse kenar renginin medyanıyla düz
  doldurma (devre çizgileri bulanmaz); dokulu/fotoğraf arka planda yalnızca metin pikselleri
  `cv2.inpaint(TELEA)` ile onarılır (OpenCV yoksa Pillow/NumPy satır içi harmanlama yedeği;
  `pip install -e ".[media]"`).
- **Basım:** özgün metin rengi metin piksellerinden örneklenir; Noto Sans ile kutuya sığdırılır
  (küçültme, gerekirse bir ek satır). Sığmayan etiket özgün hâlinde kalır ve QA'ya uyarı düşer.
  Görsel `page.replace_image` ile değiştirilir; çizgiler/çerçeveler aynen korunur.
- **Boru hattı:** etiketler `IMAGE_LABEL` bloğu olarak sözlük, koruma, çeviri motoru, ilerleme
  olayları ve `needs_review` akışından geçer; çevrilemeyen etiket görselde özgün kalır (fail-closed).

### Checkpoint, `--resume` ve QA raporu (Adım 7)

Her kitap için çalışma dizini (varsayılan `.techbook_tr\<kitap adı>\`):

```text
ingested.json → glossary.json → translated.json → needs_review.json → output.pdf → qa_report.json/.html
```

```powershell
# İlk çalıştırma (kesilirse translated.json 40 birimde bir kaydedilir)
techbook-tr translate books\kitap.pdf --domain electrical,mechanical
# Kaldığı yerden: yalnızca eksik birimler LLM'e gider (cache.sqlite da kullanılır)
techbook-tr translate books\kitap.pdf --domain electrical,mechanical --resume
# İnceleme özeti / toplu karar (accept | edited | keep_source)
techbook-tr review books\kitap.pdf            # [--accept-all | --keep-source-all]
# QA raporunu LLM'siz yeniden üret (+ istenen sayfaların görselleri)
techbook-tr qa books\kitap.pdf --qa-pages 5,9
```

`--resume` davranışı:

- **needs_review.json** düzenlendiyse (`decision: edited` + `edited_translation`, `accept`,
  `keep_source`) kararlar LLM'e gitmeden uygulanır, PDF ve QA yeniden üretilir.
- **glossary.json** düzenlendiyse değişen terimin eski Türkçe karşılığı çevirilerde yenisiyle
  değiştirilir (ek uyumu güvenliyse ek korunur: "kaymanın" → "akmanın"). Güvenli
  değiştirilemeyen ya da yeni eklenen terimi içeren birimler yalnızca onlar yeniden çevrilir.
- Hiçbir şey değişmediyse tüm adımlar checkpoint'ten gelir (PDF yeniden yazılmaz).
- `--resume` olmadan akış baştan çalışır (LLM önbelleği yine kullanılır).

QA kapıları (`qa/gates.py`): taşma (`OVERFLOW`), çakışma (`OVERLAP`, `FIGURE_COLLISION`),
`MIN_FONT_REACHED`, eksik glif (`TOFU_GLYPH`), yer tutucu/sayı bütünlüğü (çeviride ve çıktı
PDF'inde blok bölgesinde), çevrilemeyen birim (`UNTRANSLATED`), sözlük ihlali ve orijinal ↔
çıktı vektör imzası + metin alanları dışındaki piksel farkı (`GRAPHICS_CHANGED`).
`qa_report.html` tarayıcıda açılır: özet kartları, sorun tablosu, sorunlu sayfaların
çerçeveli önizlemesi (`qa/page_NNNN.png`) ve fark görseli (`qa/diff_NNNN.png`: kırmızı =
eklenen, mavi = silinen).

### Taranmış PDF / OCR (Faz 2 Adım 1)

```powershell
techbook-tr translate "books\ornek_kitap.pdf" --domain electronics --pages 2 --ocr auto
python scripts\ocr_probe.py "books\ornek_kitap.pdf" --pages 2   # bölgeler + bloklar + VRAM
```

- `--ocr auto` (varsayılan): `SCANNED` sayfalar ve metin katmanı görünmez (OCR katmanlı) `MIXED`
  sayfalar OCR hattına gider; vektör sayfalar Faz 1 hattında kalır. `always`: tüm sayfalar,
  `off`: hiçbiri.
- DocLayout-YOLO bölgeleri: `figure`, `table`, `isolate_formula` → `figure_regions` (pikseller
  korunur); `title` → HEADING, `plain text` → PARAGRAPH, `*_caption` → CAPTION, `abandon` →
  RUNNING_HEADER / PAGE_NUMBER. Düşük güvenli ya da kelimesiz sembol satırları (satır içi
  formül) ayrı FORMULA bloğu olur ve korunur. Okuma sırası XY-cut (iki sütun).
- Font boyutu satır mürekkebinin ascender yüksekliğinden, rengi koyu piksellerden tahmin edilir.
- 8 GB VRAM: YOLO ayrı süreçte çalışır, layout bitince süreç kapanır (CUDA bağlamı dahil tüm
  VRAM boşalır); OCR CPU'dadır. Ardından qwen3:8b GPU'nun tamamını kullanır.
- Yeniden basım: taranmış sayfada redaction yerine çevrilen satırlar, bloğun çevresinden
  örneklenen kâğıt rengiyle (beyaz/krem/gri bant) kapatılır ve Türkçe Noto metin basılır.
  Kapatma kutuları korunan bölgelerden ≥1 pt uzakta tutulur: şema ve denklem pikselleri değişmez.
- Ayarlar: `TECHBOOK_OCR__MODE`, `TECHBOOK_OCR__DPI` (300), `TECHBOOK_OCR__ISOLATE_GPU`,
  `TECHBOOK_OCR__MIN_LINE_SCORE` (0.5) …

### Yerel web arayüzü (Faz 2 Adım 3)

Tek komut, harici servis yok: FastAPI + Uvicorn, süreç-içi tek işçili kuyruk, iş kayıtları SQLite.
Windows'ta proje kökündeki **`Baslat.bat`** dosyasına çift tıklayarak Ollama + web arayüzünü +
tarayıcıyı tek seferde açabilirsiniz.

```powershell
pip install -e ".[web]"
techbook-tr web                 # http://127.0.0.1:8000 açılır (Ctrl+C ile kapanır)
techbook-tr web --fake          # LLM'siz demo: arayüzü ve canlı takibi denemek için
techbook-tr web --port 8080 --no-open --data-dir <veri_klasoru>
```

- **Yeni çeviri:** PDF'i sürükleyip bırakın; sayfa aralığı (boş = tümü), alanlar, tek dilli /
  yan yana çift dilli, OCR (`auto | always | off`) ve LLM profili (`local | api`) seçilir.
- **Canlı izleme:** 5 aşamalı adım çubuğu (Analiz/OCR → Sözlük → Çeviri → PDF İnşası → QA; her
  birinin süresi ve alt yüzdesi), ağırlıklı genel yüzde (taranmış sayfa oranına göre aşama
  ağırlıkları), hız ve tahmini kalan süre, her 2 sn'de bir kalp atışı ("Aktif işlem: Paket 18/64 ·
  Sayfa 22 — qwen3:8b yanıtı bekleniyor · Bu adımda: 14 sn · Son sinyal: 1 sn önce"), paket/birim/
  onarım/inceleme sayaçları, son çevrilen birimden bir satırlık canlı önizleme ve zaman damgalı
  olay günlüğü. Akış SSE ile gelir; sayfa yenilense ya da tarayıcı kapanıp açılsa da durum ve son
  olaylar SQLite'tan anında geri yüklenir.
- **Durdur / Kaldığı yerden devam et:** Durdur, aktif paket bittiğinde işi keser (çeviriler her
  paketten sonra `translated.json`'a yazılır); Devam Et `--resume` ile yalnızca eksik birimleri
  LLM'e gönderir. Sunucu kapanırsa yarım işler "Yarım kaldı" olarak işaretlenir.
- **Sözlük ve İnceleme editörü:** `glossary.json` terimleri ve `needs_review.json` maddeleri
  tabloda düzenlenir; "Kaydet ve PDF'i yeniden üret" `--resume` ile LLM'e gitmeden yeniden basar
  (hedefi değişen terimler kilitlenir, kökeni `human` olur). Onaylı terimler ★ ile kalıcı kişisel
  sözlüğe kaydedilir (bkz. Faz 2 Adım 4).
- **Otomatik sözlük ve onay:** yeni iş formunda "Otomatik kitap sözlüğü" + "En fazla terim" ve
  "Çeviriden önce sözlüğü incele"; işaretliyse iş sözlükten sonra "Sözlük onayı bekliyor"
  durumunda durur, "Onayla ve Çeviriye Başla" ile sürer.
- **Çıktılar & QA:** çevrilmiş PDF'i indirme, tarayıcıda açma, `qa_report.html`, QA görselleri,
  sayfa sayfa PNG önizleme, geçmiş işler listesi.
- **Güvenlik:** varsayılan yalnızca `127.0.0.1` dinler; başka adres `--allow-remote` ister
  (kimlik doğrulama yoktur). Dosya uçları iş dizini dışına çıkamaz (path traversal koruması),
  iş kimlikleri yalnızca 12 haneli hex, yüklemeler `%PDF` imzası ve sayfa aralığıyla denetlenir.
- **Veri:** `.techbook_tr/web/` → `jobs.sqlite3` (iş + olay günlüğü), `jobs/<id>/source.pdf`,
  `jobs/<id>/work/` (checkpoint'ler, `output.pdf`, `qa_report.html`, önizlemeler).
- **Mimari:** motor `techbook_tr.progress` üzerinden `ProgressEvent` yayınlar (ingestion/OCR her
  sayfada, sözlük aday/tohum sayısında, çeviri her paket ve onarımda, PDF inşası ve QA her
  sayfada). Kuyruk `JobQueue` Protocol'ü arkasındadır (`InProcessQueue`); 8 GB VRAM'de OCR ve
  yerel LLM çakışmasın diye işler tek işçiyle sırayla çalışır. İstenirse ileride Redis/arq
  aynı Protocol ile takılabilir.
- API belgesi: `http://127.0.0.1:8000/api/docs`.

### Tablo hücresi çevirisi (Faz 2 Adım 5)

```powershell
techbook-tr translate "books\ornek_kitap.pdf" --domain electrical --pages 3 --translate-tables
techbook-tr translate "books\ornek_kitap.pdf" --no-translate-tables   # tablolar eskisi gibi dokunulmaz
```

- Vektörel sayfalarda `page.find_tables()` her tablonun hücre geometrisini (satır/sütun, başlık
  satırı, hücre kutusu) verir. Doğal dil içeren başlık ve açıklama hücreleri ayrı bir
  `table_cell` bloğu olur (`translatable=True`); sayı, aralık, birim, kesir (`2½`), parça kodu
  (`1N4002`, `1pA@20V`, `A1`, `±0.05`) ve boş hücreler `TABLE` bloğunda orijinal yerinde kalır.
- Aynı tablonun hücreleri tek `TranslationBatch` içinde (başlık + satırlar, satır-sütun
  sırasıyla) gider; `protection`, `glossary`, doğrulama ve `needs_review` kapılarından aynen
  geçer. Prompt pakete "bunlar tek tablonun hücreleri" notunu ekler.
- Yeniden basım: çizgiler, kenarlıklar ve hücre dolgu renkleri değişmez (`fill=False`,
  `PDF_REDACT_LINE_ART_NONE`); yalnızca çevrilen hücrenin metni silinip kendi hücresinin iç
  kutusuna (küçük iç boşlukla) `Fitter` ile sığdırılır, orijinal hizası (sol/orta/sağ) korunur.
  Hücre komşu hücreye büyümez; sığmayan metin önce küçülür, yine sığmazsa QA raporuna
  `overflow` / `overlap` olarak düşer.
- 90° döndürülmüş (dikey metinli) dijital tablolar eskisi gibi korunur. **v1.2.0:** taranmış (OCR)
  sayfalardaki tablolarda (90° dönük sayfalar dahil) yalnızca doğal dil başlık/açıklama hücreleri
  çevrilir; sayılar, aralıklar, birimler ve model kodları dokunulmaz kalır, hücreler tek ortak
  puntoda ve özgün hizada basılır.
- Web'de yeni iş formunda "Tablo metinlerini çevir" kutusu; analiz olayları hücre sayısını gösterir.
  Ayar: `TECHBOOK_LAYOUT__TRANSLATE_TABLES` (varsayılan `true`).

## Toplu çeviri kuyruğu (v1.6.0)

Birden çok PDF ortak ayarlarla **sırayla** (FIFO, paralel değil: 8 GB VRAM) çevrilir.

- **Web arayüzü:** birden çok PDF seçin veya sürükleyin; liste sıra/ad/MB/✕ ile görünür, "N PDF'i kuyruğa ekle ve
  başlat" ile sırayla yüklenir. Bozuk dosya diğerlerini engellemez. `#/queue` görünümü çalışan işi, sıra
  numaralarını ve "Sıradakileri iptal et" düğmesini gösterir.
- **CLI:** `techbook-tr batch kitap1.pdf kitap2.pdf` ya da `techbook-tr batch klasor/ --out-dir cikti`
  (klasörde `*.pdf` alfabetik). Hata veren kitap özete yazılır, sıradakine geçilir; sonda özet tablosu basılır
  (`--stop-on-error` ilk hatada durdurur).
- **Sürüm:** tek kaynak `src/techbook_tr/__init__.py` (`techbook-tr --version`); `Baslat.bat` sürümü, modeli ve dil
  listesini buradan okur. `tests/unit/test_version_sync.py` kayıkları yakalar.

## Çoklu kaynak dil ve imalat alanı (v1.3.0)

Kaynak dil `--source-lang auto|en|zh|ja` ile seçilir (`auto`: sayfa örneğinden algılanır;
varsayılan `en`). Çıktı her zaman Türkçedir.

```bash
techbook-tr translate "kitap.pdf" -o "kitap_tr.pdf" --source-lang auto \
  --domain manufacturing,mechanical --translate-tables --translate-images
```

- **`manufacturing` alanı (İmalat ve Kalıphane):** çelik/malzeme kodları (45#, Cr12MoV, SKD11,
  SUS304…), işlem ve ölçü kalıpları; ZH/JA için yaklaşık 100'er terimlik `manufacturing` ve
  `mechanical` tohum sözlükleri (düz, tekil, ders kitabı Türkçesi).
- **CJK tablo hücreleri:** Han/kana harfli başlık ve açıklama hücreleri çevrilir; formül, aralık
  ve kod hücreleri korunur. Taranmış sayfada da çalışır.
- **CJK görsel ve CAD etiketleri:** gömülü görsel, taranmış şekil ve 90° döndürülmüş CAD
  antet/etiketleri okunur, çevrilir ve sığmazsa özgün bırakılır (fail-closed). Türkçe karşılık
  uzadığı için CJK etiketlerde daha geniş büyüme, dar sarma ve ek satır payı kullanılır.
- **CJK otomatik sözlük:** `--auto-glossary` CJK kitapta n-gram sıklığıyla terim adayı çıkarır
  ve yerel modele çevirtir; terim istemi kaynak dile göre kurulur.
- **Bozuk font kodlamalı vektör bölgeler:** ToUnicode eksikliği yüzünden U+FFFD/kontrol baytı
  çıkan şekil ve tablo kutuları (Excel/Illustrator/CAD çıktıları) tüm sayfayı OCR'a atmadan
  yalnızca o bölgede OCR ile okunup çevrilir; temiz vektör gövde ve temiz sayfalar etkilenmez.
- **Katakana terim sınırı, mükerrer vektör satır tekilleştirme, I/İ onarımı ve sayaçlı sayı
  eşdeğerliği** (`２つ` ↔ "iki") motor genelinde uygulanır.

## LLM profilleri

| Profil | Model | Not |
| --- | --- | --- |
| `local` (varsayılan) | `ollama_chat/qwen3:8b` @ `http://localhost:11434` | 8 GB VRAM'de tamamen GPU'da çalışır; normal çeviride `think=False`, onarımda `think=True` |
| `api` | `anthropic/claude-haiku-5-5` (hızlı), `anthropic/claude-sonnet-5-5` (güçlü) | alternatif |

Yerel model seçimi 8 GB VRAM sınıfı GPU üzerinde karşılaştırmayla yapıldı: `qwen2.5:14b` CPU'ya taştı,
`aya-expanse:8b` sözlük terimlerini ezdi, `qwen3:8b` hem hızlı hem sözlüğe uyumlu çıktı.

Ayarlar ortam değişkenleriyle değiştirilebilir:

```bash
TECHBOOK_PROFILE=api                          # varsayılan: local
TECHBOOK_PROFILES__LOCAL__THINK_ON_REPAIR=false
TECHBOOK_LAYOUT__DOMAINS='["electrical","electronics"]'
```

## Testler

```bash
pytest                                                   # birim + sentetik kitap testleri
TECHBOOK_REAL_BOOK=books/ornek_kitap.pdf pytest tests/integration/test_real_book.py -v -s
```

Gerçek kitap PDF'leri telif nedeniyle repoya eklenmez; `books/` klasörü ve `*.pdf` dosyaları
`.gitignore` içindedir.

## Yol haritası

**Faz 1: CLI MVP**

- [x] Adım 1: veri şemaları, config profilleri, sentetik test kitabı
- [x] Adım 2: ingestion (PDF analizi, blok tipleme, okuma sırası, alan profilleri)
- [x] Adım 3: protection (maskeleme + bütünlük doğrulama)
- [x] Adım 4: glossary (terim çıkarımı, seed glossary, prompt pack, eşleştirici)
- [x] Adım 5: translation (paketleme, bağlam, LiteLLM + önbellek, doğrulama, onarım, `needs_review.json`)
- [x] Adım 6: reconstruction + `techbook-tr translate` CLI (tek dilli ve çift dilli PDF)
- [x] Adım 7: QA kapıları + HTML raporu, checkpoint'li akış ve `--resume`, `review`/`qa` komutları

**Faz 1 tamamlandı ✅**

**Faz 2**

- [x] Adım 1: taranmış PDF / OCR (DocLayout-YOLO + RapidOCR, XY-cut, kâğıt rengiyle yeniden basım)
- [x] Adım 2: taranmış PDF hattında sağlamlaştırma
- [x] Adım 3: yerel web arayüzü (`techbook-tr web`: FastAPI, SSE canlı takip, SQLite iş kayıtları)
- [x] Adım 4: otomatik kitap sözlüğü (`--auto-glossary`), sözlük onayında duraklatma, kalıcı kişisel tohum sözlük
- [x] Adım 5: hücre bazlı tablo çevirisi (`--translate-tables`)
- [x] Adım 6: gömülü raster görsel içi metin çevirisi (`--translate-images`)

**Faz 2 tamamlandı ✅ (v1.0.0)**

## Lisans notu

PDF işleme için [PyMuPDF](https://pymupdf.readthedocs.io/) (AGPL-3.0) kullanılır. Bu proje de
[GNU AGPLv3 veya sonrası](LICENSE) lisansıyla dağıtılır. Gömülü Noto ve JetBrains Mono fontları
SIL Open Font License 1.1 kapsamındadır (`assets/fonts/OFL-*.txt`).
