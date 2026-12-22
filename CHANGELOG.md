# Değişiklik Günlüğü

Bu projedeki önemli değişiklikler bu dosyada tutulur. Biçim [Keep a Changelog](https://keepachangelog.com/tr/1.1.0/) yaklaşımını, sürümleme [Semantik Sürümleme](https://semver.org/lang/tr/) kurallarını izler.

## [1.6.0] - 2026-12-11

Tek sürüm kaynağı, toplu PDF kuyruğu ve görsel incelemeden çıkan motor düzeltmeleri. v1.4.0, v1.4.1 ve v1.5.0 değişikliklerini de kapsar.

### Eklendi
- **Tek sürüm kaynağı:** sürüm yalnızca `src/techbook_tr/__init__.py` içindeki `__version__` değişkenindedir; `pyproject.toml` Hatchling dinamik sürümü kullanır (`dynamic = ["version"]`). `techbook-tr --version`, `/api/meta`, arayüz rozeti ve `Baslat.bat` aynı değeri okur.
- **`Baslat.bat` tam dinamik başlık:** sürüm, yerel model adı ve kaynak dil listesi (`EN / DE / ZH / JA`) tek Python çağrısıyla okunur; yeni dil eklenince `Baslat.bat`'a dokunmak gerekmez. `--clean` iletisi `clean --mode artifacts` davranışıyla eşlendi.
- **Eşzamanlılık kapısı (`tests/unit/test_version_sync.py`):** pyproject/paket meta verisi, CHANGELOG, README, `/api/meta` ve `Baslat.bat` arasında sürüm ve dil kaydı kayarsa test kırılır.
- **Toplu PDF kuyruğu (arayüz):** birden çok PDF seçme/sürükleme, tekrarsız liste (sıra, ad, MB, ✕, özet, "Listeyi temizle"), "N PDF'i kuyruğa ekle ve başlat", yükleme ilerlemesi; bozuk dosya diğerlerini engellemez. Kuyruk görünümünde sıra numarası ve "Sıradakileri iptal et".
- **Kuyruk görünümü (`#/queue`):** çalışan iş + sıradakiler ("Sırada · N. sıra"), `POST /api/jobs/cancel-queued` ile "Sıradakileri iptal et". Dosyalar tekil `POST /api/jobs` ile sırayla yüklenir (uç nokta ve CSRF/1 GB sınırı/temizlik kilidi değişmedi).
- **`techbook-tr batch <pdf|klasör> ...`:** ortak ayarlarla sırayla çevirir, hata veren kitapta devam eder, sonda özet tablosu basar.

### Motor düzeltmeleri
- Sütun arası tire birleştirme, hakem onaylı FAILED düzeltmesi, başlık baş harfi, MathB/φ̇ sembol haritası, yabancı harf doğrulaması, vektör çizgi engelleri, kaçak (kaynak dil sızıntısı) kuralları ve çıktı PDF denetimi.
- Geriye kaydırılmış boşluk ve sıfır genişlikli glif redaksiyonu, şekil etiketi bandı ve merkezden büyüme, kısa-çeviri turu (taşan/çakışan birimler), yer tutucu kurtarma, satır içi `|ε|` çubuklarının metne alınması.
- Simge satırlarını açıklama bloğuna bağlama, liste maddesi devam satırı birleştirme, hakem onaylı çeviri için yer tutucu geri maskeleme, kaçak yedeğinde yankılanan kaynak metni basılmaz, Almanca imalat tohum terimleri genişletildi.

### Düzeltildi
- QA kalite özeti: içindekiler sayfalarında nokta dizisi atılır, numara+başlık tek satırda toplanır, sayfa numarası ayrılır; hakem tutarsız puan verirse ele alınır; sayı kapısında tek haneli kayıplar hata yerine uyarı olur.
- `techbook-tr batch`: açılamayan/bozuk PDF çeviri süreci başlatılmadan tek satırlık hatayla atlanır (traceback basılmaz), kuyruk devam eder.

### Değişti
- Kaynak dil kaydı (`SOURCE_LANGS`, `SOURCE_LANG_LABELS`) `languages.py` içinde tek yerde; arayüz seçenekleri `/api/meta`'dan üretilir. Sıra: EN, DE, ZH, JA.

## [1.5.0] - 2026-12-11

Yerleşim sürümü (tutarlı punto); v1.6.0 ile birlikte yayınlandı.

### Değişti
- **Tutarlı gövde puntosu:** sayfadaki gövde paragrafları ve liste maddeleri artık yalnızca OCR sayfalarında değil, tüm sayfalarda tek ortak puntoda basılır (yan yana 10/12 pt karışmaz); başlık gövdeden küçük basılmaz. `FitSettings.unify_body`.
- **Belge geneli tavan:** sayfa ortak puntolarının alt çeyreği (medyanın %90'ından küçük olmamak üzere) tüm sayfalarda tavan olur; kitap boyunca gövde puntosu birbirine yakın kalır. `FitSettings.doc_body_cap`, `cap_quantile`, `cap_floor_ratio`.

## [1.4.1] - 2026-12-11

Genel sistem kuralları; v1.6.0 ile birlikte yayınlandı. Not: aşağıdaki "Yatay ölçek", "Çeviri = kaynak", "Paragraf parçalanması", "Heceleme devamı" ve "Vitrin cezası" maddeleri v1.5.0 yerleşim çalışmasının parçasıdır.

### Eklendi (genel sistem kuralları)
- **Symbol font → Yunan harfi:** MathType/Symbol kodlu fontlarda Latin kodlar gerçek Yunan harfine çevrilir (`j`→φ, `a`→α, `g`→γ, `e`→ε, `s`→σ, `t`→τ, `h`→η, `D`→Δ, `Ú`→∫).
- **Kaynak dil sızıntısı denetimi:** çevrilmeden kalan tek kelimelik etiket/başlık, aynen kalan paragraf, uydurma birleşik sözcük (`Zugdruckumformyformen`) ve İngilizce sızıntı (`ready`, `Iron`) hata sayılır; skor cezası ve alt sınır uygular. İngilizce kaynakta mevcut çeviri=kaynak kapısı yeterlidir.
- **Dile özgü tohum terimler:** `GlossaryEntry.lang`; Almanca kitapta İngilizce tohum terimler (`die → kalıp`) uygulanmaz. `manufacturing.json` içine Almanca şekillendirme terimleri eklendi.
- **Kısaltma tablosu (`abbreviations.py`):** DE/EN kısaltmalar cümle sayımında cümle sonu sayılmaz; tek başına duran kısaltma kutusu LLM'siz kısa karşılığa çevrilir (`bzw.` → veya); metin içindekiler için yumuşak terim rehberi.
- **Dar etiket:** kelime ortadan kırılmadan önce mutlak punto tabanına (5 pt) inilir; zorunlu kırmada her parça ≥3 harf ve tire taşır.
- **Sayfa sınırı tire tamamlama:** sayfa sonunda tireyle biten ve sonraki sayfa başında küçük harfle devam eden kelime birleştirilir (`ingestion/page_stitch.py`).
- **Etiket taşması kapısı:** kısa etiket kaynağına cümle uzunluğunda çeviri gelirse (başka bloğun metni) "çok uzun" sayılır ve yeniden çevrilir.

### Eklendi
- **Yatay ölçek (v1.5.0 yerleşim):** sığmayan blok önce %95/92/90 yatay ölçekle daraltılır, punto ancak sonra düşer; böylece yan yana bloklar aynı puntoda kalır. Tek satırlı şekil etiketleri de önce yatay ölçeklenir. `FitSettings.hscale_min` (1.0 = kapalı), `RenderPlan.h_scale`.
- **Çeviri = kaynak denetimi:** model ≥4 sözcüklü bloğu çevirmeden (yalnız büyük/küçük harf ya da `<i>` farkıyla) geri verirse `same` uzunluk sorunu sayılır; onarım, DeepL yedek motoru ve incelemeye düşme yolundan geçer.
- **Paragraf parçalanması:** matematik fontlu ama heceleme tiresiyle biten ya da ≥6 sözcüklü satır artık "sözel denklem" sayılıp ayrı bloğa bölünmez (küçük punto/çakışma kaynağı).
- **Heceleme devamı:** satır sonunda tireyle bölünen kelimenin devamı (küçük harfle başlayan satır) madde işaretli/girintili ilk satırla aynı paragrafta kalır; küçük harfle başlayan ≥3 sözcüklü matematik fontlu satır sözel denklem sayılmaz. Tek satırlık parça bloklar ve bunlardan doğan taşma/çakışma böylece önlenir.
- **Vitrin cezası:** en küçük punto bilgi notları sayfa başına en çok 3 puan düşer; vitrin çarpanı (1,5) yalnız uyarı/hata düzeyi sorunlara uygulanır.
- **Almanca kaynak dili (`de`):** `--source-lang de` ve arayüzde "Almanca"; `auto` Latin yazılı metinde Almanca işlev sözcüklerinden Almancayı algılar. İstemler "German" der, DeepL kaynak kodu `DE`, OCR Latin modeli, Almanca referans etiketleri (Abbildung/Abb./Tabelle/Gleichung/Kapitel/Anhang…) korunur ve Türkçeye çevrilir. Otomatik terim çıkarımı Almanca için kapalıdır (heuristikler İngilizce'ye göre); terim tutarlılığı elle sözlükle sağlanır, Almanca tohum sözlük yoktur.
- **`techbook-tr deepl-test`:** anahtarı (ekrana yazmadan), kotayı ve yer tutucu korunumunu gerçek bir DeepL çağrısıyla doğrular.

## [1.4.0] - 2026-12-11

Denetim (v1.3.2) sonrası doğruluk, güvenilirlik ve kalite kapısı sürümü; yerleşim çalışması v1.5.0'a bırakıldı.

### Eklendi
- **Kalite kapısı:** birim → sayfa → belge skoru (bütünlük 30, terim 20, eksiksizlik 20, yabancı yazı 15, hakem 15); ölçek ≥95 Mükemmel, 90-95 İyi, 80-90 Orta, <80 Yetersiz. `quality.json`, QA raporunda "Kalite skoru" bölümü, iş özetinde skor/uyarılar. Hedef altında iş "kalite uyarılı" biter, PDF yine indirilebilir (`--min-quality`, varsayılan 95).
- **Vitrin hedefleri:** kapak + ilk 10 sayfa ≥%98, her bölümün ilk 3 sayfası ≥%95; bu sayfalar her zaman QA görsel raporundadır ve yerleşim cezası iki katıdır.
- **Otomatik hakem (ikinci kontrol):** incelemeye düşen yumuşak gerekçeli (uzunluk/terim/düşük güven) maddeler, yerel qwen3:8b hakemi ≥85 verirse `AUTO_ACCEPT` ile kişiye gitmeden kapanır. Kaybolan ≥2 haneli sayı, yer tutucu ve yabancı yazı sert hatadır, hakemle kabul edilmez.
- **DeepL (isteğe bağlı ikinci motor):** yalnızca başarısız ya da hakem puanı düşük birimlerde; anahtar yalnızca `TECHBOOK_DEEPL__API_KEY` ortam değişkeninden okunur (yoksa kapalı). Yer tutucular `<x>…</x>` + `tag_handling=xml` ile korunur, çıktı aynı doğrulayıcıdan ve hakemden geçer, kota (yerel sayaç + `/v2/usage`) %10 altına inince kendiliğinden kapanır.
- **Başarısız birimleri yeniden çevir** (`--resume --retry-failed`, arayüz düğmesi), temizlik ön izlemesi (`clean --dry-run`, `/api/storage/preview`), Ollama ön kontrolü, çağrı hatası sayacı.

### Düzeltildi
- **TRANSLATION_FAILED kök nedenleri:** yerel ayarlı sayı denetimi (1.5≡1,5≠15) ve sözcük karşılıkları (tarih/sıra/"iki kat"), tek haneli karşılıksız sayı uyarı olur; belge boyu benzersiz yer tutucu numaraları (sızıntı); hiragana okunuşlarının kaynaktan silinmesi; ünlü düşmesi (ağız→ağzı) ve KEEP kısaltma ekleri; CJK cümle kaybı eşiği.
- Çağrı hataları (Ollama kapalı) kalıcı FAILED sayılmaz, Devam Et'te yeniden denenir; checkpoint parmak izi; atomik+fsync yazımlar, bozuk `needs_review.json` karantinası; kesik (`finish_reason=length`) çıktıda paket bölme.
- Güvenlik: Host başlığı doğrulaması (DNS rebinding), güvenlik başlıkları, `/files/` CSP+sandbox; otomatik temizlik yalnızca biten işlerde.
- **Tahmini kalan süre:** kelime ağırlıklı ilerleme, yakın dönem hızı, çağrı hatalarını saymama, bekleme sırasında geri sayımı durdurma, aralık ve güven göstergesi.

## [1.3.2] - 2026-12-10

Sistem genelinde kapsamlı hata denetimi sonrası 60 Kritik + Yüksek öncelikli hata düzeltmesi (`Baslat.bat`, Web/Kuyruk/UI/CLI, Koruma/Sözlük/Çeviri/Önbellek, Ingestion/Medya ve PDF İnşası/Pipeline/QA).

### Düzeltildi
- **Windows Başlatıcı (`Baslat.bat` & `cli.py`):**
  - `Baslat.bat` içinde `if (...) else (...)` bloklarındaki kaçırılmamış parantez kaynaklı açılış çökmesi (`ExitCode 255`) ve `v?` sürüm gösterimi düzeltildi.
  - PowerShell komut enjeksiyonu ve tek tırnaklı kullanıcı adı hataları giderildi (`PORT` 1–65535 doğrulaması + `$env:TB_*` ortam değişkeni aktarımı + `DisableDelayedExpansion`).
  - `Ctrl+C` / pencere `X` kapanışında veya web zaten açıkken erken çıkışta gizli `ollama serve` (~5,6 GB VRAM) yetim kalması giderildi (Windows Job Object `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` ile işletim sistemi düzeyinde garantili kapanış + `--no-open` desteği).
- **Web Arayüzü, API, Kuyruk & CLI (`web/`, `cli.py`, `config.py`):**
  - `InProcessQueue.submit()` yeniden gönderim yarış koşulu ve `JobManager` atomik durum geçişleri (`cancel`/`resume`/`approve`/`run_job`) düzeltildi.
  - Localhost mutasyon uç noktalarına aynı-köken (CSRF `Origin`/`Referer`) koruması eklendi; `cleanup_storage("all_finished")` artık eşzamanlı yüklemeleri silmez; Uvicorn SSE `Ctrl+C` kapanış kilitlenmesi ve `ProgressTracker` eşzamanlı sözlük mutasyonu giderildi.
  - `auto_cleanup` artık `status="done"` öncesinde ve yalnızca `qa.passed` + `failed == 0` + `pending_review == 0` iken çalışır.
  - Web UI (`app.js`): Çıktılar/Sayaçlar sekmesinde düz `"null"` yazması, biten işlerde `"Geçen"` sayacının sonsuza dek artması, yüklenmeden Kaydet'e basılınca sözlüğün sıfırlanması ve işler arası asenkron yarışlar düzeltildi.
  - `cli.py`: `ParameterSource.COMMANDLINE` ile `TECHBOOK_*` ortam değişkenlerinin ezilmesi engellendi, `cache_path` hizalandı, `techbook-tr qa` checkpoint seçenekleri tamamlandı, `config.py` `extra_body` derin birleştirme eklendi.
- **Koruma, Sözlük, Çeviri & Önbellek (`protection/`, `glossary/`, `translation/`):**
  - Kaynak metindeki düz `<b>`/`<i>` ve `<CODE_001>` token'larının `mask_block()` çökmesine yol açması giderildi; `translate_ref()` `\xa0` bölünmez boşluk desteği; `unmask(..., keep_style_tags=False)` sırası düzeltildi.
  - `normalize_term_i` & `recase_terms` ilgisiz Türkçe kelimeleri (`Dış`↔`diş`, `Işık`↔`iş`) ve `<UNIT_001>` yer tutucularını bozmaz; `retarget()` kesme işaretli ekleri (`CPU'nun`), önek paylaşan kelimeleri (`milimetre`) ve `/` hedeflerini güvenle ele alır.
  - Taranmış sayfa şekilleri artık LLM isteminde tablo değil **şekil** olarak sınıflandırılır; `make_batches()` düz paragraflarla tablo/şekil gruplarını ayırır; `_S_SINGULARS` (`stress`, `press`, `loss`, `class`) çoğulları, `TermMatcher` sınır/CJK kalın terimleri, CJK noktalama sırası, Türkçe `counted_by_word` / `_contradicts_locked_root`, `TranslationCache` Windows kapatma/WAL + bozuk yanıt önbellek temizliği ve `glossary.partial.json` devam birleştirmesi düzeltildi.
- **Ingestion, Dil Algılama & Medya (`ingestion/`, `languages.py`, `media/`):**
  - `_apply_region` CropBox/döndürülmüş sayfa koordinat dönüşümü düzeltildi; `\xad` yumuşak tire + boşluk satırı çökmesi giderildi.
  - `KANA_RE` artık `・`/`ー` yüzünden Çince PDF'leri Japonca sanmaz; sınır dışı OCR kutuları, çakışan aynı etiketli YOLO bölgeleri, `region_key` çakışmaları, dikey aynalı görseller, `_free_check` çok satır taşması, eğik tarama `_line_pitch` çökmesi, `xy_cut` 2 sütun sırası, CJK `VERBAL_EQUATION` ve `IsolatedDetector` VRAM sızıntısı giderildi.
- **PDF İnşası, Pipeline & QA (`reconstruction/`, `qa/`):**
  - Sembol yedek fontu alias çakışması (`"tbsa"` → benzersiz `tbsym*`), yedek gliflerde (`↑`/`↓`) `_hard_break` sonsuz döngüsü/OOM ve kesintide `FAILED` birimlerin `needs_review.json`'dan düşmesi giderildi.
  - Döndürülmüş (`/Rotate 90/180/270`) dijital sayfalar, çift dilli `side_by_side` ve QA `output_gates` koordinat dönüşümleri düzeltildi.
  - `< 4 pt` `figure_regions` çökmesi, `< 5 pt` çevrilebilir span redaksiyonu, `fit_fraction` yedek font/pay kutusu, atomik dosya yazımları, `needs_review.json` SHA doğrulaması ve maskeli sözlük yeniden hedefleme düzeltildi.

## [1.3.1] - 2026-12-10

Profesyonel `Baslat.bat` başlatıcısı, Web arayüzü cilası ve otomatik/tek tık disk ile önbellek temizliği.

### Eklendi
- **Depolama ve önbellek yönetimi (`web/jobs.py`, `web/app.py`, `translation/cache.py`, `cli.py`):**
  - `GET /api/storage`, `POST /api/jobs/{id}/prune` ve `POST /api/storage/clean` (`artifacts` | `cache` | `all_finished`) uç noktaları + `TranslationCache.clear()` (`VACUUM`) + `JobStore.vacuum()`.
  - Yeni iş formunda **"İş bitince ara dosyaları otomatik temizle"** (`auto_cleanup`) seçeneği: sorunsuz tamamlanan işlerde `source.pdf`, `ingested.json`, `qa/` ve `preview/` otomatik silinir; yalnızca çevrilmiş PDF ve sözlük saklanır.
  - CLI `techbook-tr clean --mode artifacts|cache|all` komutu. Kalıcı kişisel sözlüğe (`~/.techbook_tr/seeds`) hiçbir temizlik modunda dokunulmaz.
- **Web arayüzü cilası (`web/static/`):**
  - Üst çubukta canlı sürüm rozeti (`v1.3.1`), canlı disk kullanımı rozeti (`Depolama: …`), açık/koyu tema geçiş düğmesi (`localStorage` kalıcılığı).
  - **Geçmiş & Depolama** sayfasında 4 metrik kutusu, 3 toplu temizlik düğmesi ve iş satırında doğrudan `⬇ PDF` / `Ara dosyaları sil` / `Sil` işlemleri; iş detay sayfasında `Ara dosyaları temizle` ve `Sil` düğmeleri.
  - `Görseller` açıklama metni çoklu dile (EN / ZH / JA + CAD çizimleri) güncellendi.

### Değiştirildi
- **Profesyonel `Baslat.bat`:** dinamik sürüm okuma, renkli UTF-8 durum çıktısı, Ollama için `OLLAMA_FLASH_ATTENTION=1` + `OLLAMA_KV_CACHE_TYPE=q8_0` + `OLLAMA_KEEP_ALIVE=10m`, `qwen3:8b` model ve `.techbook_tr` boyut kontrolü, otomatik boş port seçimi, `--no-open` ile tek tarayıcı sekmesi, `--clean` / `--lan` / `--demo` / `--port N` argümanları ve kapanışta bu oturumun başlattığı Ollama sürecini kapatıp VRAM/RAM'i boşaltma.

## [1.3.0] - 2026-12-10

Çoklu kaynak dil (İngilizce / Çince / Japonca → Türkçe), imalat ve kalıphane alanı, CJK tablo, görsel
ve CAD etiketi çevirisi, CJK otomatik sözlük, ZH/JA imalat tohum sözlükleri ve bozuk font kodlamalı
vektör şekil/tablo bölgelerinin bölgesel OCR ile kurtarılması.

### Eklendi (v1.3.0 çekirdek: çoklu kaynak dil ve imalat alanı)
- **Kaynak dil (`languages.py`):** İngilizce / Basitleştirilmiş Çince / Japonca → Türkçe. `Settings.source_lang` (`auto|en|zh|ja`, varsayılan `auto`), `DocumentIR.source_lang` (eski checkpoint'lerle uyumlu, varsayılan `en`), CLI `--source-lang` (translate ve glossary), web formunda "Kaynak dil" seçimi. `auto`: dijital sayfalarda ≤ 10 örnek sayfanın metninden, taranmış PDF'te tek örnek sayfanın çok dilli PP-OCRv6 (LangRec.CH) taramasından algılanır (kana ≥ 5 karakter veya harflerin ≥ %3'ü → `ja`; Han ≥ %15 → `zh`); sonuç pipeline başında bir kez çözülür, checkpoint anahtarına ve ingestion/OCR/çeviri/QA adımlarına aktarılır.
- **`manufacturing` alan profili (İmalat / Kalıphane):** çelik/malzeme kodları (45#, Cr12MoV, W18Cr4V, SKD11, SUS304, YG8, WC-Co, GB/T…, JIS…), sertlik aralıkları (HRC58~62), yüzey pürüzlülüğü (Ra0.4, Rz3.2), kuvvet/basınç/hız birimleri (kN, MN, tf, kgf, MPa, spm, mm/s, ℃, µm) ve `manufacturing.json` tohum sözlüğü (EN/ZH/JA kaynaklı terimler).
- **CJK OCR ve ingestion:** `RapidOcrEngine(source_lang=…)` dil modelini seçer; CJK karakterler yalnızca `en` kaynakta temizlenir; CJK'da ascender ≈ 0,90 em; satır/parça birleştirmede CJK sınırında boşluk konmaz; `is_mathy`, kısa başlık, içindekiler (第1章 / 第一章 / 第１章) ve tablo tahminleri CJK'ya uyarlandı; `U+3000` normalizasyonu; Çince/Japonca altyazı (图/表/図/式) ve madde işareti (・ ■ ① （1） 1、) kalıpları.
- **Koruma ve sayı doğrulama:** tam genişlik rakamlar ASCII sayılır (`図４` ↔ `Şekil 4`); CJK referanslar `<REF>` olur ve Türkçeleşir (图 2-3 → Şekil 2-3, 表１ → Tablo 1, 第3章 → Bölüm 3, 式(1-2) → Denklem (1-2)); birim/sayı sınırları CJK bitişiğinde çalışır (`达到25MPa时`, `180℃`, `Ø12mm`); `800 kN` gibi camelCase görünümlü birimler artık koda dönüşmez.
- **Çeviri:** `TranslationUnit.word_count` CJK karakterleri (2 karakter ≈ 1 kelime) sayar; prompt şablonları ve onarım talimatları kaynak dil adını (`English` / `Simplified Chinese` / `Japanese`) taşır, yalnızca olumlu cümleler.

### Eklendi (v1.3.0 Konu 2: CJK tablo, görsel/CAD etiketleri, CJK otomatik sözlük)
- **CJK tablo hücreleri (`ingestion/tables.py`, `media/scanned.py`):** CJK harf (Han/kana) içeren doğal dil başlık/açıklama hücreleri (≥ 2 harf; başlıkta ≥ 1) dijital ve taranmış tabloda çevrilir; yalnızca sayı, birim, aralık, parça/çelik kodu ve formül hücreleri (`45#`, `Cr12MoV`, `HRC58~62`, `Ø12`, `M8`, `12°~10°`, `D1=…`, `tg α/2=…`) özgün kalır. `_readable()` CJK satırları da sayarak 90° dönük CJK tablo/CAD çiziminin yönünü seçer; `_CAPTION_NO` `表 2.5-1`, `表１`, `图`, `図` öneklerini tanır.
- **CJK görsel / dönük CAD etiketleri (`media/detector.py`, `media/scanned.py`, `media/apply.py`, `media/inpaint.py`):** `is_translatable_label` CJK reddini yalnızca `en` kaynakta uygular; `zh`/`ja` kaynakta ≥ 2 CJK harfli yatay açıklama çevrilir, balon numaraları, ölçüler ve standart/çelik kodları korunur. `source_lang` `attach_image_labels` → `attach_scanned_labels` hattına taşınır (`ir.source_lang` varsayılan). Şekil bölgesinde metin ağırlıklı dikey/90° dönükse `read_region` yönleri dener (antet/başlık bloğu ve parça açıklamaları çevrilir). CJK→Türkçe genişlemede yatay pay 1,5×, punto tabanı 0,5×, 2 ek satıra sarma ve CJK harf yüksekliğine göre punto kullanılır; komşu çizgiyi `free` denetimi korur.
- **CJK otomatik sözlük (`glossary/cjk_terms.py`, `glossary/auto.py`):** `zh`/`ja` kaynakta terim adayları boşlukla değil, işlev karakterleri/edatlarla (的 了 在 是 和 与 为 之 / の は が を に で と た て す る …) bölünmüş 2–7 harflik CJK tamlamalardan çıkarılır (başlık, altyazı, tablo başlığı, dizin ve gövdede sık tekrarlananlar; azami tamlama). `TERM_PROMPT` ve `render_term_prompt()` kaynak dil alır (`English` / `Simplified Chinese` / `Japanese` → Turkish); `LLMTermTranslator(source_lang=…)`, `BookGlossaryBuilder(source_lang=…)` CLI, web ve pipeline'dan beslenir. `is_unusable_target` ve `_matching_locked_roots` boşluksuz CJK bileşiklerle çalışır.
- **Tohum sözlükler:** `manufacturing.json` ve `mechanical.json` Çince ve Japonca için ~100'er temel imalat/kalıphane/metalurji/makine terimiyle genişletildi (soğuk ekstrüzyon, soğuk dövme, dişi kalıp, zımba, volan, gezegen dişli redüktörü, krank mili, servo pres, hidrolik dengeleyici, alt itici, tane, kayma düzlemi, kesme gerilmesi …); `凹模`/`ダイ` karşılığı "dişi kalıp", `die insert` "kalıp eki" olarak düzeltildi.

### Düzeltildi (v1.3.0 Konu 2)
- **Geniş satır aralıklı CJK paragraf (`ingestion/block_typing.py`):** hizalı CJK satırlarında dikey boşluk sınırı 1,0× → 1,5× punto (önsöz/bölüm girişi ~1,3×); girinti veya `U+3000` yine yeni paragraf başlatır.
- **Tam referans tekrarı (`translation/engine.py`):** `drop_duplicate_ref_labels` yalnızca etiket sözcüğünü değil `Şekil 5 <REF_001>`, `Tablo 2.1 <REF_001>`, `Şekil 5. <REF_001>` tekrarını da tüm dillerde temizler.
- **Formül hücresi (`ingestion/tables.py`):** `=` ve rakam içeren hücre (`D1=45.2`) doğal dil sayılmaz.
- **Arka plan grafiği ve CJK dipnot/önsöz (`ingestion/block_typing.py`):** arka plan grafik oranı 0,7 → 0,5; CJK metin içeren şekil metni çağrı etiketi olarak çevrilir; `（1）～（3）` aralık göndermesi madde işareti sayılmaz; arka plan grafiğinde `。` ile biten kısa son satır paragrafa katılır.
- **Dikey CAD etiketleri (`media/scanned.py`):** CJK kaynakta yatay okuma zayıfsa 90° dönüşler denenir (CAD antet bloğu).
- **Otomatik sözlük (`glossary/cjk_terms.py`, `builder.py`):** sonek parçaları (`間鍛造`) budanır, hedef metin kırpılır.
- **Tohum sözlük:** Japonca 熱間/温間/冷間 → sıcak/ılık/soğuk şekillendirme.
- **Bozuk font kodlamalı şekil/tablo kurtarma (`pymupdf_backend.py`, `media/scanned.py`, `media/apply.py`):** ToUnicode eksikliği nedeniyle U+FFFD/kontrol baytı (≥ 5 karakter) çıkan vektör şekil/tablo kutuları `RegionTag` (ızgara çizgili → `table`, aksi `figure`; bozuk satır kutuları `garbled`) olarak işaretlenir, yalnızca bu kutular bölgesel OCR ile okunur ve çevrilir. Temiz sayfada ek OCR yoktur. OCR satırı yalnızca bozuk metnin üstündeyse ve çevrilebilir vektör bloğa binmiyorsa alınır; vektör sayfada sonuç yalnızca değişen etiket kutularına yama olur, yanındaki temiz vektör metin dokunulmadan kalır.
- **Etiket çizim denetimi (`media/apply.py`):** çeviri, yazı tipinde glifi olan Türkçe harf ve işaretlerle (·, ℃, ~…) çizilir; glifi olmayan işaretler düz karşılığına çevrilir (⇒ → =>), CJK/Kiril/yabancı harf özgün etiketi korur.
- **Sayaçlı sayı (`protection/integrity.py`, `qa/gates.py`):** CJK sayaçla yazılan sayı (`２つ`, `3個`) çeviride sözcükle ("iki", "üç") verilirse kayıp sayılmaz; yalnızca bütünlük doğrulaması ve çıktı kapısı bu eşdeğerliği kabul eder.
- **Satır bandı (`ingestion/reading_order.py`):** satırın kuyruğuna binen şekil/tablo bölgesine bant girmez; çevrilen paragraf tablonun üstüne taşmaz.
- **Etiket aksanı (`media/apply.py`):** Türkçede olmayan ayrışabilir aksanlı Latin harfi ("Transfér") düz harfe indirilir; ayrışmayan harf ("Ł") özgün etiketi korur.
- **Büyük harf kuralı (`protection/masker.py`):** `is_all_caps` CJK harf içeren metinde (`耐熱合金、MMC材料…`) False döner; Latin kısaltma yüzünden çeviri tamamen büyük harfe çevrilmez.
- **Dar CJK görsel etiketi (`media/inpaint.py`, `media/apply.py`):** son çare ölçek tabanı 0,45 (en az 6 px punto); fazladan satır özgün kutunun ortasına, üstüne ve altına hizalı denenir; sığmazsa özgün genişliğe kadar daha dar sarma (1,0 → 0,4) denenir.
- **Mükerrer vektör satır (`ingestion/pymupdf_backend.py`):** aynı yerde (kesişim/küçük alan ≥ 0,7) üst üste çizilen tam satır + alt dize kopyası elenir; çeviride çift baskı oluşmaz.
- **Katakana terim sınırı (`glossary/matcher.py`):** saf Katakana terim daha uzun Katakana sözcüğün içinde eşleşmez (ダイ ≠ ダイレクト); Kanji bileşikleri serbest.
- **Komşu görsel etiketleri (`media/apply.py`):** yerleşmiş etiket kutularına binen aday elenir, ölçek küçülür.
- **I/İ normalizasyonu ve sayı onarımı (`translation/engine.py`, `validator.py`):** terim yalnızca ı/i farkıyla eşleşiyorsa harf sözlük yazımına çekilir ("İlık" → "Ilık"); birden çok geçen eksik sayı için onarım talimatı toplam geçiş sayısını söyler.

### Düzeltildi
- **Çevrilmeden kalan CJK (`translation/validator.py`):** CJK kaynakta Türkçe çıktıda kalan her CJK/Kiril parça (yer tutucu ve KEEP terimi dışında) yabancı yazı hatasıdır; uzunluk kapısı ve cümle sayımı CJK→TR genişleme oranına (`CJK_*` eşikleri, `。！？；：`) göre çalışır.

## [1.2.0] - 2026-12-10

Taranmış kitaplarda görsel içi ve tablo metni çevirisi, taranmış PDF kalite düzeltmeleri ve sayı/sözlük doğrulama iyileştirmeleri.

### Eklendi (taranmış sayfalarda görsel içi ve tablo metni çevirisi)
- **Taranmış şekil ve tablo kırpıkları (`media/scanned.py`, `media/apply.py`, `media/detector.py`):** `--translate-images` ve `--translate-tables` artık `SCANNED` sayfalarda da çalışır. OCR hattındaki şekil/tablo bölgeleri 300 DPI kırpık olarak yeniden okunur (RapidOCR skoru ≥ 0,70); yalnızca doğal dil etiketleri/başlık hücreleri çevrilir, sayılar, birimler, model kodları, dikey metin ve firma adları dokunulmaz kalır. Değişen dikdörtgen silinip (mürekkep silme/inpaint) Türkçe metin çakışmasız sığdırılır ve `page.insert_image` ile yeniden yerleştirilir.
- **Tablo yönelimi ve dönük sayfalar:** 90° dönük tablolar (`/Rotate 90`, rotasyon 0/90/270 denemesi) ve `/Rotate` sayfalar için döndürülmüş koordinat dönüşümü.
- **Veri modeli (`schemas/document.py`):** `RegionTag`, `PageLayout.region_tags`; `ImageLabelInfo` için `region`, `region_dpi`, `rotate`, `source` alanları.

### İyileştirildi (taranmış etiket tipografisi)
- **Serif font ve optik punto:** Taranmış etiketler NotoSerif ile, harf yüksekliği × 0,92 tabanıyla ve satır aralığı × 0,72 üst sınırıyla basılır; tablo hücreleri tek ortak puntoda, özgün hizada, komşu sütuna 0,65 satır yüksekliği tamponla yazılır.
- **Boşluk kontrolü:** Şekil etiketlerinde yalnızca büyüme yönündeki pay denetlenir, alternatif hizalar denenir, kırpık kenarına dayanan metin reddedilir.
- **Filtre ve sözlük:** Düz sayı içeren çok sözcüklü hücreler (`Higher than 180`) ve `Item` başlığı çevrilir; `electrical.json` tohumuna `inertia`, `brushless`, `back-e.m.f.`, `rubber`, `graphite`, `armature resistance` eklendi.
- **Silme artıkları (`media/inpaint.py`):** Kutunun yanında kalan küçük alt/üst simge kırıntıları ve orta gri kenar pikselleri de silinir; tablo çizgileri ve komşu sütun korunur.

### Düzeltildi
- **Üst/alt simge rakamları (`protection/integrity.py`, `qa/gates.py`):** Sayı denetimi ⁰-⁹ ve ₀-₉ rakamlarını ASCII'ye çevirir; `A⁻¹` ile `A-1`, `m²` ile `m2` aynı sayılır, sağlam paragraflar artık İngilizceye geri düşmez.
- **Noktayla biten sözlük terimleri (`glossary/matcher.py`):** Sınır denetimi `\b` yerine `(?<!\w)` / `(?!\w)`; `back-e.m.f.`, `e.m.f.`, `a.c.`, `d.c.` boşluktan önce de eşleşir, `shaft` hâlâ `shafting` içinde eşleşmez.

### Düzeltildi (taranmış PDF kalitesi)
- **Otomatik sözlük kirliliği (`glossary/morph.py`, `extractor.py`, `auto.py`, `builder.py`):** Genel fiil/zarf/sıfat/deyim kelimeleri (`obtain`, `hence`, `directly`, `change`, `state`, `wave`, `datum` …) tek başına aday olmaz; LLM çıktısında kaynakla aynı yazılan sıradan sözcükler (`magnet → magnet`), mastar (`elde etmek`) ve çekimli (`dalganın`) hedefler sözlüğe girmez.
- **İngilizce kalan paragraflar (`translation/validator.py`, `engine.py`, `reconstruction/pipeline.py`):** Kilitsiz otomatik terimler (`origin=EXTRACTED`, `locked=False`) prompt'a rehber girer ama doğrulama hatası üretmez; yalnızca kilitli (tohum/insan onaylı) terimler zorunludur (`strict_only_locked`). `target_pattern` Türkçe `ç/c`, `p/b`, `t/d` yumuşamasını ve iyelik-çoğul uyumunu (`yükselteci ↔ yükselteçleri`, `mıknatısı ↔ mıknatıslar`) kapsar. `electrical.json` tohumuna 21 temel motor terimi (kilitli) eklendi.
- **Çince/Kiril sızıntısı (`translation/validator.py`):** Kaynakta olmayan CJK/Kiril karakterleri doğrulama hatasıdır; onarım talimatı `Write all words in Turkish Latin script.` olumlu cümlesini içerir (`□□` tofu kutuları biter).
- **Punto ve font tutarlılığı (`ingestion/ocr_backend.py`, `reconstruction/monolingual.py`, `fit.py`):** Taranmış serif sayfalarda başlık fontu `OCR-Serif-Bold` (Noto Serif Bold); çok satırlı gövde puntosu satır aralığına göre (≤ aralık/1,2) şişmez; başlık gövdeden küçük olmaz; `plan_page` sayfadaki gövde paragraflarını tek ortak puntoya eşitler (yalnızca aşırı sıkışık istisna ayrı kalır).
- **Koyu zeminli kapak yazı rengi (`ink_color`):** Koyu zeminde en parlak %12 pikselin medyanı mürekkep rengi olur.
- **İçindekiler, dönük/görünmez katmanlı sayfalar, kod listesi, çakışmalar:** İçindekiler satırları tablo sayılmaz ve satır satır çevrilir; görünmez OCR katmanlı `VECTOR` sayfalar da OCR'a gider; 90° dönük (`/Rotate`) sayfalarda silme ve yeniden basım koordinatları döndürülmüş uzaya çevrilir; satır numaralı program listeleri `CODE` olarak korunur; tablo altyazısı engelin altına atlamaz (alta hizalı yerleşim), kaynakta tek satır olan paragraf sığmayınca tek satırda küçülür.

## [1.1.0] - 2026-12-09

Ölçümlere dayalı hız, çeviri kalitesi, tipografi ve kullanım kolaylığı optimizasyonları (dijital akış ~4,5×, analiz ~13×, taranmış OCR+çeviri ~1,7× daha hızlı).

### İyileştirildi (Hız & Donanım)
- **İki aşamalı tablo tespiti (`ingestion/tables.py`, `pymupdf_backend.py`):** Taranmış sayfalarda `find_tables()` atlanır; dijital sayfalarda önce hızlı vektör taraması (`use_layout=False`, ~44 ms/sayfa) koşar ve yalnızca aday tablo çıkan nadir sayfalarda ağır ONNX layout doğrulaması çalışır (60 sayfalık dijital analiz: `102,1 sn → 7,8 sn`, **13,1× hızlanma**).
- **Paket birim sınırı & Ollama bağlam ayarları (`config.py`, `segmenter.py`):** `batch_max_units=25` ile dizin sayfalarında bağlam taşması önlendi; yerel Ollama profiline `keep_alive: "15m"` ve `options.num_ctx: 8192` eklendi.
- **Kademeli hızlı onarım (`translation/engine.py`, `llm_translator.py`):** İlk onarım denemesi `think=False` (~1 sn) ile yapılır; yalnızca başarısız olursa 2. denemede `think=True` derin onarıma çıkılır (6 sayfalık canlı testte derin onarım süresi `419,5 sn → 0 sn`, çeviri süresi **5,2× daha hızlı**).
- **Tek geçişli RapidOCR & `use_cls=False` (`ingestion/ocr_backend.py`):** Korunan şekil/tablo/formül bölgeleri beyazla maskelenip sayfa başına tek OCR geçişi yapılır (`47 kırpık → 4 sayfa`); dik taramalarda gereksiz 180° yön sınıflandırıcı kapatıldı (`TECHBOOK_OCR__USE_CLS=false`).
- **Birim düzeyi tekrar tekilleştirme (`translation/engine.py`):** Kısa tekrarlanan başlık/üst bilgi/etiketler yer tutucu bütünlüğü korunarak tek kez çevrilip tüm kopyalara uygulanır.

### İyileştirildi (Kalite & Tipografi)
- **Çok span'li kesirli sözel denklemler (`reconstruction/fit.py`):** Pay/paydası birden çok span'den oluşan sözel kesirler (`(Synchronous speed − Rotor speed) / (Synchronous speed)`) artık tek satıra ezilmeden orijinal kesir çizgisinin üstüne ve altına ortalanır.
- **BÜYÜK HARF başlık yumuşatma (`translation/llm_translator.py`):** ALL-CAPS başlıklar yer tutucu ve mühendislik kısaltmaları (`AC`, `DC`, `CEMF`, `RPM`…) korunarak modele cümle düzeninde verilir, çıkışta Türkçe büyük harfe geri çevrilir.
- **Otomatik sözlük tutarlılığı (`glossary/builder.py`, `auto.py`, `seeds/electrical.json`):** Aday terimlerle örtüşen kilitli tohum kökleri (`shunt → şönt`, `slip → kayma`) prompt'a öncelikli örnek girer; tohumla çelişen otomatik tahminler, sıfır frekanslı dizin gürültüsü ve `"in"` gibi belirsiz edat-birimler ayıklanır; `LLMTermTranslator`'a geçici hata yeniden denemesi ve `electrical` tohumuna `contact → kontak` eklendi.
- **Türkçe iyelik-çoğul doğrulaması (`translation/validator.py`):** `target_pattern` artık `"rotor çubuğu"` ↔ `"rotor çubukları"`, `"alan sargısı"` ↔ `"alan sargıları"`, `"DC motoru"` ↔ `"DC motorları"` eşleşmelerini tanır.

### Eklendi
- **`Baslat.bat`:** Windows'ta tek tıkla Ollama'yı kontrol edip başlatan, `techbook-tr web` sunucusunu açan ve tarayıcıyı `http://127.0.0.1:8000` adresine yönlendiren yerel başlatıcı.

## [1.0.0] - 2026-12-08

Faz 1 (CLI) ve Faz 2 (OCR, yerel Web arayüzü, otomatik sözlük, tablo ve görsel içi metin çevirisi) tamamlandı.

### Eklendi
- **Otomatik kitap sözlüğü (`--auto-glossary`, `--max-glossary-terms`, varsayılan 150):** karşılıksız yeni terimler çeviriden önce yerel modelle küçük partiler hâlinde çevrilip `glossary.json`'a eklenir; ilerleme olayları, Durdur ve `--resume` desteği.
- **Sözlük onayında duraklatma (`--pause-after-glossary`, web'de "Çeviriden önce sözlüğü incele"):** iş `awaiting_glossary` durumunda bekler, "Onayla ve Çeviriye Başla" ile sürer.
- **Kalıcı kişisel tohum sözlük (`~/.techbook_tr/seeds/<alan>.json`):** `glossary --save-seed` ve web'deki ★ düğmeleri; onaylanan terimler sonraki kitaplarda otomatik gelir (kullanıcı > paket).
- **Hücre bazlı tablo çevirisi (`--translate-tables/--no-translate-tables`, varsayılan açık; web'de "Tablo metinlerini çevir"):** vektörel tablolarda başlık ve açıklama hücreleri kendi hücre kutusunda çevrilir; sayı/parça kodu hücreleri, çizgiler ve dolgu renkleri değişmez, hücre taşmaları QA raporuna düşer.
- **Gömülü raster görsel içi metin çevirisi (`--translate-images`, varsayılan kapalı; web'de "Görsel içi metinleri çevir"):** dijital/karma sayfalardaki gömülü diyagram ve şekil görsellerinde (RapidOCR, güven ≥ 0,70) yalnızca doğal dil açıklamalar çevrilir; şema/pin kodları, değerler, tek/iki harfli etiketler, dikey yazılar ve telif damgaları korunur, `SCANNED` sayfalara dokunulmaz. Düz arka planda kenar rengiyle doldurma, dokulu arka planda Telea onarımı (opsiyonel `[media]` ekstrası, yedek: Pillow/NumPy); Türkçe metin Noto Sans ile orijinal renkte sığdırılır, `page.replace_image` ile yazılır. Sığmayan/çevrilemeyen etiket özgün kalır, QA'ya uyarı düşer.

## [0.2.0] - 2026-12-08

İlk resmi kararlı sürüm.

### Eklendi
- **Dijital PDF çevirisi:** İngilizce teknik kitapları düzeni koruyarak Türkçeye çevirir; kod blokları, formüller, sayılar ve birimler korunur.
- **Taranmış PDF desteği (OCR):** Metin katmanı olmayan sayfalar OCR ile okunup aynı hattan çevrilir.
- **5 mühendislik alanı:** `electrical`, `electronics`, `mechanical`, `mechatronics`, `programming` alan profilleri ve terim sözlükleri.
- **Yerel LLM:** Varsayılan `local` profil, Ollama üzerinde `qwen3:8b` ile çalışır; isteğe bağlı API profili.
- **`--resume`:** Yarıda kalan çeviri kaldığı yerden sürdürülür.
- **`qa_report.html`:** Bütünlük denetimleri ve gözden geçirilmesi gereken bloklar için kalite raporu.
- **`techbook-tr web`:** Canlı takip panelli yerel FastAPI web arayüzü (ilerleme, kalan süre tahmini).
