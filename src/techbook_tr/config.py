"""Çalışma ayarları ve LLM profilleri (API ve yerel Ollama).

Ortam değişkenleri `TECHBOOK_` önekiyle okunur, iç içe alanlar `__` ile ayrılır:
    TECHBOOK_PROFILE=local
    TECHBOOK_PROFILES__LOCAL__FAST_MODEL=ollama_chat/qwen3:8b
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from .domains import ALL_DOMAINS


class LLMProfile(BaseModel):
    """Bir çalışma modu: hangi modeller, hangi uç nokta, hangi eşzamanlılık."""

    kind: Literal["api", "local"]
    fast_model: str
    strong_model: str
    glossary_model: str | None = None  # None → strong_model
    api_base: str | None = None
    max_concurrency: int = Field(default=4, ge=1)
    requests_per_minute: int = Field(default=50, ge=1)
    timeout_s: float = Field(default=120.0, gt=0)
    batch_min_words: int = Field(default=400, ge=50)
    batch_max_words: int = Field(default=600, ge=50)
    #: Tek paketteki en fazla birim sayısı (dizin gibi kısa bloklu sayfalarda bağlam taşmasını önler)
    batch_max_units: int = Field(default=25, ge=1, le=999)
    #: Düşünme (reasoning) modu: None → istekte hiç gönderilmez (modelin varsayılanı).
    #: Ollama'da /api/chat'in üst düzey `think` alanına gider (qwen3 vb. düşünen modeller).
    think: bool | None = None
    #: Onarım (repair) ve zor bloklar için ayrı değer; None → `think` kullanılır.
    think_on_repair: bool | None = None
    #: Sağlayıcıya olduğu gibi iletilecek ek alanlar (normal çağrı / onarım çağrısı).
    extra_body: dict[str, Any] = Field(default_factory=dict)
    extra_body_repair: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _batch_window(self) -> LLMProfile:
        if self.batch_min_words > self.batch_max_words:
            raise ValueError("batch_min_words > batch_max_words")
        return self

    def request_extra_body(self, repair: bool = False) -> dict[str, Any]:
        """Bir LLM çağrısının `extra_body` alanı: think + profil ekleri.

        Normal çeviri: `think`; onarım/zor blok: `think_on_repair` (yoksa `think`).
        """
        body: dict[str, Any] = dict(self.extra_body)
        if repair:
            for k, v in self.extra_body_repair.items():
                if isinstance(v, dict) and isinstance(body.get(k), dict):
                    body[k] = {**body[k], **v}
                else:
                    body[k] = v
        think = self.think_on_repair if repair and self.think_on_repair is not None else self.think
        if think is not None:
            body["think"] = think
        return body


def default_profiles() -> dict[str, LLMProfile]:
    return {
        "api": LLMProfile(
            kind="api",
            fast_model="anthropic/claude-haiku-5-5",
            strong_model="anthropic/claude-sonnet-5-5",
            glossary_model="anthropic/claude-sonnet-5-5",
            max_concurrency=4,
        ),
        "local": LLMProfile(
            kind="local",
            # 8 GB VRAM sınıfı GPU'da kıyas: qwen3:8b think=False %100 GPU (~5.6 GB,
            # ~24 tok/sn) ve sözlüğe tam uyum; qwen2.5:14b CPU'ya taştı, aya-expanse:8b sözlüğü ezdi.
            fast_model="ollama_chat/qwen3:8b",
            strong_model="ollama_chat/qwen3:8b",
            api_base="http://localhost:11434",
            think=False,  # normal çeviri: hızlı, düşünmesiz
            think_on_repair=True,  # onarım / zor bloklar: düşünerek
            extra_body={"keep_alive": "15m", "options": {"num_ctx": 8192, "seed": 42}},
            max_concurrency=1,
            requests_per_minute=600,
            timeout_s=600.0,
        ),
    }


class LayoutSettings(BaseModel):
    backend: Literal["pymupdf", "doclayout"] = "pymupdf"
    #: Etkin alan profilleri; kitaba göre daraltılabilir (CLI: --domain electronics,programming)
    domains: list[str] = Field(default_factory=lambda: list(ALL_DOMAINS))
    device: Literal["cuda", "cpu", "auto"] = "auto"
    #: Layout bittikten sonra YOLO modelini bırak ve CUDA önbelleğini boşalt (8 GB VRAM).
    release_gpu_after_layout: bool = True
    min_font_size_pt: float = 5.0  # altı: telif satırı → çevrilmez
    short_label_max_len: int = 4  # şekil içindeki ≤4 karakterli büyük harf/rakam etiketleri → çevrilmez
    figure_label_max_len: int = 12  # şekil dışında profil eşleşmesiyle etiket sayılacak en uzun metin
    #: Vektörel tabloların başlık/açıklama hücrelerini kendi hücrelerinde çevir (Adım 5)
    translate_tables: bool = True


class OcrSettings(BaseModel):
    """Taranmış sayfalar: DocLayout-YOLO bölge tespiti + RapidOCR (Faz 2 Adım 1)."""

    #: auto: SCANNED ve metin katmanı görünmez MIXED sayfalar OCR'a gider; always: tüm sayfalar
    mode: Literal["auto", "always", "off"] = "auto"
    #: OCR için sayfa görüntüsü çözünürlüğü
    dpi: int = Field(default=300, ge=72, le=600)
    #: Bölge tespiti görüntüsünün uzun kenarı (px); model 1024'te çalışır
    layout_long_side: int = Field(default=1600, ge=512, le=4096)
    #: DocLayout-YOLO'yu ayrı süreçte çalıştır: layout bitince süreç kapanır, CUDA bağlamı dahil
    #: tüm VRAM boşalır (yalnızca empty_cache ~0,4 GB bağlamı bırakır)
    isolate_gpu: bool = True
    #: Bu skorun altındaki bölgeler yok sayılır
    min_region_score: float = Field(default=0.3, ge=0, le=1)
    #: Bu OCR güveninin altındaki satır (satır içi formül, sembol) korunur, çevrilmez
    min_line_score: float = Field(default=0.5, ge=0, le=1)
    #: OCR satır kutusu yüksekliği / font boyutu (DBNet kutuları harf yüksekliğinden geniştir)
    line_height_ratio: float = Field(default=1.25, gt=0.5, le=3)
    #: Bölgelere düşmeyen bu kadar (OCR dpi'sinde) mürekkep pikseli varsa sayfa ayrıca OCR'lanır
    orphan_min_ink_px: int = Field(default=1500, ge=0)
    #: OCR motoru ONNX'i CPU'da çalıştırır: VRAM'e hiç dokunmaz (qwen3:8b'ye tam yer kalır)
    ocr_on_gpu: bool = False
    #: RapidOCR yön (180° ters) sınıflandırıcısı: dik kitap taramalarında kapalı (~2,9x daha hızlı)
    use_cls: bool = False
    #: Korunan bölgeleri maskeleyip sayfa başına tek tam-sayfa OCR geçişi (kırpık başı CNN yükünü keser)
    single_pass_ocr: bool = True


class MediaSettings(BaseModel):
    """Gömülü raster şekil/diyagram içi metin çevirisi (Faz 2 Adım 6)."""

    #: Varsayılan kapalı; CLI `--translate-images`, web "Görsel içi metinleri çevir"
    translate_images: bool = False
    #: Bu OCR güveninin altındaki kutular dokunulmadan kalır
    min_score: float = Field(default=0.70, ge=0, le=1)
    #: Bu kenar uzunluğunun (px) altındaki görseller (ikon, madde işareti) atlanır
    min_image_px: int = Field(default=120, ge=16)
    #: Sayfa alanının bu oranından büyük görseller tam sayfa tarama sayılır, atlanır
    max_page_cover: float = Field(default=0.80, gt=0, le=1)
    #: OCR'dan önce küçük görselin uzun kenarı bu değere kadar büyütülür (px)
    ocr_target_px: int = Field(default=1600, ge=400, le=4000)
    #: Düz arka plan kararı: kutu çevresindeki halka piksellerinin ≥%85'i medyan renkten en çok
    #: bu kadar (kanal başına) sapıyorsa düz doldurma; aksi halde Telea ile onarım
    flat_tol: int = Field(default=8, ge=1, le=64)
    #: Türkçe metin orijinal yazı boyutunun en az bu katına kadar küçülebilir
    min_scale: float = Field(default=0.55, gt=0.2, le=1)
    #: Çeviri satırı, özgün kutudan en fazla bu oranda geniş olabilir (görsel sınırları içinde)
    max_grow: float = Field(default=0.35, ge=0, le=1)
    #: Görsel başına en çok açıklama
    max_labels_per_image: int = Field(default=60, ge=1)


class FitSettings(BaseModel):
    min_line_height: float = 1.0  # 0.9 alt uzantıları çakıştırıyor
    #: Serif gövde bloklarda normal taban (Noto Serif ğ/ş/ç kuyrukları ~1.36 em); 1.0 son çare
    serif_min_line_height: float = 1.15
    min_scale: float = 0.75
    min_font_size_pt: float = 6.5
    #: v1.5.0: sığmayan blok önce yatay ölçekle (puntoyu koruyarak) daraltılır; 1.0 = kapalı
    hscale_min: float = Field(default=0.90, gt=0.5, le=1.0)
    hscale_steps: tuple[float, ...] = (0.95, 0.92, 0.90)
    #: v1.5.0: aynı sayfadaki gövde paragrafları tek puntoda basılır (yalnız OCR sayfalarında değil)
    unify_body: bool = True
    #: Belge geneli gövde puntosu tavanı: bütün sayfalar yaklaşık aynı gövde puntosuna iner
    doc_body_cap: bool = True
    #: Tavan = sayfa ortak puntolarının bu çeyreklik değeri (0.25 = alt çeyrek), ama medyanın
    #: `cap_floor_ratio` katından küçük olmaz (tek yoğun sayfa bütün kitabı küçültmesin)
    cap_quantile: float = Field(default=0.25, ge=0, le=1)
    cap_floor_ratio: float = Field(default=0.9, gt=0, le=1)


class QASettings(BaseModel):
    """qa/ kalite kapıları ve görsel rapor."""

    #: Orijinal ↔ çıktı piksel farkı için render çözünürlüğü (düşük: hızlı, tüm sayfalar)
    diff_dpi: int = Field(default=50, ge=20, le=300)
    #: Rapor önizleme/fark PNG çözünürlüğü (yalnızca sorunlu/istenen sayfalar)
    preview_dpi: int = Field(default=90, ge=30, le=300)
    #: Gri tonda bu kadar (0-255) fark eden piksel "değişti" sayılır (kenar yumuşatma gürültüsü altı)
    pixel_tol: int = Field(default=64, ge=1, le=255)
    #: Metin alanları dışında en az bu kadar piksel değişirse GRAPHICS_CHANGED
    min_changed_pixels: int = Field(default=30, ge=1)
    #: Raporda görsel üretilecek en fazla sayfa (sorun sayısına göre öncelikli)
    max_visual_pages: int = Field(default=40, ge=0)
    #: Kaynak bloktaki sayılar çıktı PDF'inde aynı bölgede bulunmalı
    check_numbers: bool = True


class TranslationSettings(BaseModel):
    #: Doğrulamadan geçemeyen birim için en fazla hedefli onarım çağrısı (think=True)
    max_repair_attempts: int = Field(default=2, ge=0)
    #: Pakete bağlam olarak eklenecek önceki çevrilmiş birim sayısı
    context_units: int = Field(default=2, ge=0)
    #: Etiket bütünlüğü bozulan paketi ikiye bölüp yeniden dene
    split_on_tag_error: bool = True
    review_file: str = "needs_review.json"
    #: translated.json bu kadar birimde bir kaydedilir (kesintide --resume kaldığı yerden sürer)
    checkpoint_units: int = Field(default=40, ge=1)
    #: Taşan/çakışan birimler için yerleşim geri beslemeli kısa-çeviri turu sayısı (0 = kapalı)
    shorten_rounds: int = Field(default=3, ge=0, le=3)


class GlossarySettings(BaseModel):
    #: Kitapta karşılığı olmayan yeni terimleri LLM ile otomatik çevir (`--auto-glossary`)
    auto: bool = False
    #: Otomatik çeviriye giden en fazla yeni terim (puana göre en önemliler)
    max_terms: int = Field(default=150, ge=0)
    #: LLM'e tek seferde giden terim sayısı (8B modellerde küçük partiler daha isabetli)
    batch_size: int = Field(default=15, ge=1, le=100)
    #: Kullanıcının kalıcı tohum sözlük dizini (`<alan>.json`); paket tohumlarının üstüne yazar
    user_seed_dir: Path = Path("~/.techbook_tr/seeds")

    def resolved_seed_dir(self) -> Path:
        return self.user_seed_dir.expanduser()


class QualitySettings(BaseModel):
    """Kalite kapısı: birim/sayfa/belge skoru, otomatik hakem ve vitrin hedefleri (v1.4.0)."""

    enabled: bool = True
    #: Belge skoru bu değerin altındaysa iş "kalite uyarılı" biter (PDF yine indirilebilir)
    min_score: float = Field(default=95, ge=0, le=100)
    #: Skor ağırlıkları: bütünlük, terim, eksiksizlik, yabancı yazı, hakem (hakem yoksa yeniden dağıtılır)
    w_integrity: float = Field(default=30, ge=0)
    w_terms: float = Field(default=20, ge=0)
    w_completeness: float = Field(default=20, ge=0)
    w_foreign: float = Field(default=15, ge=0)
    w_judge: float = Field(default=15, ge=0)
    #: İkinci kontrol: yerel LLM hakemi (incelemeye düşen, onarılan ve vitrin birimlerinde)
    judge: bool = True
    judge_batch: int = Field(default=8, ge=1, le=30)
    #: Hakem puanı bu değer ve üstündeyse yumuşak gerekçeli inceleme maddesi otomatik kabul edilir
    judge_accept_min: float = Field(default=85, ge=0, le=100)
    #: Hakem puanı bu değerin altındaysa birim "düşük puanlı" sayılır (DeepL adayı)
    judge_low: float = Field(default=80, ge=0, le=100)
    #: Vitrin: kapak + izleyen bu kadar sayfa
    showcase_pages: int = Field(default=10, ge=0)
    showcase_min: float = Field(default=98, ge=0, le=100)
    #: Her bölümün ilk bu kadar sayfası
    section_pages: int = Field(default=3, ge=0)
    section_min: float = Field(default=95, ge=0, le=100)
    #: Çözülmemiş inceleme birimi oranı üst sınırı
    max_unresolved_ratio: float = Field(default=0.02, ge=0, le=1)
    #: Hiçbir sayfa bu skorun altında kalmamalı
    page_floor: float = Field(default=80, ge=0, le=100)


class DeepLSettings(BaseModel):
    """İsteğe bağlı ikinci çeviri motoru; yalnızca başarısız/düşük puanlı birimlerde, anahtar varsa.

    Anahtar yalnızca ortamdan okunur (`TECHBOOK_DEEPL__API_KEY`); dosyaya/belleğe yazılmaz.
    """

    api_key: SecretStr | None = None
    enabled: bool = True
    #: Kota bu orana inince DeepL kendiliğinden kapanır
    min_remaining_ratio: float = Field(default=0.10, ge=0, le=1)
    timeout_s: float = Field(default=30, gt=0)
    #: Test/özel uç nokta; boşsa anahtara göre api-free / api sunucusu
    base_url: str | None = None

    @property
    def active(self) -> bool:
        return bool(self.enabled and self.api_key is not None and self.api_key.get_secret_value())


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="TECHBOOK_", env_nested_delimiter="__", extra="forbid"
    )

    #: Kaynak dil: auto → PDF'ten algılanır (en | zh | ja); Türkçe hedef sabittir
    source_lang: Literal["auto", "en", "zh", "ja", "de"] = "auto"
    target_lang: str = "tr"
    profile: str = "local"  # önce yerel Ollama, api alternatif
    profiles: dict[str, LLMProfile] = Field(default_factory=default_profiles)
    layout: LayoutSettings = LayoutSettings()
    fit: FitSettings = FitSettings()
    ocr: OcrSettings = OcrSettings()
    media: MediaSettings = MediaSettings()
    translation: TranslationSettings = TranslationSettings()
    qa: QASettings = QASettings()
    glossary: GlossarySettings = GlossarySettings()
    quality: QualitySettings = QualitySettings()
    deepl: DeepLSettings = DeepLSettings()
    work_dir: Path = Path(".techbook_tr")
    cache_path: Path = Path(".techbook_tr/cache.sqlite")
    review_confidence_threshold: float = Field(default=0.6, ge=0, le=1)

    @field_validator("profiles", mode="before")
    @classmethod
    def _merge_profile_overrides(cls, value: Any) -> Any:
        """Ortamdan gelen kısmi profil (TECHBOOK_PROFILES__LOCAL__THINK=true) varsayılanın üstüne yazılır."""
        if not isinstance(value, dict):
            return value
        defaults = default_profiles()
        merged: dict[str, Any] = {}
        for name, prof in value.items():
            if isinstance(prof, dict) and name in defaults:
                base = defaults[name].model_dump()
                for k, v in prof.items():
                    if k in ("extra_body", "extra_body_repair") and isinstance(v, dict) and isinstance(base.get(k), dict):
                        merged_eb = dict(base[k])
                        for ek, ev in v.items():
                            if isinstance(ev, dict) and isinstance(merged_eb.get(ek), dict):
                                merged_eb[ek] = {**merged_eb[ek], **ev}
                            else:
                                merged_eb[ek] = ev
                        base[k] = merged_eb
                    else:
                        base[k] = v
                merged[name] = base
            else:
                merged[name] = prof
        return {**{k: v for k, v in defaults.items() if k not in merged}, **merged}

    @model_validator(mode="after")
    def _profile_exists(self) -> Settings:
        if self.profile not in self.profiles:
            raise ValueError(f"bilinmeyen profil: {self.profile} (mevcut: {sorted(self.profiles)})")
        return self

    @model_validator(mode="after")
    def _domains_exist(self) -> Settings:
        from .domains import PROFILES

        bad = [d for d in self.layout.domains if d not in PROFILES]
        if bad:
            raise ValueError(f"bilinmeyen alan profili: {bad} (mevcut: {sorted(PROFILES)})")
        return self

    @property
    def active_profile(self) -> LLMProfile:
        return self.profiles[self.profile]
