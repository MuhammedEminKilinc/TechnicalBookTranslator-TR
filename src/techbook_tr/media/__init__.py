"""Gömülü raster şekil/diyagram içi metin çevirisi (Faz 2 Adım 6).

  detector: görseldeki metin kutularını RapidOCR ile bulur, çevrilmeyecekleri (kısa şema
            kodları, değerler, dikey yazı, telif) eler, kalanları `IMAGE_LABEL` bloğu yapar.
  inpaint:  özgün metni siler (düz arka plan: kenar rengiyle doldurma; dokulu: Telea/yedek) ve
            Türkçe metni sığdırarak basar.
  apply:    çevrilmiş blokları görsele işler, PDF'te `page.replace_image` ile değiştirir.
"""

from .apply import apply_image_labels
from .detector import attach_image_labels

__all__ = ["apply_image_labels", "attach_image_labels"]
