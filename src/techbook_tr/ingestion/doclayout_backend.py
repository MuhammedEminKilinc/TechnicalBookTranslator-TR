"""DocLayout-YOLO bölge dedektörü (opsiyonel: `pip install -e ".[layout]"`).

Faz 1'de varsayılan backend PyMuPDF sezgiselleridir; bu sınıf arayüzü ve GPU bellek
yönetimini sabitler. Model ağırlıkları ilk kullanımda Hugging Face'ten indirilir.
"""

from __future__ import annotations

import gc
from typing import Any

from .base import DetectedRegion


def _load_trusted(cls: Any, path: str) -> Any:  # pragma: no cover - model gerektirir
    """torch ≥ 2.6'da `torch.load(weights_only=True)` varsayılanı eski YOLO .pt dosyasını reddeder.

    Ağırlık bilinen Hugging Face deposundan geldiği için yalnızca bu yükleme sırasında
    `weights_only=False` kullanılır; ortam değişkeni sonra eski hâline döner.
    """
    import os

    key = "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"
    old = os.environ.get(key)
    os.environ[key] = "1"
    try:
        return cls(path)
    finally:
        if old is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = old


class DocLayoutYoloDetector:
    def __init__(
        self,
        repo_id: str = "juliozhao/DocLayout-YOLO-DocStructBench",
        filename: str = "doclayout_yolo_docstructbench_imgsz1024.pt",
        device: str = "auto",
        imgsz: int = 1024,
        conf: float = 0.25,
    ) -> None:
        self.repo_id, self.filename = repo_id, filename
        self.device, self.imgsz, self.conf = device, imgsz, conf
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            try:
                from doclayout_yolo import YOLOv10  # type: ignore[import-not-found]
                from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]
            except ImportError as e:  # pragma: no cover - opsiyonel bağımlılık
                raise RuntimeError('DocLayout-YOLO kurulu değil: pip install -e ".[layout]"') from e
            path = hf_hub_download(repo_id=self.repo_id, filename=self.filename)
            self._model = _load_trusted(YOLOv10, path)
        return self._model

    def _resolve_device(self) -> str:
        if self.device != "auto":
            return self.device
        try:
            import torch  # type: ignore[import-not-found]

            return "cuda:0" if torch.cuda.is_available() else "cpu"
        except ImportError:  # pragma: no cover
            return "cpu"

    def detect(self, page_png: bytes, page_size: tuple[float, float]) -> list[DetectedRegion]:  # pragma: no cover - GPU/model gerektirir
        import io

        import numpy as np
        from PIL import Image

        from techbook_tr.schemas import BBox

        img = Image.open(io.BytesIO(page_png)).convert("RGB")
        sx, sy = page_size[0] / img.width, page_size[1] / img.height
        res = self._load().predict(np.asarray(img), imgsz=self.imgsz, conf=self.conf,
                                   device=self._resolve_device(), verbose=False)[0]
        names = res.names
        out = []
        for xyxy, cls, score in zip(res.boxes.xyxy.tolist(), res.boxes.cls.tolist(),
                                    res.boxes.conf.tolist(), strict=False):
            x0, y0, x1, y1 = xyxy
            out.append(DetectedRegion(label=str(names[int(cls)]),
                                      bbox=BBox(x0=x0 * sx, y0=y0 * sy, x1=x1 * sx, y1=y1 * sy),
                                      score=float(score)))
        return out

    def release(self) -> None:
        """Modeli bırakır ve CUDA önbelleğini boşaltır (LLM aşamasından önce çağrılır)."""
        self._model = None
        gc.collect()
        try:
            import torch  # type: ignore[import-not-found]

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except ImportError:
            pass
