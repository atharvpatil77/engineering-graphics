"""Local CPU OCR module (RapidOCR / ONNXRuntime) with thread-safe lazy loading.

Separates raw OCR text extraction from downstream deterministic solver or LLM
geometric interpretation. Works completely offline even when Gemini quota is exhausted.
"""

from __future__ import annotations

import io
import threading
from typing import Any

import numpy as np
from PIL import Image

_OCR_INSTANCE: Any = None
_OCR_LOCK = threading.Lock()


def is_ocr_available() -> bool:
    try:
        from rapidocr_onnxruntime import RapidOCR  # noqa: F401

        return True
    except ImportError:
        return False


def _get_ocr() -> Any:
    global _OCR_INSTANCE
    if _OCR_INSTANCE is not None:
        return _OCR_INSTANCE
    with _OCR_LOCK:
        if _OCR_INSTANCE is None:
            from rapidocr_onnxruntime import RapidOCR

            _OCR_INSTANCE = RapidOCR()
    return _OCR_INSTANCE


def extract_text_local_ocr(image_bytes: bytes) -> dict[str, Any]:
    """Run local CPU OCR on PNG/JPG/WEBP bytes and return structured text + confidences."""
    if not is_ocr_available():
        return {
            "available": False,
            "text": "",
            "lines": [],
            "mean_confidence": 0.0,
            "backend": "unavailable",
        }

    with Image.open(io.BytesIO(image_bytes)) as img:
        rgb = np.array(img.convert("RGB"))

    ocr = _get_ocr()
    raw_res, _ = ocr(rgb)
    lines: list[dict[str, Any]] = []
    texts: list[str] = []
    confs: list[float] = []

    if raw_res:
        for item in raw_res:
            # RapidOCR item: [bbox, text, confidence]
            if len(item) >= 3:
                txt = str(item[1]).strip()
                conf = float(item[2])
                if txt:
                    texts.append(txt)
                    confs.append(conf)
                    lines.append({"text": txt, "confidence": round(conf, 4)})

    return {
        "available": True,
        "text": " ".join(texts),
        "lines": lines,
        "mean_confidence": round(sum(confs) / len(confs), 4) if confs else 0.0,
        "backend": "rapidocr_onnxruntime",
    }
