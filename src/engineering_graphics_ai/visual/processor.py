"""Visual input validation, PDF rendering, and multimodal observation helpers."""

from __future__ import annotations

import io
from typing import Any

from engineering_graphics_ai.representation.models import (
    EpistemicStatus,
    FindingMethod,
    VisualObservation,
)

ALLOWED_IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp"})
ALLOWED_PDF_EXTENSIONS = frozenset({".pdf"})
MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MiB

_MEDIA_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".pdf": "application/pdf",
}


def validate_visual_upload(filename: str, data: bytes) -> tuple[str, str]:
    """Validate extension, size, and magic bytes. Returns (ext, media_type)."""
    lower = filename.lower()
    ext = ""
    for candidate in (*ALLOWED_IMAGE_EXTENSIONS, *ALLOWED_PDF_EXTENSIONS):
        if lower.endswith(candidate):
            ext = candidate
            break
    if not ext:
        raise ValueError(
            f"Unsupported visual file type for '{filename}'. Allowed: PNG, JPG, JPEG, WEBP, PDF."
        )
    if not data:
        raise ValueError("Uploaded file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError(f"Uploaded file exceeds maximum allowed size ({MAX_UPLOAD_BYTES // (1024 * 1024)} MiB).")

    # Basic magic-byte check
    if ext == ".png" and not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("File extension is .png but content lacks PNG magic bytes.")
    if ext in (".jpg", ".jpeg") and not data.startswith(b"\xff\xd8\xff"):
        raise ValueError("File extension is JPEG but content lacks JPEG magic bytes.")
    if ext == ".webp" and not (data[:4] == b"RIFF" and data[8:12] == b"WEBP"):
        raise ValueError("File extension is .webp but content lacks WEBP header.")
    if ext == ".pdf" and not data.startswith(b"%PDF"):
        raise ValueError("File extension is .pdf but content lacks PDF header.")

    return ext, _MEDIA_TYPES[ext]


def inspect_visual_bytes(filename: str, data: bytes) -> tuple[VisualObservation, list[tuple[bytes, str]]]:
    """Extract deterministic metadata and prepare (image_bytes, mime_type) pairs for Gemini vision."""
    ext, media_type = validate_visual_upload(filename, data)
    images_for_llm: list[tuple[bytes, str]] = []
    width: int | None = None
    height: int | None = None
    page_count: int | None = None
    uncertainties: list[str] = []

    if ext in ALLOWED_PDF_EXTENSIONS:
        import pymupdf

        doc = pymupdf.open(stream=data, filetype="pdf")
        try:
            page_count = len(doc)
            if page_count == 0:
                uncertainties.append("PDF contains 0 pages.")
            else:
                # Render up to first 2 pages for visual inspection
                for idx in range(min(page_count, 2)):
                    page = doc[idx]
                    pix = page.get_pixmap(dpi=150)
                    png_bytes = pix.tobytes("png")
                    if idx == 0:
                        width, height = pix.width, pix.height
                    images_for_llm.append((png_bytes, "image/png"))
                if page_count > 2:
                    uncertainties.append(f"PDF has {page_count} pages; visual reasoning inspects the first 2 pages.")
        finally:
            doc.close()
    else:
        from PIL import Image

        with Image.open(io.BytesIO(data)) as img:
            width, height = img.size
            if width < 200 or height < 200:
                uncertainties.append(
                    f"Low image resolution ({width}x{height}px); small annotations or dimensions may be unreadable."
                )
        images_for_llm.append((data, media_type))

    obs = VisualObservation(
        filename=filename,
        media_type=media_type,
        width=width,
        height=height,
        page_count=page_count,
        uncertainties=uncertainties,
        status=EpistemicStatus.OBSERVED,
        method=FindingMethod.DETERMINISTIC,
    )
    return obs, images_for_llm
