"""EasyOCR wrapper with Hindi/Devanagari support and graceful error handling.

Important limitation: EasyOCR's pretrained Hindi model is primarily designed
for modern printed Devanagari. Accuracy on stylized, degraded, or historical
handwritten Sanskrit manuscripts is unverified unless explicitly benchmarked
against annotated ground-truth folios.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class OCRBlock:
    """Single detected text region returned by EasyOCR."""

    text: str
    confidence: float
    bbox: List[List[int]]


@dataclass
class OCRResult:
    """Structured result from running OCR on a manuscript image."""

    success: bool
    text: str = ""
    blocks: List[OCRBlock] = field(default_factory=list)
    mean_confidence: float = 0.0
    languages: Tuple[str, ...] = ("hi",)
    error_message: str = ""


class OCREngine:
    """Lazy-loading EasyOCR engine configured for Devanagari (Hindi) extraction."""

    def __init__(self, languages: Sequence[str] = ("hi",), use_gpu: bool = False) -> None:
        normalized = tuple(dict.fromkeys(lang.strip().lower() for lang in languages if lang.strip()))
        if not normalized:
            normalized = ("hi",)
        self.languages: Tuple[str, ...] = normalized
        self.use_gpu: bool = bool(use_gpu)
        self._reader = None

    def _load_reader(self):
        """Initialize the EasyOCR Reader lazily so app startup stays fast."""
        if self._reader is not None:
            return self._reader

        try:
            import easyocr  # type: ignore import-not-found
        except ImportError as exc:
            raise RuntimeError(
                "EasyOCR is not installed. Run `pip install easyocr` (and ensure PyTorch is installed)."
            ) from exc

        logger.info("Initializing EasyOCR reader for languages=%s, gpu=%s", self.languages, self.use_gpu)
        self._reader = easyocr.Reader(
            list(self.languages),
            gpu=self.use_gpu,
            verbose=False,
        )
        return self._reader

    def extract_text(
        self,
        image: np.ndarray,
        min_confidence: float = 0.0,
        paragraph: bool = False,
    ) -> OCRResult:
        """Extract Devanagari text from a grayscale or BGR/RGB image array.

        Never raises unhandled exceptions to the UI layer; failures are returned
        in ``OCRResult.error_message``.
        """
        if image is None or not isinstance(image, np.ndarray) or image.size == 0:
            return OCRResult(
                success=False,
                languages=self.languages,
                error_message="No valid image provided for OCR.",
            )

        try:
            reader = self._load_reader()
        except Exception as exc:  # noqa: BLE001 - intentional UI boundary guard
            logger.exception("Failed to initialize EasyOCR reader")
            return OCRResult(
                success=False,
                languages=self.languages,
                error_message=(
                    f"Could not load EasyOCR ({type(exc).__name__}): {exc}. "
                    "On first run, EasyOCR requires internet access to download Hindi model weights. "
                    "You can also load sample manuscript text in the OCR Results or Chat tabs to test RAG immediately."
                ),
            )

        try:
            raw_results = reader.readtext(
                image,
                detail=1,
                paragraph=paragraph,
            )
        except Exception as exc:  # noqa: BLE001 - intentional UI boundary guard
            logger.exception("EasyOCR readtext failed")
            return OCRResult(
                success=False,
                languages=self.languages,
                error_message=f"OCR extraction failed ({type(exc).__name__}): {exc}",
            )

        blocks: List[OCRBlock] = []
        lines: List[str] = []
        confidences: List[float] = []

        for item in raw_results:
            if paragraph and len(item) == 2:
                bbox_raw, text = item
                conf = 1.0
            elif len(item) >= 3:
                bbox_raw, text, conf = item[0], item[1], float(item[2])
            else:
                continue

            cleaned = str(text).strip()
            if not cleaned or conf < min_confidence:
                continue

            bbox = [[int(round(pt[0])), int(round(pt[1]))] for pt in bbox_raw]
            blocks.append(OCRBlock(text=cleaned, confidence=round(conf, 3), bbox=bbox))
            lines.append(cleaned)
            confidences.append(conf)

        joined_text = "\n".join(lines).strip()
        mean_conf = float(np.mean(confidences)) if confidences else 0.0

        return OCRResult(
            success=True,
            text=joined_text,
            blocks=blocks,
            mean_confidence=round(mean_conf, 3),
            languages=self.languages,
        )


def draw_ocr_boxes(image_rgb: np.ndarray, blocks: Sequence[OCRBlock]) -> np.ndarray:
    """Return a copy of ``image_rgb`` with crisp navy/red bounding boxes around OCR detections."""
    canvas = image_rgb.copy()
    if canvas.ndim == 2:
        canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2RGB)

    for block in blocks:
        if len(block.bbox) < 4:
            continue
        pts = np.array(block.bbox, dtype=np.int32).reshape((-1, 1, 2))
        # Primary navy for >= 0.50 confidence, muted crimson for lower confidence
        color = (23, 43, 77) if block.confidence >= 0.5 else (196, 77, 77)
        cv2.polylines(canvas, [pts], isClosed=True, color=color, thickness=2)

    return canvas


def is_easyocr_available() -> Tuple[bool, Optional[str]]:
    """Lightweight check whether the ``easyocr`` and ``torch`` packages are importable."""
    missing = []
    for pkg in ("torch", "easyocr"):
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    if missing:
        return False, f"Missing package(s): {', '.join(missing)}"
    return True, None


def get_ocr_status() -> Tuple[bool, str]:
    """Return honest live availability status for EasyOCR + PyTorch."""
    ok, err = is_easyocr_available()
    if not ok:
        return False, err or "Not installed"
    try:
        import easyocr  # type: ignore import-not-found

        return True, f"Installed (v{getattr(easyocr, '__version__', 'ready')})"
    except Exception as exc:  # noqa: BLE001
        return False, f"Import error: {exc}"

