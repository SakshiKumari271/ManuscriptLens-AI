"""OpenCV computer vision preprocessing pipeline for manuscript images.

Provides grayscale conversion, noise removal, contrast/sharpness enhancement,
and adaptive thresholding with configurable parameters and image quality metrics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Literal, Tuple

import cv2
import numpy as np
from PIL import Image

DenoiseMethod = Literal["Gaussian", "Bilateral", "Median", "Non-Local Means", "None"]
ThresholdMethod = Literal["Gaussian", "Mean"]


@dataclass
class ProcessingParams:
    """User-configurable parameters for manuscript image preprocessing."""

    denoise_method: DenoiseMethod = "Bilateral"
    denoise_strength: int = 5  # Odd kernel size / strength scale (1..15)
    apply_clahe: bool = True
    clahe_clip_limit: float = 2.0
    clahe_tile_size: int = 8
    apply_sharpen: bool = False
    sharpen_amount: float = 0.6
    apply_threshold: bool = True
    threshold_method: ThresholdMethod = "Gaussian"
    threshold_block_size: int = 21  # Must be odd >= 3
    threshold_c: int = 10
    deskew: bool = False


@dataclass
class ProcessingResult:
    """Outputs and diagnostic statistics from the preprocessing pipeline."""

    original_rgb: np.ndarray
    grayscale: np.ndarray
    denoised: np.ndarray
    enhanced: np.ndarray
    thresholded: np.ndarray
    final_output: np.ndarray
    deskew_angle: float
    metrics: Dict[str, object]


def pil_to_bgr(pil_image: Image.Image) -> np.ndarray:
    """Convert a PIL image (any mode) into an OpenCV BGR uint8 ndarray."""
    rgb = np.array(pil_image.convert("RGB"), dtype=np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def bgr_to_rgb(bgr_image: np.ndarray) -> np.ndarray:
    """Convert an OpenCV BGR or grayscale image to RGB uint8 for display."""
    if bgr_image.ndim == 2:
        return cv2.cvtColor(bgr_image, cv2.COLOR_GRAY2RGB)
    return cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)


def ensure_odd(value: int, minimum: int = 3) -> int:
    """Force an integer kernel/block size to be odd and >= ``minimum``."""
    v = max(minimum, int(value))
    return v if v % 2 == 1 else v + 1


def _estimate_deskew_angle(gray: np.ndarray) -> float:
    """Estimate small skew angle (degrees) using foreground pixel minimum-area rect."""
    inverted = cv2.bitwise_not(
        cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    )
    coords = np.column_stack(np.where(inverted > 0))
    if coords.shape[0] < 100:
        return 0.0
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    elif angle > 45:
        angle = 90 - angle
    else:
        angle = -angle
    # Ignore extreme rotations that are likely noise or vertical margins.
    if abs(angle) < 0.3 or abs(angle) > 15.0:
        return 0.0
    return float(angle)


def _rotate_image(gray: np.ndarray, angle: float) -> np.ndarray:
    """Rotate a grayscale image around its center with border replication."""
    h, w = gray.shape[:2]
    matrix = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    return cv2.warpAffine(
        gray,
        matrix,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def apply_denoising(
    gray: np.ndarray, method: DenoiseMethod, strength: int
) -> np.ndarray:
    """Apply selected noise removal filter to a grayscale image."""
    if method == "None":
        return gray.copy()

    k = ensure_odd(strength, minimum=3)
    if method == "Gaussian":
        return cv2.GaussianBlur(gray, (k, k), 0)
    if method == "Median":
        return cv2.medianBlur(gray, k)
    if method == "Bilateral":
        sigma = float(max(20, strength * 10))
        return cv2.bilateralFilter(gray, d=min(k, 11), sigmaColor=sigma, sigmaSpace=sigma)
    if method == "Non-Local Means":
        h_param = float(max(3, min(20, strength * 1.4)))
        return cv2.fastNlMeansDenoising(gray, None, h=h_param, templateWindowSize=7, searchWindowSize=21)
    raise ValueError(f"Unsupported denoising method: {method}")


def apply_enhancement(
    gray: np.ndarray,
    apply_clahe: bool,
    clahe_clip_limit: float,
    clahe_tile_size: int,
    apply_sharpen: bool,
    sharpen_amount: float,
) -> np.ndarray:
    """Apply CLAHE local contrast enhancement and optional unsharp masking."""
    result = gray.copy()
    if apply_clahe:
        tile = max(2, min(16, int(clahe_tile_size)))
        clahe = cv2.createCLAHE(
            clipLimit=max(0.5, float(clahe_clip_limit)),
            tileGridSize=(tile, tile),
        )
        result = clahe.apply(result)

    if apply_sharpen and sharpen_amount > 0:
        blurred = cv2.GaussianBlur(result, (0, 0), sigmaX=1.5)
        alpha = 1.0 + float(sharpen_amount)
        beta = -float(sharpen_amount)
        result = cv2.addWeighted(result, alpha, blurred, beta, 0)

    return result


def apply_adaptive_threshold(
    gray: np.ndarray,
    method: ThresholdMethod,
    block_size: int,
    c_value: int,
) -> np.ndarray:
    """Binarize a grayscale image using adaptive thresholding."""
    adaptive_method = (
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C
        if method == "Gaussian"
        else cv2.ADAPTIVE_THRESH_MEAN_C
    )
    bs = ensure_odd(block_size, minimum=3)
    return cv2.adaptiveThreshold(
        gray,
        255,
        adaptive_method,
        cv2.THRESH_BINARY,
        bs,
        int(c_value),
    )


def compute_image_metrics(gray_before: np.ndarray, gray_after: np.ndarray) -> Dict[str, object]:
    """Compute lightweight contrast and sharpness diagnostics."""
    h, w = gray_before.shape[:2]
    contrast_before = float(np.std(gray_before))
    contrast_after = float(np.std(gray_after))
    sharp_before = float(cv2.Laplacian(gray_before, cv2.CV_64F).var())
    sharp_after = float(cv2.Laplacian(gray_after, cv2.CV_64F).var())
    return {
        "resolution": f"{w} × {h} px",
        "width": int(w),
        "height": int(h),
        "contrast_before": round(contrast_before, 1),
        "contrast_after": round(contrast_after, 1),
        "sharpness_before": round(sharp_before, 1),
        "sharpness_after": round(sharp_after, 1),
    }


def preprocess_manuscript(
    image: Image.Image | np.ndarray,
    params: ProcessingParams | None = None,
) -> ProcessingResult:
    """Run the full OpenCV manuscript preprocessing pipeline.

    Args:
        image: Input PIL image or OpenCV BGR ndarray.
        params: Optional ``ProcessingParams`` controlling each pipeline stage.

    Returns:
        ``ProcessingResult`` containing every intermediate stage and diagnostics.
    """
    cfg = params or ProcessingParams()

    if isinstance(image, Image.Image):
        bgr = pil_to_bgr(image)
    elif isinstance(image, np.ndarray):
        if image.ndim == 2:
            bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.ndim == 3 and image.shape[2] == 4:
            bgr = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        elif image.ndim == 3 and image.shape[2] == 3:
            bgr = image.copy()
        else:
            raise ValueError(f"Unsupported image array shape: {image.shape}")
    else:
        raise TypeError(f"Expected PIL.Image or numpy.ndarray, got {type(image).__name__}")

    if bgr.size == 0 or bgr.shape[0] < 8 or bgr.shape[1] < 8:
        raise ValueError("Image is empty or too small to process (minimum 8×8 pixels).")

    original_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    angle = 0.0
    if cfg.deskew:
        angle = _estimate_deskew_angle(gray)
        if abs(angle) > 0:
            gray = _rotate_image(gray, angle)

    denoised = apply_denoising(gray, cfg.denoise_method, cfg.denoise_strength)
    enhanced = apply_enhancement(
        denoised,
        apply_clahe=cfg.apply_clahe,
        clahe_clip_limit=cfg.clahe_clip_limit,
        clahe_tile_size=cfg.clahe_tile_size,
        apply_sharpen=cfg.apply_sharpen,
        sharpen_amount=cfg.sharpen_amount,
    )
    thresholded = apply_adaptive_threshold(
        enhanced,
        method=cfg.threshold_method,
        block_size=cfg.threshold_block_size,
        c_value=cfg.threshold_c,
    )

    final_output = thresholded if cfg.apply_threshold else enhanced
    metrics = compute_image_metrics(gray, final_output)
    metrics["deskew_angle"] = round(angle, 2)

    return ProcessingResult(
        original_rgb=original_rgb,
        grayscale=gray,
        denoised=denoised,
        enhanced=enhanced,
        thresholded=thresholded,
        final_output=final_output,
        deskew_angle=round(angle, 2),
        metrics=metrics,
    )


def create_synthetic_demo_image(size: Tuple[int, int] = (920, 520)) -> Image.Image:
    """Create a realistic aged-parchment sample image for testing CV controls.

    Uses ASCII text rendered with OpenCV so it works without extra fonts on any OS.
    """
    width, height = size
    rng = np.random.default_rng(42)

    # Warm parchment base with subtle paper grain and uneven illumination.
    x = np.linspace(0, 1, width)[None, :]
    y = np.linspace(0, 1, height)[:, None]
    vignette = 1.0 - 0.18 * ((x - 0.5) ** 2 + (y - 0.5) ** 2) * 3.0
    base = np.zeros((height, width, 3), dtype=np.float32)
    base[:, :, 0] = 228 * vignette  # R
    base[:, :, 1] = 210 * vignette  # G
    base[:, :, 2] = 176 * vignette  # B
    noise = rng.normal(0, 7.0, size=base.shape)
    canvas = np.clip(base + noise, 0, 255).astype(np.uint8)

    # Ornamental manuscript border
    cv2.rectangle(canvas, (26, 26), (width - 26, height - 26), (112, 74, 42), 3)
    cv2.rectangle(canvas, (38, 38), (width - 38, height - 38), (150, 108, 62), 1)

    lines = [
        ("MANUSCRIPTLENS AI - FOLIO DEMO", 1.0, (54, 34, 20), 2, 95),
        ("-----------------------------------------------", 0.7, (120, 82, 48), 1, 130),
        ("Synthetic parchment test page for OpenCV", 0.78, (58, 40, 26), 2, 185),
        ("preprocessing: grayscale conversion, noise", 0.78, (58, 40, 26), 2, 230),
        ("removal, CLAHE contrast enhancement, and", 0.78, (58, 40, 26), 2, 275),
        ("adaptive thresholding.", 0.78, (58, 40, 26), 2, 320),
        ("For Devanagari OCR testing, upload a clear", 0.72, (74, 50, 32), 2, 385),
        ("JPG/PNG image of printed Hindi text.", 0.72, (74, 50, 32), 2, 425),
    ]
    for text, scale, rgb_color, thickness, y_pos in lines:
        cv2.putText(
            canvas,
            text,
            (70, y_pos),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            rgb_color,
            thickness,
            cv2.LINE_AA,
        )

    return Image.fromarray(canvas, mode="RGB")

