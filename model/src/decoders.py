"""Standalone raw PNG/JPEG/DICOM decoders & constant-border trimmer for CXR V10."""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image

try:
    import pydicom
except ImportError:
    pydicom = None  # type: ignore[assignment]

try:
    import pylibjpeg  # noqa: F401 - registers JPEG/JPEG-LS DICOM pixel decoders
except ImportError:
    pylibjpeg = None  # type: ignore[assignment]


def dicom_to_native_unit_p199(ds) -> np.ndarray:
    """Decode DICOM at native resolution with Rescale, MONOCHROME1 inversion, P1-P99 clip."""
    arr = ds.pixel_array.astype(np.float64)
    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    v = arr * slope + intercept
    photo = str(getattr(ds, "PhotometricInterpretation", "MONOCHROME2")).upper()
    if photo == "MONOCHROME1":
        v = v.max() - v
    elif photo != "MONOCHROME2":
        raise ValueError(f"Unsupported PhotometricInterpretation: {photo}")
    p01, p99 = np.percentile(v, [1.0, 99.0])
    if (p99 - p01) > 1e-6:
        v = np.clip((v - p01) / (p99 - p01), 0.0, 1.0)
    else:
        rng = float(v.max() - v.min())
        v = np.clip((v - v.min()) / rng, 0.0, 1.0) if rng > 1e-6 else np.zeros_like(v)
    return v.astype(np.float32)


def decode_any_radiograph(image_path: Path | str) -> np.ndarray:
    """Decode PNG, JPEG, or single-frame DICOM image to float32 grayscale [0, 1]."""
    p = Path(image_path)
    if not p.exists():
        raise FileNotFoundError(f"Image not found: {p}")
    suf = p.suffix.lower()
    if suf in (".dcm", ".dicom"):
        if pydicom is None:
            raise RuntimeError(
                "DICOM support requires 'pydicom' (available via Run_CXR_App.bat)."
            )
        ds = pydicom.dcmread(io.BytesIO(p.read_bytes()))
        return dicom_to_native_unit_p199(ds)
    with Image.open(p) as im:
        if im.mode != "L":
            im = im.convert("L")
        return np.asarray(im, dtype=np.float32) / 255.0


def trim_constant_borders(
    arr: np.ndarray,
    std_thresh: float = 0.004,
    black_mean_thresh: float = 0.02,
    white_mean_thresh: float = 0.98,
    max_trim_per_side: float = 0.25,
    min_keep_frac: float = 0.50,
) -> tuple[np.ndarray, int, int, int, int]:
    """Pure mathematical removal of leading/trailing constant black/white bars."""
    h, w = arr.shape
    row_std = arr.std(axis=1)
    row_mean = arr.mean(axis=1)
    const_row = (row_std < std_thresh) & (
        (row_mean < black_mean_thresh) | (row_mean > white_mean_thresh)
    )
    col_std = arr.std(axis=0)
    col_mean = arr.mean(axis=0)
    const_col = (col_std < std_thresh) & (
        (col_mean < black_mean_thresh) | (col_mean > white_mean_thresh)
    )

    max_y = int(round(max_trim_per_side * h))
    max_x = int(round(max_trim_per_side * w))
    y0 = 0
    while y0 < max_y and bool(const_row[y0]):
        y0 += 1
    y1 = h
    while (h - y1) < max_y and y1 > y0 and bool(const_row[y1 - 1]):
        y1 -= 1
    x0 = 0
    while x0 < max_x and bool(const_col[x0]):
        x0 += 1
    x1 = w
    while (w - x1) < max_x and x1 > x0 and bool(const_col[x1 - 1]):
        x1 -= 1

    if (y1 - y0) < int(round(min_keep_frac * h)):
        y0, y1 = 0, h
    if (x1 - x0) < int(round(min_keep_frac * w)):
        x0, x1 = 0, w

    return arr[y0:y1, x0:x1], int(x0), int(y0), int(x1), int(y1)


def resize_unit_antialiased(arr: np.ndarray, size: int = 224) -> np.ndarray:
    h, w = arr.shape
    if h == size and w == size:
        return np.clip(arr, 0.0, 1.0).astype(np.float32)
    resample = Image.Resampling.BOX if (h >= size and w >= size) else Image.Resampling.BILINEAR
    im = Image.fromarray(np.clip(arr, 0.0, 1.0).astype(np.float32), mode="F").resize(
        (size, size), resample
    )
    return np.clip(np.asarray(im, dtype=np.float32), 0.0, 1.0)
