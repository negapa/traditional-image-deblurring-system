"""Test images. No downloads.

Two sources:
  * "skimage": grayscale images bundled with scikit-image (the intended protocol; needs scikit-image).
  * "local":   256x256 grayscale PNGs in data/images/ made by scripts/prepare_data.py (used when
               scikit-image is not installed).
Both are split into a TUNE set (choose parameters) and a TEST set (report).
"""
import os

import cv2
import numpy as np

SIZE = 256
ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "images")

SPLITS = {
    "skimage": {"tune": ["camera", "coins", "page", "rocket"],
                "test": ["astronaut", "moon", "coffee", "chelsea"]},
    "local": {"tune": ["tune_a", "tune_b", "tune_c", "tune_d"],
              "test": ["test_a", "test_b", "test_c", "test_d"]},
}


def square_gray(img, size=SIZE):
    """Centre-crop to a square, convert to gray, area-resize, scale to [0,1]."""
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.shape[2] == 3 else img[..., 0]
    img = img.astype(np.float64)
    if img.max() > 1.5:
        img = img / 255.0
    h, w = img.shape
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    img = img[y0:y0 + s, x0:x0 + s]
    return np.clip(cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA), 0, 1)


def _skimage_image(name):
    from skimage import data
    return square_gray(np.asarray(getattr(data, name)()))


def default_source():
    try:
        import skimage  # noqa: F401
        return "skimage"
    except ImportError:
        return "local"


def load(name, source=None):
    source = source or default_source()
    if source == "skimage":
        return _skimage_image(name)
    img = cv2.imread(os.path.join(ROOT, name + ".png"), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"{name}.png missing; run scripts/prepare_data.py")
    return img.astype(np.float64) / 255.0


def load_split(split, source=None):
    source = source or default_source()
    return [(n, load(n, source)) for n in SPLITS[source][split]]
