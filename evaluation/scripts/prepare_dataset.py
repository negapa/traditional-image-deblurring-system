"""Prepare data/images/ from images YOU supply (and have the right to use).

    python scripts/prepare_dataset.py path/to/folder_with_at_least_8_images

Images are sorted by file name; the first four become TUNE (tune_a..d), the next four TEST (test_a..d). Each is
centre-cropped to a square, converted to gray and resized to 256x256, replacing the eight images in data/images/.
Alternatively `pip install scikit-image`: deblur/data.py then uses its bundled images and this step is not needed.
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from deblur.data import ROOT, SPLITS, square_gray  # noqa: E402

EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    files = sorted(f for f in os.listdir(sys.argv[1]) if f.lower().endswith(EXT))
    names = SPLITS["local"]["tune"] + SPLITS["local"]["test"]
    if len(files) < len(names):
        sys.exit(f"need at least {len(names)} images, found {len(files)}")
    os.makedirs(ROOT, exist_ok=True)
    for name, f in zip(names, files):
        img = cv2.imread(os.path.join(sys.argv[1], f), cv2.IMREAD_COLOR)
        if img is None:
            sys.exit(f"cannot read {f}")
        cv2.imwrite(os.path.join(ROOT, name + ".png"), np.round(square_gray(img) * 255).astype(np.uint8))
        print(f"{name} <- {f}")
