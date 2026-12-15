"""Build data/images/*.png (256x256 gray) from local source files when scikit-image is unavailable.

Usage: python scripts/prepare_data.py NAME=PATH [NAME=PATH ...]
NAME must be tune_a..tune_d / test_a..test_d. A '.npz' source is read as a 2-D elevation array 'elevation'.
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from deblur.data import ROOT, square_gray  # noqa: E402


def read(path):
    if path.endswith(".npz"):
        z = np.load(path)
        a = np.asarray(z["elevation"] if "elevation" in z else z[z.files[0]], np.float64)
        a = np.nan_to_num(a)
        a = (a - a.min()) / (a.max() - a.min())
        return a
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return img


def main(args):
    os.makedirs(ROOT, exist_ok=True)
    for a in args:
        name, path = a.split("=", 1)
        img = square_gray(read(path))
        cv2.imwrite(os.path.join(ROOT, name + ".png"), np.round(img * 255).astype(np.uint8))
        print("wrote", name, "<-", path)


if __name__ == "__main__":
    main(sys.argv[1:])
