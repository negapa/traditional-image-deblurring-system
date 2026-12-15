"""Cross-check deblur.metrics against scikit-image. Run on a machine where scikit-image is installed:

    pip install scikit-image
    python scripts/crosscheck_ssim.py

The repository's SSIM (deblur/metrics.py) is my own implementation (7x7 uniform window, K1=0.01, K2=0.03, data range 1,
sample covariance, mean over the valid region) because scikit-image could not be installed on the development machine.
It has NOT been compared with scikit-image yet. This script writes results/ssim_crosscheck.json and exits non-zero on mismatch.
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from deblur import conv_reflect, gaussian_kernel, psnr, ssim  # noqa: E402
from deblur.data import load_split  # noqa: E402

try:
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity
except ImportError:
    sys.exit("scikit-image is not installed: pip install scikit-image")

TOL = 1e-6
rng = np.random.default_rng(0)
pairs = []
for name, x in load_split("test") + load_split("tune"):
    k = gaussian_kernel(2)
    y = conv_reflect(x, k) + 0.02 * rng.standard_normal(x.shape)
    pairs.append((name + "_blur_noise", x, y))
    pairs.append((name + "_identical", x, x.copy()))
pairs.append(("random_pair", rng.random((64, 64)), rng.random((64, 64))))
rows, worst = [], 0.0
for name, a, b in pairs:
    for crop in (0, 7):
        aa, bb = (a, b) if crop == 0 else (a[crop:-crop, crop:-crop], b[crop:-crop, crop:-crop])
        mine = ssim(a, b, crop)
        ref = float(structural_similarity(aa, bb, data_range=1.0))
        pm, pr = psnr(a, b, crop), float(peak_signal_noise_ratio(aa, bb, data_range=1.0))
        d = abs(mine - ref)
        worst = max(worst, d)
        rows.append(dict(pair=name, crop=crop, ssim_mine=mine, ssim_skimage=ref, abs_diff=d, psnr_mine=pm, psnr_skimage=pr))
        print(f"{name:28s} crop={crop}  mine={mine:.8f}  skimage={ref:.8f}  |diff|={d:.2e}")
os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
json.dump({"max_abs_diff": worst, "tolerance": TOL, "pass": worst <= TOL, "rows": rows},
          open(os.path.join(ROOT, "results", "ssim_crosscheck.json"), "w"), indent=1)
print("max |diff| =", worst, "PASS" if worst <= TOL else "FAIL")
sys.exit(0 if worst <= TOL else 1)
