"""PSNR / SSIM. SSIM follows scikit-image's defaults (7x7 uniform window, K1=0.01, K2=0.03,
sample covariance); implemented here because scikit-image is not installed on the dev machine.
tests/test_metrics.py cross-checks against skimage.metrics when it is available."""
import cv2
import numpy as np


def crop(a, c):
    return a if c <= 0 else a[c:-c, c:-c]


def psnr(ref, est, c=0, data_range=1.0):
    mse = np.mean((crop(ref, c) - crop(est, c)) ** 2)
    return float(10 * np.log10(data_range ** 2 / max(mse, 1e-20)))


def ssim(ref, est, c=0, data_range=1.0, win=7):
    x, y = crop(ref, c).astype(np.float64), crop(est, c).astype(np.float64)
    f = lambda a: cv2.blur(a, (win, win), borderType=cv2.BORDER_REFLECT)
    n = win * win
    cov = n / (n - 1)
    ux, uy = f(x), f(y)
    vx, vy = cov * (f(x * x) - ux * ux), cov * (f(y * y) - uy * uy)
    vxy = cov * (f(x * y) - ux * uy)
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    s = ((2 * ux * uy + c1) * (2 * vxy + c2)) / ((ux ** 2 + uy ** 2 + c1) * (vx + vy + c2))
    p = (win - 1) // 2
    return float(s[p:-p, p:-p].mean())
