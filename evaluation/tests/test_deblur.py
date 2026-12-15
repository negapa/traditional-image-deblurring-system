import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from deblur import (conv_circular, conv_reflect, disk_kernel, gaussian_kernel, lr_path, motion_kernel,
                    otf, psnr, ssim, tikhonov, wiener)
from deblur.methods import richardson_lucy


def _img(seed=0, n=64):
    rng = np.random.default_rng(seed)
    x = rng.random((n, n))
    return 0.5 * x + 0.5 * np.add.outer(np.linspace(0, 1, n), np.linspace(0, 1, n)) / 2


KERNELS = [motion_kernel(9, 0), motion_kernel(15, 45), motion_kernel(25, 0), gaussian_kernel(1),
           gaussian_kernel(3), disk_kernel(2), disk_kernel(6), motion_kernel(16.5, 5)]


@pytest.mark.parametrize("k", KERNELS)
def test_kernels_sum_to_one_nonneg_odd(k):
    assert abs(k.sum() - 1) < 1e-12
    assert (k >= 0).all()
    assert k.shape[0] % 2 == 1 and k.shape[1] % 2 == 1


def test_motion_length_is_box():
    k = motion_kernel(9, 0)
    row = k[k.shape[0] // 2]
    assert np.allclose(row[row > 0], 1 / 9) and (row > 0).sum() == 9


def test_wiener_equals_tikhonov_identity():
    y = _img()
    for k in (motion_kernel(9, 0), gaussian_kernel(2)):
        for K in (1e-4, 1e-2, 0.3):
            assert np.allclose(wiener(y, k, K), tikhonov(y, k, K, "identity"), atol=1e-12)


def test_convolution_theorem():
    x = _img(1)
    k = motion_kernel(9, 45)
    # direct circular convolution from the definition
    kh, kw = k.shape
    direct = np.zeros_like(x)
    for i in range(kh):
        for j in range(kw):
            direct += k[i, j] * np.roll(x, (i - kh // 2, j - kw // 2), axis=(0, 1))
    assert np.allclose(conv_circular(x, k), direct, atol=1e-12)
    # and the OTF of a normalised kernel is 1 at DC
    assert abs(otf(k, x.shape)[0, 0] - 1) < 1e-12


def test_conv_reflect_matches_circular_in_interior_and_preserves_constant():
    x = _img(2)
    k = gaussian_kernel(1.5)
    r = k.shape[0] // 2
    a, b = conv_reflect(x, k), conv_circular(x, k)
    assert np.allclose(a[r:-r, r:-r], b[r:-r, r:-r], atol=1e-10)
    assert np.allclose(conv_reflect(np.full((32, 32), 0.7), k), 0.7)


def test_lr_nonnegative_and_flux():
    x = _img(3)
    k = gaussian_kernel(2)
    y = conv_circular(x, k) + 0.01 * np.random.default_rng(0).standard_normal(x.shape)
    yc = np.maximum(y, 1e-6)
    for est in lr_path(y, k, 30, "circular"):
        assert est.min() >= 0
        assert abs(est.sum() - yc.sum()) / yc.sum() < 1e-9   # flux = flux of the (clipped) data


def test_lr_recovers_noiseless_blur():
    x = np.kron(np.random.default_rng(4).random((8, 8)), np.ones((8, 8)))   # piecewise constant
    k = gaussian_kernel(1.5)
    y = conv_circular(x, k)
    assert psnr(x, richardson_lucy(y, k, 200), 0) > psnr(x, y, 0) + 2


def test_metrics_basic():
    x = _img(5)
    assert ssim(x, x) == pytest.approx(1.0)
    assert psnr(x, x) > 150
    assert psnr(x, x + 0.1) == pytest.approx(20.0, abs=1e-6)
    assert ssim(x, np.clip(x + 0.2, 0, 1)) < 1


def test_ssim_matches_skimage_if_available():
    sm = pytest.importorskip("skimage.metrics")
    x, y = _img(6), _img(7)
    assert ssim(x, y) == pytest.approx(sm.structural_similarity(x, y, data_range=1.0), abs=1e-6)
    assert psnr(x, y) == pytest.approx(sm.peak_signal_noise_ratio(x, y, data_range=1.0), abs=1e-6)


def _ssim_naive(x, y, win=7, L=1.0):
    """Textbook SSIM written as explicit loops (independent of the vectorised implementation)."""
    c1, c2 = (0.01 * L) ** 2, (0.03 * L) ** 2
    n = win * win
    h, w = x.shape
    p = (win - 1) // 2
    vals = []
    for i in range(p, h - p):
        for j in range(p, w - p):
            a = x[i - p:i + p + 1, j - p:j + p + 1].ravel()
            b = y[i - p:i + p + 1, j - p:j + p + 1].ravel()
            ma, mb = a.sum() / n, b.sum() / n
            va = ((a - ma) ** 2).sum() / (n - 1)
            vb = ((b - mb) ** 2).sum() / (n - 1)
            cab = ((a - ma) * (b - mb)).sum() / (n - 1)
            vals.append((2 * ma * mb + c1) * (2 * cab + c2) / ((ma ** 2 + mb ** 2 + c1) * (va + vb + c2)))
    return sum(vals) / len(vals)


def test_ssim_matches_independent_naive_implementation():
    rng = np.random.default_rng(11)
    x = np.clip(_img(8, 40) + 0.05 * rng.standard_normal((40, 40)), 0, 1)
    y = np.clip(conv_circular(x, gaussian_kernel(1.2)) + 0.02 * rng.standard_normal((40, 40)), 0, 1)
    assert ssim(x, y) == pytest.approx(_ssim_naive(x, y), abs=1e-9)
    assert ssim(x, y, 5) == pytest.approx(_ssim_naive(x[5:-5, 5:-5], y[5:-5, 5:-5]), abs=1e-9)
