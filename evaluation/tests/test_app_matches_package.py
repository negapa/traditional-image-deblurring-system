"""The desktop application must compute the same thing as the evaluation package.

Skipped unless the environment variable DEBLUR_APP points at the application folder
(Final_Project_Deblur). Kernels must be identical; method outputs may differ only by the
application's 8-bit output (at most 1/255).
"""
import os
import sys

import numpy as np
import pytest

from deblur import methods as M
from deblur import psf as E
from deblur.ops import conv_reflect

APP = os.environ.get("DEBLUR_APP")
pytestmark = pytest.mark.skipif(not APP or not os.path.isdir(APP), reason="set DEBLUR_APP to the application folder")


@pytest.fixture(scope="module")
def app():
    sys.path.insert(0, APP)
    from common.psf import PSFGenerator
    from methods import deblur_methods
    return PSFGenerator, deblur_methods


def _centre(a, k):
    o = (a.shape[0] - k.shape[0]) // 2
    return a[o:o + k.shape[0], o:o + k.shape[1]]


@pytest.mark.parametrize("kind,args", [("motion", (15, 0)), ("motion", (15, 30)), ("motion", (25, 45)),
                                       ("gauss", (2.0,)), ("disk", (4.0,))])
def test_kernels_identical(app, kind, args):
    P, _ = app
    k = E.make_kernel(kind, *args)
    a = {"motion": lambda: P.motion_blur(61, args[1], args[0]), "gauss": lambda: P.gaussian_blur(61, args[0]),
         "disk": lambda: P.defocus_blur(61, args[0])}[kind]()
    assert np.allclose(_centre(a, k), k, atol=1e-12) and np.isclose(a.sum(), 1.0)


@pytest.mark.parametrize("method,param", [("wiener", 0.01), ("tikhonov", 0.01), ("inverse", 0.1), ("lr", 10)])
def test_methods_match(app, method, param):
    _, D = app
    rng = np.random.default_rng(1)
    x = np.clip(rng.random((96, 80)), 0, 1)
    k = E.motion_kernel(9, 30)
    y8 = (np.clip(conv_reflect(x, k) + 0.01 * rng.standard_normal(x.shape), 0, 1) * 255).astype(np.uint8)
    cls = {"wiener": D.WienerFilter, "tikhonov": D.TikhonovFilter, "inverse": D.InverseFilter,
           "lr": D.LucyRichardson}[method]
    a = cls.deblur(y8, k, int(param) if method == "lr" else param) / 255.0
    b = np.clip(M.deconvolve(method, y8 / 255.0, k, param, boundary="reflect"), 0, 1)
    assert np.abs(a - b).max() <= 1.0 / 255 + 1e-9


def test_inverse_threshold_zero_with_exact_zeros_in_transfer_function(app):
    """Default threshold 0 and a kernel whose transfer function has exact zeros (a 15-pixel horizontal line in a
    15 x 15 window) must not produce NaN, i.e. a black image, and must agree with the package."""
    P, D = app
    rng = np.random.default_rng(2)
    y8 = (rng.random((256, 256)) * 255).astype(np.uint8)
    k = P.motion_blur(15, 0, 15)
    a = D.InverseFilter.deblur(y8, k, 0.0) / 255.0
    b = np.clip(M.deconvolve("inverse", y8 / 255.0, k, 0.0, boundary="reflect"), 0, 1)
    assert a.any() and np.abs(a - b).max() <= 1.0 / 255 + 1e-9
