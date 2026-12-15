import importlib.util
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from deblur import inverse_filter, richardson_lucy, tikhonov, wiener  # noqa: E402

spec = importlib.util.spec_from_file_location("bench_frame", os.path.join(ROOT, "scripts", "bench_frame.py"))
bp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bp)


def _setup():
    rng = np.random.default_rng(0)
    x = np.kron(rng.random((12, 16)), np.ones((10, 10)))          # 120 x 160, smooth blocks
    k = bp.box_kernel()
    return x, k


def _inner(a, b, m):
    return np.max(np.abs(a[m:-m, m:-m] - b[m:-m, m:-m]))


def test_bench_methods_match_package_in_the_interior():
    x, k = _setup()
    d = bp.Deconvolver(120, 160, np.float64, False, k)
    # same circular-convolution model, interior compared (reflect variants differ only near the border)
    ref_pad = np.pad(x, 7, mode="symmetric")
    for method, ref in (("wiener", wiener(ref_pad, k, 0.03)), ("tikhonov", tikhonov(ref_pad, k, 0.5, "laplacian")),
                        ("inverse", inverse_filter(ref_pad, k, 0.05))):
        out = d.run(method, 0, x)
        assert _inner(out, ref[7:-7, 7:-7], 25) < 1e-6, method
    out = d.run("lr", 5, x)
    ref = richardson_lucy(ref_pad, k, 5, "circular")[7:-7, 7:-7]
    assert _inner(out, ref, 25) < 1e-6


def test_float32_close_to_float64_and_optimal_size():
    x, k = _setup()
    a = bp.Deconvolver(120, 160, np.float64, True, k).run("wiener", 0, x)
    b = bp.Deconvolver(120, 160, np.float32, True, k).run("wiener", 0, x.astype(np.float32))
    assert np.max(np.abs(a - b)) < 1e-3
    assert bp.Deconvolver(120, 160, np.float32, True, k).ph >= 134
