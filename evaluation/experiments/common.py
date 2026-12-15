"""Shared protocol: conditions, degradation, scoring, CSV helpers, process pool."""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import csv  # noqa: E402
import sys  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from deblur import (conv_reflect, deconvolve, lr_path, make_kernel, psnr, ssim)  # noqa: E402
from deblur.data import load_split  # noqa: E402

cv2.setNumThreads(1)
RES, FIG, TAB = (os.path.join(ROOT, d) for d in ("results", "figures", "tables"))
for _d in (RES, FIG, TAB):
    os.makedirs(_d, exist_ok=True)

# ---- protocol -------------------------------------------------------------------------------
BLURS = {}
for L in (9, 15, 25):
    for a in (0, 45):
        BLURS[f"motion_L{L}_a{a}"] = ("motion", (L, a))
for s in (1, 2, 3):
    BLURS[f"gauss_s{s}"] = ("gauss", (s,))
for r in (2, 4, 6):
    BLURS[f"disk_r{r}"] = ("disk", (r,))
MEDIUM = ["motion_L15_a0", "gauss_s2", "disk_r4"]
NOISES = (0.0, 0.01, 0.03)
SEEDS = (0, 1, 2, 3, 4)
LABEL = {"inverse": "Inverse", "wiener": "Wiener", "tikhonov": "Tikhonov (Lap.)", "lr": "Richardson-Lucy",
         "blurred": "Blurred input"}


def grids(quick=False):
    g = {"inverse": np.concatenate([[0.0], np.logspace(-4, -0.3, 9 if quick else 13)]),
         "wiener": np.logspace(-5, 0, 11 if quick else 16),
         "tikhonov": np.logspace(-6, 0, 11 if quick else 16),
         "lr": np.arange(1, (40 if quick else 100) + 1)}
    return g


def split_data(split, quick=False):
    imgs = load_split(split)
    return imgs[:2] if quick else imgs


def seeds_for(sigma, quick=False):
    if sigma == 0:
        return (0,)
    return SEEDS[:2] if quick else SEEDS


def kernel_of(blur_id):
    kind, params = BLURS[blur_id]
    return make_kernel(kind, *params)


def degrade(x, k, sigma, img_idx, seed):
    """y = h *_reflect x + n,  n ~ N(0, sigma^2) (not clipped). Deterministic per (image, seed)."""
    y = conv_reflect(x, k)
    if sigma > 0:
        y = y + sigma * np.random.default_rng(1000 * img_idx + seed).standard_normal(y.shape)
    return y


def crop_of(k):
    return k.shape[0] // 2


def scores(method, x, y, k, grid, c, boundary="reflect", reg="laplacian", with_ssim=False, k_true=None):
    """PSNR (and SSIM) of the estimate for each grid value. k = kernel assumed by the algorithm."""
    n = len(grid)
    p = np.zeros(n)
    s = np.zeros(n)
    if method == "lr":
        for i, est in enumerate(lr_path(y, k, int(grid[-1]), boundary if boundary != "taper" else "circular")):
            p[i] = psnr(x, est, c)
            if with_ssim:
                s[i] = ssim(x, est, c)
        return p, s
    for i, prm in enumerate(grid):
        est = deconvolve(method, y, k, prm, boundary, reg)
        p[i] = psnr(x, est, c)
        if with_ssim:
            s[i] = ssim(x, est, c)
    return p, s


# ---- io ---------------------------------------------------------------------------------------
def write_csv(path, rows, fields=None):
    fields = fields or list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print("wrote", os.path.relpath(path, ROOT), len(rows), "rows")


def read_csv(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except (ValueError, TypeError):
                pass
    return rows


def pmap(fn, tasks, workers=None):
    workers = workers or max(1, (os.cpu_count() or 2) - 0)
    if workers == 1 or len(tasks) == 1:
        return [fn(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(fn, tasks, chunksize=1))


def tuned_params():
    """{(blur_id, noise, method): param} chosen on the TUNE set by e1_main_grid.py."""
    rows = read_csv(os.path.join(RES, "tuned_params.csv"))
    return {(r["blur_id"], round(r["noise"], 4), r["method"]): r["param"] for r in rows}


def parse_args(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="fewer images/seeds/grid points (smoke test)")
    ap.add_argument("--workers", type=int, default=None)
    return ap.parse_args(argv)
