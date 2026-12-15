"""E7: simple automatic PSF baseline (NOT blind deconvolution).
For each blur family we grid-search the parameters of the parametric kernel; each candidate is used in a
Wiener deconvolution with a fixed generic K, and we keep the candidate whose result has the lowest
normalised sparsity of the gradients  psi = ||grad x||_1 / ||grad x||_2  (cf. Krishnan, Tay & Fergus 2011).
Compared with: true PSF, a deliberately wrong PSF (+30 % size, +10 deg), and no deconvolution.
CUT from the plan: the log-spectrum / Radon angle estimator."""
import numpy as np
from common import (RES, crop_of, degrade, kernel_of, parse_args, pmap, split_data, write_csv)
from deblur import deconvolve, make_kernel, psnr

SIGMA = 0.01
K_GENERIC = 0.01
CASES = ["motion_L15_a45", "gauss_s2", "disk_r4"]


def psi(x, c):
    x = x[c:-c, c:-c]
    g = np.r_[np.diff(x, axis=1).ravel(), np.diff(x, axis=0).ravel()]
    return np.abs(g).sum() / (np.sqrt((g ** 2).sum()) + 1e-12)


def candidates(blur_id, quick):
    if blur_id.startswith("motion"):
        Ls = range(5, 32, 4 if quick else 2)
        As = range(0, 180, 15 if quick else 5)
        return [("motion", (float(L), float(a))) for L in Ls for a in As]
    if blur_id.startswith("gauss"):
        return [("gauss", (float(s),)) for s in np.linspace(0.5, 4.0, 8 if quick else 15)]
    return [("disk", (float(r),)) for r in np.linspace(1.0, 8.0, 8 if quick else 15)]


def task(args):
    blur_id, quick = args
    k_true = kernel_of(blur_id)
    c = crop_of(k_true)
    cands = candidates(blur_id, quick)
    kernels = [make_kernel(kd, *p) for kd, p in cands]
    rows = []
    for ii, (nm, x) in enumerate(split_data("test", quick)):
        for seed in ((0,) if quick else (0, 1)):
            y = degrade(x, k_true, SIGMA, ii + 100, seed)
            best = min(range(len(cands)), key=lambda j: psi(deconvolve("wiener", y, kernels[j], K_GENERIC, "reflect"), c))
            kind, p = cands[best]
            kind_t, p_t = {"motion": ("motion", (15.0, 45.0)), "gauss": ("gauss", (2.0,)), "disk": ("disk", (4.0,))}[kind]
            wrong = (kind, (p_t[0] * 1.3, p_t[1] + 10) if kind == "motion" else (p_t[0] * 1.3,))
            row = dict(blur_id=blur_id, image=nm, seed=seed, est_p1=p[0], est_p2=p[1] if len(p) > 1 else float("nan"),
                       true_p1=p_t[0], true_p2=p_t[1] if len(p_t) > 1 else float("nan"),
                       p1_err_pct=100 * abs(p[0] - p_t[0]) / p_t[0],
                       ang_err_deg=(abs((p[1] - p_t[1] + 90) % 180 - 90) if len(p) > 1 else float("nan")),
                       psnr_blurred=psnr(x, y, c))
            for tag, kk in (("true", k_true), ("est", kernels[best]), ("wrong", make_kernel(wrong[0], *wrong[1]))):
                row[f"psnr_{tag}"] = psnr(x, deconvolve("wiener", y, kk, K_GENERIC, "reflect"), c)
            rows.append(row)
    return rows


if __name__ == "__main__":
    a = parse_args()
    out = pmap(task, [(b, a.quick) for b in CASES], a.workers)
    write_csv(f"{RES}/e7_psf_baseline.csv", [r for o in out for r in o])
