"""E4: PSF mis-specification. Data blurred with the TRUE kernel (noise 0.01); the algorithms are given a
WRONG kernel. 'fixed' = parameters tuned (E1) for the correct PSF; 'retuned' = best grid value for the wrong
PSF chosen on the TEST data itself (oracle, shows how much re-tuning can compensate).
Motion: length error {0,10,20,30}% x angle error {0,2,5,10} deg. Gaussian sigma / disk radius: +-% error."""
import numpy as np
from common import (FIG, RES, crop_of, degrade, grids, kernel_of, parse_args, pmap, scores, split_data,
                    tuned_params, write_csv)
from deblur import deconvolve, make_kernel, METHODS, psnr, ssim
from deblur.miniplot import COLORS, Figure

SIGMA = 0.01
LERR = (0, 10, 20, 30)
AERR = (0, 2, 5, 10)
PERR = (-30, -10, 0, 10, 30)


def scenarios():
    out = []
    for le in LERR:
        for ae in AERR:
            out.append(("motion_L15_a0", "motion", (15 * (1 + le / 100), 0 + ae), dict(len_err=le, ang_err=ae)))
    for b, kind, p in (("gauss_s2", "gauss", 2.0), ("disk_r4", "disk", 4.0)):
        for e in PERR:
            out.append((b, kind, (p * (1 + e / 100),), dict(len_err=e, ang_err=0)))
    return out


def task(args):
    (blur_id, kind, params, err), quick, T = args
    k_true, k_wrong = kernel_of(blur_id), make_kernel(kind, *params)
    c = crop_of(k_true)
    G = grids(True)
    G["lr"] = np.arange(1, 41 if quick else 101)
    data = []
    for ii, (nm, x) in enumerate(split_data("test", quick)):
        for seed in (0, 1) if quick else (0, 1, 2):
            data.append((x, degrade(x, k_true, SIGMA, ii + 100, seed)))
    rows = []
    for m in METHODS:
        prm = T[(blur_id, SIGMA, m)]
        est = [deconvolve(m, y, k_wrong, prm, "reflect") for _, y in data]
        pf = [psnr(x, e, c) for (x, _), e in zip(data, est)]
        sf = [ssim(x, e, c) for (x, _), e in zip(data, est)]
        res = [scores(m, x, y, k_wrong, G[m], c) for x, y in data]
        pr = np.mean([r[0] for r in res], axis=0)
        j = int(np.argmax(pr))
        rows.append(dict(blur_id=blur_id, **err, method=m, mode="fixed", psnr=np.mean(pf), psnr_std=np.std(pf),
                         ssim=np.mean(sf)))
        rows.append(dict(blur_id=blur_id, **err, method=m, mode="retuned", psnr=float(pr[j]),
                         psnr_std=float(np.std([r[0][j] for r in res])), ssim=float("nan")))
    return rows


def figures(rows):
    def get(b, le, ae, m, mode):
        return next(r["psnr"] for r in rows if r["blur_id"] == b and r["len_err"] == le and r["ang_err"] == ae
                    and r["method"] == m and r["mode"] == mode)
    f = Figure(2, 4, w=150, h=130, left=64)
    for ri, mode in enumerate(("fixed", "retuned")):
        for ci, m in enumerate(METHODS):
            ax = f.ax(ri, ci)
            ax.set_title(f"{m} ({mode} params)")
            ax.set_xlabel("angle error (deg)")
            ax.set_ylabel("length error (%)")
            base = get("motion_L15_a0", 0, 0, m, mode)
            M = np.array([[base - get("motion_L15_a0", le, ae, m, mode) for ae in AERR] for le in LERR])
            ax.heatmap(M, AERR, LERR, fmt="{:.1f}", vmin=0, vmax=max(6, M.max()))
    f.save(f"{FIG}/e4_motion_heatmaps.png")
    f = Figure(1, 2, w=260, h=170)
    for ci, (b, lab) in enumerate((("gauss_s2", "Gaussian sigma=2"), ("disk_r4", "defocus radius=4"))):
        ax = f.ax(0, ci)
        ax.set_title(f"{lab}: PSNR drop (fixed params)")
        ax.set_xlabel("assumed-parameter error (%)")
        ax.set_ylabel("PSNR drop (dB)")
        for m in METHODS:
            ax.plot(PERR, [get(b, 0, 0, m, "fixed") * 0 + (get(b, 0, 0, m, "fixed") - get(b, e, 0, m, "fixed")) for e in PERR],
                    label=m, color=COLORS[m], marker="o")
        if ci == 0:
            ax.legend()
    f.save(f"{FIG}/e4_param_error.png")


if __name__ == "__main__":
    a = parse_args()
    T = tuned_params()
    sc = scenarios()
    if a.quick:
        sc = [s for s in sc if s[0] != "motion_L15_a0" or (s[3]["len_err"] in (0, 20) and s[3]["ang_err"] in (0, 5))]
    out = pmap(task, [(s, a.quick, T) for s in sc], a.workers)
    rows = [r for o in out for r in o]
    write_csv(f"{RES}/e4_mismatch.csv", rows)
    if not a.quick:
        figures(rows)
