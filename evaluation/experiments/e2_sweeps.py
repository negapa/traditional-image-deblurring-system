"""E2: parameter sweeps on the TEST images (mean +/- std over images x seeds).
Wiener K, Tikhonov lambda (L=I and L=Laplacian), Richardson-Lucy iterations 1..200 (every iteration),
inverse-filter threshold. The optimum marked in the figure is an ORACLE (chosen on the plotted data)."""
import numpy as np
from common import (MEDIUM, RES, FIG, crop_of, degrade, kernel_of, parse_args, pmap, scores, seeds_for,
                    split_data, write_csv)
from deblur import ssim, lr_path
from deblur.miniplot import COLORS, Figure

NOISE = (0.01, 0.03)


def task(args):
    blur_id, sigma, quick = args
    k = kernel_of(blur_id)
    c = crop_of(k)
    G = {"inverse": np.concatenate([[0.0], np.logspace(-4, -0.3, 14)]),
         "wiener": np.logspace(-5, 0, 21 if quick else 26),
         "tikhonov": np.logspace(-6, 0, 21 if quick else 26),
         "lr": np.arange(1, (60 if quick else 200) + 1)}
    data = []
    for ii, (name, x) in enumerate(split_data("test", quick)):
        for seed in seeds_for(sigma, quick):
            data.append((x, degrade(x, k, sigma, ii + 100, seed)))
    rows = []
    for method, reg in (("inverse", ""), ("wiener", ""), ("tikhonov", "identity"), ("tikhonov", "laplacian"),
                        ("lr", "")):
        res = [scores(method, x, y, k, G[method], c, "reflect", reg or "laplacian", with_ssim=True) for x, y in data]
        P, S = np.array([r[0] for r in res]), np.array([r[1] for r in res])
        for i, prm in enumerate(G[method]):
            rows.append(dict(blur_id=blur_id, noise=sigma, method=method, reg=reg, param=float(prm),
                             psnr_mean=P[:, i].mean(), psnr_std=P[:, i].std(), ssim_mean=S[:, i].mean(),
                             ssim_std=S[:, i].std()))
    return rows


def figure(rows):
    f = Figure(2, 3, w=230, h=165)
    for r_i, sigma in enumerate(NOISE):
        for c_i, b in enumerate(MEDIUM):
            ax = f.ax(r_i, c_i)
            ax.set_title(f"{b}, noise {sigma}")
            ax.set_ylabel("PSNR (dB)")
            ax.set_xlabel("K / lambda  (RL: iterations)")
            ax.set_xscale("log")
            sub = [r for r in rows if r["blur_id"] == b and abs(r["noise"] - sigma) < 1e-9]
            ymax = max(r["psnr_mean"] for r in sub if r["method"] != "inverse")
            for method, reg, col, lab in (("wiener", "", COLORS["wiener"], "Wiener K"),
                                          ("tikhonov", "identity", COLORS["tikhonov_I"], "Tikhonov L=I"),
                                          ("tikhonov", "laplacian", COLORS["tikhonov"], "Tikhonov L=Lap"),
                                          ("lr", "", COLORS["lr"], "RL iterations")):
                s = sorted([r for r in sub if r["method"] == method and r["reg"] == reg], key=lambda r: r["param"])
                x = np.array([r["param"] for r in s])
                y = np.array([r["psnr_mean"] for r in s])
                sd = np.array([r["psnr_std"] for r in s])
                ax.plot(x, y, label=lab, color=col)
                j = int(np.argmax(y))
                ax.point(x[j], y[j], color=col)
            s = [r for r in sub if r["method"] == "lr" and r["param"] == 1.0]
            ax.set_ylim(ymax - 9, ymax + 0.8)
            if r_i == 0 and c_i == 0:
                ax.legend()
    f.save(f"{FIG}/e2_sweeps.png")


if __name__ == "__main__":
    a = parse_args()
    blurs = MEDIUM[:2] if a.quick else MEDIUM
    out = pmap(task, [(b, s, a.quick) for b in blurs for s in NOISE], a.workers)
    rows = [r for o in out for r in o]
    write_csv(f"{RES}/e2_sweeps.csv", rows)
    if not a.quick:
        figure(rows)
