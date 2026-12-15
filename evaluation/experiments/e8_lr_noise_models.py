"""E8: Richardson-Lucy iterations vs PSNR under Poisson noise (peak counts 100 / 1000) and additive Gaussian
noise (sigma 0.01 / 0.03), TEST images, 3 seeds. RL is the ML/EM algorithm for the Poisson model."""
import numpy as np
from common import FIG, RES, crop_of, kernel_of, parse_args, pmap, split_data, write_csv
from deblur import conv_reflect, lr_path, psnr
from deblur.miniplot import Figure

NOISE = [("poisson", 100), ("poisson", 1000), ("gauss", 0.01), ("gauss", 0.03)]
BLURS8 = ["motion_L15_a0", "gauss_s2"]


def noisy(clean, kind, level, rng):
    if kind == "poisson":
        return rng.poisson(np.maximum(clean, 0) * level) / level
    return clean + level * rng.standard_normal(clean.shape)


def task(args):
    blur_id, quick = args
    k = kernel_of(blur_id)
    c = crop_of(k)
    n_it = 60 if quick else 150
    rows = []
    for kind, level in NOISE:
        curves = []
        for ii, (nm, x) in enumerate(split_data("test", quick)):
            for seed in (0, 1) if quick else (0, 1, 2):
                rng = np.random.default_rng(5000 + 100 * ii + seed)
                y = noisy(conv_reflect(x, k), kind, level, rng)
                curves.append([psnr(x, e, c) for e in lr_path(y, k, n_it, "reflect")])
        m = np.mean(curves, axis=0)
        for i, v in enumerate(m):
            rows.append(dict(blur_id=blur_id, noise_model=kind, level=level, iteration=i + 1, psnr_mean=float(v)))
    return rows


if __name__ == "__main__":
    a = parse_args()
    out = pmap(task, [(b, a.quick) for b in BLURS8], a.workers)
    rows = [r for o in out for r in o]
    write_csv(f"{RES}/e8_lr_noise_models.csv", rows)
    if not a.quick:
        f = Figure(1, 2, w=260, h=170)
        cols = ["#0072B2", "#56B4E9", "#D55E00", "#E69F00"]
        for ci, b in enumerate(BLURS8):
            ax = f.ax(0, ci)
            ax.set_title(f"RL on {b}")
            ax.set_xlabel("iterations")
            ax.set_ylabel("PSNR (dB)")
            ax.set_xscale("log")
            for (kind, level), col in zip(NOISE, cols):
                s = [r for r in rows if r["blur_id"] == b and r["noise_model"] == kind and r["level"] == level]
                ax.plot([r["iteration"] for r in s], [r["psnr_mean"] for r in s], label=f"{kind} {level}", color=col)
                j = int(np.argmax([r["psnr_mean"] for r in s]))
                ax.point(s[j]["iteration"], s[j]["psnr_mean"], color=col)
            if ci == 0:
                ax.legend()
        f.save(f"{FIG}/e8_lr_noise_models.png")
