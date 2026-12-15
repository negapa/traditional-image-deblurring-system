"""E3: measured mechanism figures. (a) |H| near-zeros and noise amplification, (b) ringing at a step
edge, (c) radially averaged error spectrum. Parameters = those tuned on the TUNE set in E1."""
import numpy as np
from common import (FIG, RES, crop_of, degrade, kernel_of, parse_args, split_data, tuned_params, write_csv)
from deblur import conv_reflect, deconvolve, otf
from deblur.miniplot import COLORS, Figure

BLURS3 = ["motion_L15_a0", "gauss_s2", "disk_r4"]
METH = ("inverse", "wiener", "tikhonov", "lr")
NAMES = {"inverse": "Inverse", "wiener": "Wiener", "tikhonov": "Tikhonov", "lr": "RL"}


def full_otf_mag(k, n=256):
    H = np.fft.fft2(np.roll(np.pad(k, ((0, n - k.shape[0]), (0, n - k.shape[1]))),
                            (-(k.shape[0] // 2), -(k.shape[1] // 2)), axis=(0, 1)))
    return np.abs(np.fft.fftshift(H))


def part_a(T, quick):
    f = Figure(1, 4, w=190, h=150)
    rows = []
    for i, b in enumerate(BLURS3):
        k = kernel_of(b)
        M = full_otf_mag(k)
        ax = f.ax(0, i)
        ax.set_title(f"log10|H|  {b}")
        ax.imshow(np.log10(np.maximum(M, 1e-4)), vmin=-4, vmax=0)
        rows.append(dict(blur_id=b, frac_abs_H_below_1e2=float((M < 1e-2).mean()),
                         frac_abs_H_below_1e1=float((M < 1e-1).mean()), min_abs_H=float(M.min())))
    # noise gain
    gains = []
    for b in BLURS3:
        k = kernel_of(b)
        c = crop_of(k)
        for m in ("inverse0",) + METH:
            g = []
            for ii, (nm, x) in enumerate(split_data("test", quick)):
                yc = conv_reflect(x, k)
                yn = degrade(x, k, 0.01, ii + 100, 0)
                method, prm = (("inverse", 0.0) if m == "inverse0" else (m, T[(b, 0.01, m)]))
                d = deconvolve(method, yn, k, prm, "reflect") - deconvolve(method, yc, k, prm, "reflect")
                g.append(np.sqrt(np.mean(d[c:-c, c:-c] ** 2)) / 0.01)
            gains.append(dict(blur_id=b, method=m, param=prm, noise_gain=float(np.mean(g))))
    ax = f.ax(0, 3)
    ax.set_title("noise gain (output RMS / input RMS)")
    ax.set_yscale("log")
    ax.set_ylabel("gain")
    ax.set_xlabel("blur (1=motion 2=gauss 3=disk)")
    for m, col in zip(("inverse0",) + METH, ("#000000", COLORS["inverse"], COLORS["wiener"], COLORS["tikhonov"], COLORS["lr"])):
        ax.plot([1, 2, 3], [next(g["noise_gain"] for g in gains if g["blur_id"] == b and g["method"] == m) for b in BLURS3],
                label={"inverse0": "Inverse (no thresh.)"}.get(m, NAMES.get(m)), color=col, marker="o")
    ax.legend()
    f.save(f"{FIG}/e3_transfer_noise.png")
    write_csv(f"{RES}/e3_transfer.csv", rows)
    write_csv(f"{RES}/e3_noise_gain.csv", gains)


def part_b(T):
    n = 256
    x = np.full((n, n), 0.2)
    x[:, 128:] = 0.8
    b = "motion_L15_a0"
    k = kernel_of(b)
    f = Figure(1, 2, w=300, h=170)
    rows = []
    for ci, sigma in enumerate((0.0, 0.01)):
        y = conv_reflect(x, k)
        if sigma:
            y = y + sigma * np.random.default_rng(7).standard_normal(y.shape)
        ax = f.ax(0, ci)
        ax.set_title(f"step edge, {b}, noise {sigma}" + (" (single row)" if sigma else " (row mean)"))
        ax.set_xlabel("x - 128 (px)")
        ax.set_ylabel("intensity")
        xs = np.arange(-40, 41)
        pick = (lambda a: a[100, 88:169]) if sigma else (lambda a: a[64:192, 88:169].mean(axis=0))
        ax.plot(xs, pick(x), label="true", color="#000000", ls="--")
        ax.plot(xs, pick(y), label="blurred", color=COLORS["blurred"])
        for m in METH:
            prm = T[(b, sigma, m)]
            est = deconvolve(m, y, k, prm, "reflect")
            ax.plot(xs, pick(est), label=NAMES[m], color=COLORS[m])
            prof = est[64:192, 88:169].mean(axis=0)
            hi, lo = prof[43:], prof[:37]          # beyond 3 px of the edge on each side
            rows.append(dict(blur_id=b, noise=sigma, method=m, param=prm,
                             overshoot_pct=float(100 * max(hi.max() - 0.8, 0) / 0.6),
                             undershoot_pct=float(100 * max(0.2 - lo.min(), 0) / 0.6),
                             ringing_rms_pct=float(100 * np.sqrt(np.mean(np.r_[hi - 0.8, lo - 0.2] ** 2)) / 0.6)))
        if ci == 0:
            ax.legend()
    f.save(f"{FIG}/e3_edge_profile.png")
    write_csv(f"{RES}/e3_ringing.csv", rows)


def radial(P, nb=24):
    h, w = P.shape
    fy, fx = np.meshgrid(np.fft.fftfreq(h), np.fft.fftfreq(w), indexing="ij")
    r = np.hypot(fy, fx) / 0.5
    bins = np.minimum((r * nb).astype(int), nb - 1)
    return np.array([P[bins == i].mean() if (bins == i).any() else np.nan for i in range(nb)])


def part_c(T, quick):
    f = Figure(1, 3, w=230, h=165)
    rows = []
    for ci, b in enumerate(BLURS3):
        k = kernel_of(b)
        c = crop_of(k)
        ax = f.ax(0, ci)
        ax.set_title(f"error spectrum, {b}, noise 0.01")
        ax.set_xlabel("normalised radial frequency")
        ax.set_ylabel("mean |FFT(error)|^2")
        ax.set_yscale("log")
        acc = {m: [] for m in ("blurred",) + METH}
        for ii, (nm, x) in enumerate(split_data("test", quick)):
            for seed in (0, 1, 2):
                y = degrade(x, k, 0.01, ii + 100, seed)
                for m in acc:
                    est = y if m == "blurred" else deconvolve(m, y, k, T[(b, 0.01, m)], "reflect")
                    e = (est - x)[c:-c, c:-c]
                    win = np.outer(np.hanning(e.shape[0]), np.hanning(e.shape[1]))
                    acc[m].append(radial(np.abs(np.fft.fft2(e * win)) ** 2 / (win ** 2).sum()))
        fr = (np.arange(24) + 0.5) / 24
        for m, col in zip(acc, (COLORS["blurred"], COLORS["inverse"], COLORS["wiener"], COLORS["tikhonov"], COLORS["lr"])):
            v = np.nanmean(acc[m], axis=0)
            ax.plot(fr, v, label={"blurred": "blurred input"}.get(m, NAMES.get(m)), color=col)
            for i in range(24):
                rows.append(dict(blur_id=b, method=m, freq=float(fr[i]), err_power=float(v[i])))
        if ci == 0:
            ax.legend()
    f.save(f"{FIG}/e3_error_spectrum.png")
    write_csv(f"{RES}/e3_error_spectrum.csv", rows)


if __name__ == "__main__":
    a = parse_args()
    T = tuned_params()
    part_a(T, a.quick)
    part_b(T)
    part_c(T, a.quick)
