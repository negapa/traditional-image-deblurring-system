"""E5: boundary handling in the deconvolution step. circular = plain FFT on the observed image;
reflect = reflect-pad by the kernel radius, FFT, crop; taper = edgetaper-style blending, then FFT.
Parameters are those tuned in E1 (reflect mode), the same for all three modes.
PSNR is reported (i) on the standard crop (kernel radius), (ii) on the full frame, (iii) on the interior
(3x kernel radius cropped); (ii)-(iii) isolates border ringing."""
import numpy as np
from common import (FIG, RES, crop_of, degrade, kernel_of, parse_args, pmap, split_data, tuned_params, write_csv)
from deblur import METHODS, deconvolve, psnr
from deblur.miniplot import Figure

SIGMA = 0.01
MODES = ("circular", "reflect", "taper")
BLURS5 = ["motion_L15_a0", "gauss_s2", "disk_r4"]


def task(args):
    blur_id, quick, T = args
    k = kernel_of(blur_id)
    c = crop_of(k)
    rows = []
    data = []
    for ii, (nm, x) in enumerate(split_data("test", quick)):
        for seed in (0, 1) if quick else (0, 1, 2):
            data.append((x, degrade(x, k, SIGMA, ii + 100, seed)))
    for m in METHODS:
        prm = T[(blur_id, SIGMA, m)]
        for mode in MODES:
            est = [deconvolve(m, y, k, prm, mode) for _, y in data]
            for nm, cc in (("psnr_crop_r", c), ("psnr_full", 0), ("psnr_interior_3r", 3 * c)):
                v = [psnr(x, e, cc) for (x, _), e in zip(data, est)]
                rows.append(dict(blur_id=blur_id, method=m, mode=mode, metric=nm, mean=np.mean(v), std=np.std(v)))
    return rows


def example():
    from deblur.data import load_split
    name, x = load_split("test")[0]
    T = tuned_params()
    b = "motion_L25_a0"
    k = kernel_of(b)
    y = degrade(x, k, SIGMA, 100, 0)
    f = Figure(1, 4, w=190, h=190, left=10, bottom=24)
    ax = f.ax(0, 0)
    ax.set_title("blurred + noise")
    ax.imshow(y, 0, 1)
    for i, mode in enumerate(MODES):
        ax = f.ax(0, i + 1)
        ax.set_title(f"Wiener, boundary: {mode}")
        ax.imshow(deconvolve("wiener", y, k, T[(b, SIGMA, "wiener")], mode), 0, 1)
    f.save(f"{FIG}/e5_boundary_example.png")


if __name__ == "__main__":
    a = parse_args()
    T = tuned_params()
    out = pmap(task, [(b, a.quick, T) for b in BLURS5], a.workers)
    write_csv(f"{RES}/e5_boundary.csv", [r for o in out for r in o])
    if not a.quick:
        example()
