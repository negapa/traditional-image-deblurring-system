"""E1: main grid. 4 methods x blur type x strength x noise. Parameters are chosen on the TUNE images
(per blur/noise condition) and reported on the TEST images. 'oracle' = best single parameter chosen on
the TEST mean itself (an upper bound, not a fair result)."""
from common import (BLURS, MEDIUM, NOISES, RES, crop_of, degrade, grids, kernel_of, parse_args, pmap,
                    scores, seeds_for, split_data, write_csv)
from deblur import METHODS, psnr, ssim
import numpy as np


def samples(split, k, sigma, quick):
    out = []
    for ii, (name, x) in enumerate(split_data(split, quick)):
        for seed in seeds_for(sigma, quick):
            out.append((name, seed, x, degrade(x, k, sigma, ii + (100 if split == "test" else 0), seed)))
    return out


def task(args):
    blur_id, sigma, quick = args
    k = kernel_of(blur_id)
    c = crop_of(k)
    G = grids(quick)
    rows, tuned = [], []
    tune, test = samples("tune", k, sigma, quick), samples("test", k, sigma, quick)
    kind = blur_id.split("_")[0]
    base = dict(blur_id=blur_id, kind=kind, noise=sigma)
    for name, seed, x, y in test:
        rows.append(dict(base, method="blurred", mode="none", image=name, seed=seed, param=0.0,
                         psnr=psnr(x, y, c), ssim=ssim(x, y, c)))
    for m in METHODS:
        gr = G[m]
        tp = np.mean([scores(m, x, y, k, gr, c)[0] for _, _, x, y in tune], axis=0)
        i_t = int(np.argmax(tp))
        res = [scores(m, x, y, k, gr, c, with_ssim=True) for _, _, x, y in test]
        mean_test = np.mean([r[0] for r in res], axis=0)
        i_o = int(np.argmax(mean_test))
        tuned.append(dict(blur_id=blur_id, noise=sigma, method=m, param=float(gr[i_t]), tune_psnr=float(tp[i_t])))
        for mode, i in (("tuned", i_t), ("oracle", i_o)):
            for (name, seed, _, _), (p, s) in zip(test, res):
                rows.append(dict(base, method=m, mode=mode, image=name, seed=seed, param=float(gr[i]),
                                 psnr=float(p[i]), ssim=float(s[i])))
    return rows, tuned


if __name__ == "__main__":
    a = parse_args()
    blurs = MEDIUM if a.quick else list(BLURS)
    noises = NOISES
    out = pmap(task, [(b, s, a.quick) for b in blurs for s in noises], a.workers)
    write_csv(f"{RES}/e1_main.csv", [r for rows, _ in out for r in rows])
    write_csv(f"{RES}/tuned_params.csv", [t for _, ts in out for t in ts])
