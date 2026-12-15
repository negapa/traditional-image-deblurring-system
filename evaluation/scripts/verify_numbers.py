"""Independent re-computation of the headline numbers from the raw CSV/JSON files, compared with tables/macros.tex.

    python -X utf8 scripts/verify_numbers.py

Uses only the standard library (no numpy), so it does not share code with the pipeline that produced the macros.
Exit code 1 if any number differs by more than half of its last printed digit (0.006 for two decimals, 0.051 for one).
Also writes results/verification.json (every check with both values).
"""
import csv
import json
import os
import re
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
macros = dict(re.findall(r"newcommand\{\\(\w+)\}\{([^}]*)\}", open(os.path.join(ROOT, "tables", "macros.tex"), encoding="utf8").read()))


def rows(name):
    with open(os.path.join(RES, name), newline="") as f:
        return list(csv.DictReader(f))


checks = []


def check(name, mine, macro, tol=0.006):
    ok = abs(mine - float(macros[macro])) <= tol
    checks.append(dict(name=name, recomputed=round(mine, 4), macro=macros[macro], ok=ok))


E1 = rows("e1_main.csv")


def mean_psnr(blur, noise, method, mode):
    v = [float(r["psnr"]) for r in E1 if r["blur_id"] == blur and abs(float(r["noise"]) - noise) < 1e-9 and r["method"] == method and r["mode"] == mode]
    return statistics.fmean(v), len(v)


for blur, tag in (("motion_L15_a0", "Motion"), ("gauss_s2", "Gauss"), ("disk_r4", "Disk")):
    for noise, nt in ((0.0, "Zero"), (0.01, "Low"), (0.03, "High")):
        for method, mt in (("blurred", "Blurred"), ("inverse", "Inverse"), ("wiener", "Wiener"), ("tikhonov", "Tikhonov"), ("lr", "Lr")):
            mode = "none" if method == "blurred" else "tuned"
            m, n = mean_psnr(blur, noise, method, mode)
            check(f"E1 {blur} noise={noise} {method} (n={n})", m, f"EOne{tag}{nt}{mt}")
gains = []
for blur in ("motion_L15_a0", "gauss_s2", "disk_r4"):
    for noise in (0.01, 0.03):
        best = max(mean_psnr(blur, noise, m, "tuned")[0] for m in ("inverse", "wiener", "tikhonov", "lr"))
        gains.append(best - mean_psnr(blur, noise, "blurred", "none")[0])
check("E1 minimum best-gain", min(gains), "EOneGainMin")
check("E1 maximum best-gain", max(gains), "EOneGainMax")

E4 = rows("e4_mismatch.csv")


def e4(blur, le, ae, m, mode):
    return statistics.fmean(float(r["psnr"]) for r in E4 if r["blur_id"] == blur and float(r["len_err"]) == le and float(r["ang_err"]) == ae and r["method"] == m and r["mode"] == mode)


check("E4 Wiener drop, length +30%", e4("motion_L15_a0", 0, 0, "wiener", "fixed") - e4("motion_L15_a0", 30, 0, "wiener", "fixed"), "EFourDropMotionLenThirtyWiener")
check("E4 Wiener drop, angle +10deg", e4("motion_L15_a0", 0, 0, "wiener", "fixed") - e4("motion_L15_a0", 0, 10, "wiener", "fixed"), "EFourDropMotionAngTenWiener")
check("E4 LR drop, length +30%", e4("motion_L15_a0", 0, 0, "lr", "fixed") - e4("motion_L15_a0", 30, 0, "lr", "fixed"), "EFourDropMotionLenThirtyLr")

E7 = rows("e7_psf_baseline.csv")
for blur, tag in (("motion_L15_a45", "Motion"), ("gauss_s2", "Gauss"), ("disk_r4", "Disk")):
    s = [r for r in E7 if r["blur_id"] == blur]
    check(f"E7 {blur} estimated PSNR", statistics.fmean(float(r["psnr_est"]) for r in s), f"ESeven{tag}Est")
    check(f"E7 {blur} blurred PSNR", statistics.fmean(float(r["psnr_blurred"]) for r in s), f"ESeven{tag}Blurred")
    check(f"E7 {blur} size error %", statistics.fmean(float(r["p1_err_pct"]) for r in s), f"ESeven{tag}SizeErr")

bench = [f for f in os.listdir(RES) if f.startswith("bench_") and f.endswith(".json") and "quick" not in f]
if bench:
    d = json.load(open(os.path.join(RES, bench[0])))
    r = next(x for x in d["results"] if (x["method"], x["iterations"], x["frame"], x["dtype"], x["threads"], x["dft_optimal_size"]) == ("wiener", 0, "640x480", "float32", 1, True))
    check("Bench Wiener 640x480 ms", r["median_ms"], "EBenchWienerVGAMs", 0.051)
    check("Bench Wiener 640x480 fps", 1000.0 / r["median_ms"], "EBenchWienerVGAFps", 0.051)

bad = [c for c in checks if not c["ok"]]
json.dump({"n_checks": len(checks), "n_failed": len(bad), "checks": checks}, open(os.path.join(RES, "verification.json"), "w"), indent=1)
print(f"{len(checks)} numbers recomputed from the raw files, {len(bad)} mismatches")
for c in bad:
    print("  MISMATCH", c)
sys.exit(1 if bad else 0)
