"""Generate every .tex table, the numeric macros used in the report text, and the E1/E6 figures, from
results/*.csv. Nothing numeric is typed by hand."""
import collections
import json
import shutil
import os

import numpy as np
from common import BLURS, FIG, LABEL, MEDIUM, NOISES, RES, TAB, kernel_of, read_csv, tuned_params, degrade
from deblur import deconvolve, METHODS
from deblur.data import load_split
from deblur.miniplot import COLORS, Figure

M5 = ("blurred", "inverse", "wiener", "tikhonov", "lr")
MACROS = {}
SZ = {128: "Sa", 256: "Sb", 512: "Sc", 1024: "Sd"}


def have(name):
    return os.path.exists(os.path.join(RES, name))


def macro(name, value):
    MACROS[name] = value


def tex_escape(s):
    return str(s).replace("_", r"\_")


def blur_label(b):
    if b.startswith("motion"):
        _, L, a = b.split("_")
        return f"motion $L={L[1:]},\\theta={a[1:]}^\\circ$"
    if b.startswith("gauss"):
        return f"Gaussian $\\sigma={b.split('_s')[1]}$"
    return f"defocus $r={b.split('_r')[1]}$"


def write_tex(name, body):
    if "adjustbox" not in body and "\\begin{tabular}" in body:
        body = (body.replace("\\begin{tabular}", "\\begin{adjustbox}{max width=\\linewidth}\\begin{tabular}")
                .replace("\\end{tabular}", "\\end{tabular}\\end{adjustbox}"))
    body = body.replace("\\centering\\small", "\\centering\\footnotesize")
    with open(os.path.join(TAB, name), "w", encoding="utf8") as f:
        f.write(body)
    print("wrote tables/" + name)


def agg(rows, key, val):
    d = collections.defaultdict(list)
    for r in rows:
        d[key(r)].append(r[val])
    return {k: (float(np.mean(v)), float(np.std(v)), len(v)) for k, v in d.items()}


def cell(m, s, best, dec=2, std=True):
    t = f"{m:.{dec}f}" + (f"$\\pm${s:.{dec}f}" if std else "")
    return f"\\textbf{{{t}}}" if best else t


# ------------------------------------------------------------------------------------- E1
def e1_tables():
    rows = read_csv(f"{RES}/e1_main.csv")
    tuned = [r for r in rows if r["mode"] in ("tuned", "none")]
    P = agg(tuned, lambda r: (r["blur_id"], round(r["noise"], 4), r["method"]), "psnr")
    S = agg(tuned, lambda r: (r["blur_id"], round(r["noise"], 4), r["method"]), "ssim")
    O = agg([r for r in rows if r["mode"] == "oracle"], lambda r: (r["blur_id"], round(r["noise"], 4), r["method"]), "psnr")

    def table(D, dec, blurs, caption, label, std=True, small=False):
        head = " & ".join(["Blur", "$\\sigma_n$"] + [LABEL[m] for m in M5])
        out = [f"\\begin{{table}}[t]\\centering{'\\scriptsize' if small else '\\small'}",
               f"\\caption{{{caption}}}\\label{{{label}}}",
               "\\begin{tabular}{ll" + "r" * len(M5) + "}\\toprule", head + " \\\\\\midrule"]
        for b in blurs:
            for nz in NOISES:
                vals = {m: D[(b, nz, m)] for m in M5}
                best = max((m for m in M5 if m != "blurred"), key=lambda m: vals[m][0])
                out.append(" & ".join([blur_label(b), f"{nz:g}"] +
                                      [cell(vals[m][0], vals[m][1], m == best, dec, std) for m in M5]) + " \\\\")
            out.append("\\midrule" if b != blurs[-1] else "")
        out.append("\\bottomrule\\end{tabular}\\end{table}")
        return "\n".join(out)

    write_tex("e1_main.tex", table(P, 2, MEDIUM,
              "E1: PSNR (dB, mean$\\pm$std over test images $\\times$ seeds) at medium blur strength. "
              "Parameters tuned on the TUNE images. Best method per row in bold.", "tab:e1"))
    write_tex("e1_ssim.tex", table(S, 3, MEDIUM, "E1: SSIM (mean$\\pm$std), same protocol as Table~\\ref{tab:e1}.", "tab:e1ssim"))
    write_tex("e1_full.tex", table(P, 2, [b for b in BLURS if (b, 0.0, "wiener") in P],
              "E1 (all conditions): PSNR (dB, mean$\\pm$std).", "tab:e1full", std=True, small=True).replace("\\begin{table}[t]", "\\begin{table}[p]"))
    # oracle gap
    out = ["\\begin{table}[t]\\centering\\small",
           "\\caption{Tuned (on TUNE images) vs.\\ oracle (best single parameter chosen on the TEST mean) PSNR, medium blur, noise 0.01. "
           "The oracle is an upper bound, not a result.}\\label{tab:oracle}",
           "\\begin{tabular}{l" + "rr" * 4 + "}\\toprule",
           "Blur & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{LABEL[m]}}}" for m in METHODS) + " \\\\",
           " & " + " & ".join("tuned & oracle" for _ in METHODS) + " \\\\\\midrule"]
    for b in MEDIUM:
        out.append(blur_label(b) + " & " + " & ".join(f"{P[(b, 0.01, m)][0]:.2f} & {O[(b, 0.01, m)][0]:.2f}" for m in METHODS) + " \\\\")
    out.append("\\bottomrule\\end{tabular}\\end{table}")
    write_tex("e1_oracle.tex", "\n".join(out))
    # macros
    for b, tag in zip(MEDIUM, ("Motion", "Gauss", "Disk")):
        for nz, nt in ((0.0, "Zero"), (0.01, "Low"), (0.03, "High")):
            for m in M5:
                macro(f"EOne{tag}{nt}{m.capitalize()}", f"{P[(b, nz, m)][0]:.2f}")
            best = max(METHODS, key=lambda m: P[(b, nz, m)][0])
            macro(f"EOne{tag}{nt}Best", LABEL[best])
            macro(f"EOne{tag}{nt}BestGain", f"{P[(b, nz, best)][0] - P[(b, nz, 'blurred')][0]:.2f}")
    gains = []
    for b in MEDIUM:
        for nz in (0.01, 0.03):
            gains.append(max(P[(b, nz, m)][0] for m in METHODS) - P[(b, nz, "blurred")][0])
    macro("EOneGainMin", f"{min(gains):.2f}")
    macro("EOneGainMax", f"{max(gains):.2f}")
    # figure PSNR vs noise
    f = Figure(1, 3, w=230, h=170)
    for ci, b in enumerate(MEDIUM):
        ax = f.ax(0, ci)
        ax.set_title(blur_label(b).replace("$", "").replace("\\", "").replace("circ", "deg").replace("theta", "th").replace("sigma", "s"))
        ax.set_xlabel("noise sigma")
        ax.set_ylabel("PSNR (dB)")
        for m in M5:
            ax.plot(list(NOISES), [P[(b, nz, m)][0] for nz in NOISES], label=LABEL[m], color=COLORS[m], marker="o")
        if ci == 0:
            ax.legend()
    f.save(f"{FIG}/e1_psnr_vs_noise.png")
    # visual example
    T = tuned_params()
    name, x = load_split("test")[0]
    b = "motion_L15_a0"
    k = kernel_of(b)
    y = degrade(x, k, 0.01, 100, 0)
    f = Figure(1, 6, w=150, h=150, left=8, bottom=22, gap=(6, 6))
    items = [("original", x), ("blurred+noise", y)] + [(LABEL[m], deconvolve(m, y, k, T[(b, 0.01, m)], "reflect")) for m in METHODS]
    for i, (t, im) in enumerate(items):
        ax = f.ax(0, i)
        ax.set_title(t)
        ax.imshow(im, 0, 1)
    f.save(f"{FIG}/e1_visual.png")
    return P


# ------------------------------------------------------------------------------------- E2
def e2_macros():
    if not have("e2_sweeps.csv"):
        return
    rows = read_csv(f"{RES}/e2_sweeps.csv")
    for b, tag in zip(MEDIUM, ("Motion", "Gauss", "Disk")):
        for nz, nt in ((0.01, "Low"), (0.03, "High")):
            lr = sorted([r for r in rows if r["blur_id"] == b and abs(r["noise"] - nz) < 1e-9 and r["method"] == "lr"],
                        key=lambda r: r["param"])
            j = int(np.argmax([r["psnr_mean"] for r in lr]))
            macro(f"ETwoLRBestIter{tag}{nt}", f"{int(lr[j]['param'])}")
            macro(f"ETwoLRBestPSNR{tag}{nt}", f"{lr[j]['psnr_mean']:.2f}")
            macro(f"ETwoLRLastPSNR{tag}{nt}", f"{lr[-1]['psnr_mean']:.2f}")
            macro(f"ETwoLRMaxIter{tag}{nt}", f"{int(lr[-1]['param'])}")
            for m, reg, nm in (("wiener", "", "Wiener"), ("tikhonov", "identity", "TikI"), ("tikhonov", "laplacian", "TikL")):
                s = sorted([r for r in rows if r["blur_id"] == b and abs(r["noise"] - nz) < 1e-9 and r["method"] == m and r["reg"] == reg],
                           key=lambda r: r["param"])
                j = int(np.argmax([r["psnr_mean"] for r in s]))
                macro(f"ETwo{nm}BestParam{tag}{nt}", f"{s[j]['param']:.1e}")
                macro(f"ETwo{nm}BestPSNR{tag}{nt}", f"{s[j]['psnr_mean']:.2f}")
                macro(f"ETwo{nm}SmallestPSNR{tag}{nt}", f"{s[0]['psnr_mean']:.2f}")
                macro(f"ETwo{nm}LargestPSNR{tag}{nt}", f"{s[-1]['psnr_mean']:.2f}")


# ------------------------------------------------------------------------------------- E3
def e3_tables():
    if have("e3_ringing.csv"):
        rows = read_csv(f"{RES}/e3_ringing.csv")
        out = ["\\begin{table}[t]\\centering\\small",
               "\\caption{Ringing at a step edge (motion $L=15$, row-averaged over 128 rows, parameters tuned in E1). "
               "Over/undershoot: largest deviation beyond 3\\,px of the edge, in \\% of the edge contrast; ringing RMS likewise.}\\label{tab:ringing}",
               "\\begin{tabular}{llrrr}\\toprule Noise & Method & Overshoot \\% & Undershoot \\% & Ringing RMS \\% \\\\\\midrule"]
        for r in rows:
            out.append(f"{r['noise']:g} & {LABEL[r['method']]} & {r['overshoot_pct']:.1f} & {r['undershoot_pct']:.1f} & {r['ringing_rms_pct']:.1f} \\\\")
            macro(f"EThreeRing{'Zero' if r['noise'] == 0 else 'Low'}{r['method'].capitalize()}", f"{r['ringing_rms_pct']:.1f}")
        out.append("\\bottomrule\\end{tabular}\\end{table}")
        write_tex("e3_ringing.tex", "\n".join(out))
    if have("e3_noise_gain.csv"):
        rows = read_csv(f"{RES}/e3_noise_gain.csv")
        ms = ["inverse0", "inverse", "wiener", "tikhonov", "lr"]
        nm = {"inverse0": "Inverse (no thresh.)", **LABEL}
        out = ["\\begin{table}[t]\\centering\\small",
               "\\caption{Measured noise gain: RMS of $\\hat x(y_{\\rm noisy})-\\hat x(y_{\\rm clean})$ divided by the input noise RMS (0.01), "
               "test images, parameters from E1.}\\label{tab:gain}",
               "\\begin{tabular}{l" + "r" * len(ms) + "}\\toprule Blur & " + " & ".join(nm[m] for m in ms) + " \\\\\\midrule"]
        for b in MEDIUM:
            out.append(blur_label(b) + " & " + " & ".join(f"{next(r['noise_gain'] for r in rows if r['blur_id'] == b and r['method'] == m):.2f}" for m in ms) + " \\\\")
        out.append("\\bottomrule\\end{tabular}\\end{table}")
        write_tex("e3_gain.tex", "\n".join(out))
        for b, tag in zip(MEDIUM, ("Motion", "Gauss", "Disk")):
            for m in ms:
                macro(f"EThreeGain{tag}{m.capitalize().replace(chr(48), 'Raw')}", f"{next(r['noise_gain'] for r in rows if r['blur_id'] == b and r['method'] == m):.2f}")
    if have("e3_transfer.csv"):
        for r in read_csv(f"{RES}/e3_transfer.csv"):
            tag = {"motion": "Motion", "gauss": "Gauss", "disk": "Disk"}[r["blur_id"].split("_")[0]]
            macro(f"EThreeFracSmallH{tag}", f"{100 * r['frac_abs_H_below_1e2']:.1f}")


# ------------------------------------------------------------------------------------- E4
def e4_tables():
    if not have("e4_mismatch.csv"):
        return
    rows = read_csv(f"{RES}/e4_mismatch.csv")

    def get(b, le, ae, m, mode):
        return next(r["psnr"] for r in rows if r["blur_id"] == b and r["len_err"] == le and r["ang_err"] == ae and r["method"] == m and r["mode"] == mode)
    cells = [("motion_L15_a0", 10, 0, "length +10\\%"), ("motion_L15_a0", 30, 0, "length +30\\%"),
             ("motion_L15_a0", 0, 5, "angle +5$^\\circ$"), ("motion_L15_a0", 0, 10, "angle +10$^\\circ$"),
             ("motion_L15_a0", 30, 10, "length +30\\%, angle +10$^\\circ$"),
             ("gauss_s2", 30, 0, "Gaussian $\\sigma$ +30\\%"), ("gauss_s2", -30, 0, "Gaussian $\\sigma$ $-$30\\%"),
             ("disk_r4", 30, 0, "defocus $r$ +30\\%"), ("disk_r4", -30, 0, "defocus $r$ $-$30\\%")]
    out = ["\\begin{table}[t]\\centering\\small",
           "\\caption{PSNR drop (dB) relative to the correctly specified PSF, noise 0.01. Fixed = parameters tuned for the correct PSF (E1); "
           "retuned = oracle best parameter for the wrong PSF. Larger = worse.}\\label{tab:mismatch}",
           "\\begin{tabular}{l" + "rr" * 4 + "}\\toprule",
           "Mis-specification & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{LABEL[m]}}}" for m in METHODS) + " \\\\",
           " & " + " & ".join("fixed & retuned" for _ in METHODS) + " \\\\\\midrule"]
    for b, le, ae, lab in cells:
        vals = []
        for m in METHODS:
            vals += [get(b, 0, 0, m, "fixed") - get(b, le, ae, m, "fixed"), get(b, 0, 0, m, "retuned") - get(b, le, ae, m, "retuned")]
        out.append(lab + " & " + " & ".join(f"{v:.2f}" for v in vals) + " \\\\")
    out.append("\\bottomrule\\end{tabular}\\end{table}")
    write_tex("e4_mismatch.tex", "\n".join(out))
    for m in METHODS:
        macro(f"EFourDropMotionLenThirty{m.capitalize()}", f"{get('motion_L15_a0', 0, 0, m, 'fixed') - get('motion_L15_a0', 30, 0, m, 'fixed'):.2f}")
        macro(f"EFourDropMotionAngTen{m.capitalize()}", f"{get('motion_L15_a0', 0, 0, m, 'fixed') - get('motion_L15_a0', 0, 10, m, 'fixed'):.2f}")
        macro(f"EFourDropMotionAngFive{m.capitalize()}", f"{get('motion_L15_a0', 0, 0, m, 'fixed') - get('motion_L15_a0', 0, 5, m, 'fixed'):.2f}")
        macro(f"EFourDropGaussPlus{m.capitalize()}", f"{get('gauss_s2', 0, 0, m, 'fixed') - get('gauss_s2', 30, 0, m, 'fixed'):.2f}")
        macro(f"EFourDropGaussMinus{m.capitalize()}", f"{get('gauss_s2', 0, 0, m, 'fixed') - get('gauss_s2', -30, 0, m, 'fixed'):.2f}")
        macro(f"EFourRetunedDropGaussPlus{m.capitalize()}", f"{get('gauss_s2', 0, 0, m, 'retuned') - get('gauss_s2', 30, 0, m, 'retuned'):.2f}")


# ------------------------------------------------------------------------------------- E5
def e5_tables():
    if not have("e5_boundary.csv"):
        return
    rows = read_csv(f"{RES}/e5_boundary.csv")

    def get(b, m, mode, metric):
        return next(r["mean"] for r in rows if r["blur_id"] == b and r["method"] == m and r["mode"] == mode and r["metric"] == metric)
    out = ["\\begin{table}[t]\\centering\\small",
           "\\caption{Boundary handling: PSNR (dB) on the full frame / on the standard crop (kernel radius removed), noise 0.01, E1-tuned parameters.}\\label{tab:boundary}",
           "\\begin{tabular}{ll" + "r" * 4 + "}\\toprule Blur & Boundary & " + " & ".join(LABEL[m] for m in METHODS) + " \\\\\\midrule"]
    for b in MEDIUM:
        for mode in ("circular", "reflect", "taper"):
            out.append(blur_label(b) + " & " + mode + " & " + " & ".join(
                f"{get(b, m, mode, 'psnr_full'):.2f} / {get(b, m, mode, 'psnr_crop_r'):.2f}" for m in METHODS) + " \\\\")
        out.append("\\midrule" if b != MEDIUM[-1] else "")
    out.append("\\bottomrule\\end{tabular}\\end{table}")
    write_tex("e5_boundary.tex", "\n".join(out))
    for b, tag in zip(MEDIUM, ("Motion", "Gauss", "Disk")):
        for m in METHODS:
            for mode in ("circular", "reflect", "taper"):
                macro(f"EFive{tag}{m.capitalize()}{mode.capitalize()}Full", f"{get(b, m, mode, 'psnr_full'):.2f}")
                macro(f"EFive{tag}{m.capitalize()}{mode.capitalize()}Crop", f"{get(b, m, mode, 'psnr_crop_r'):.2f}")
                macro(f"EFive{tag}{m.capitalize()}{mode.capitalize()}Inner", f"{get(b, m, mode, 'psnr_interior_3r'):.2f}")


# ------------------------------------------------------------------------------------- E6 (bench_frame json)
BENCH_METHODS = [("inverse", 0, "Inverse", "Inverse"), ("wiener", 0, "Wiener", "Wiener"), ("tikhonov", 0, "Tikhonov", "Tikhonov (Lap.)"),
                 ("lr", 10, "LrTen", "RL 10 it."), ("lr", 30, "LrThirty", "RL 30 it."), ("lr", 100, "LrHundred", "RL 100 it.")]
BENCH_FRAMES = [("320x240", "QVGA"), ("640x480", "VGA"), ("1280x720", "HD"), ("640x480 color", "VGAColor")]


def load_bench():
    import glob
    desktop, pi = None, None
    for f in sorted(glob.glob(f"{RES}/bench_*.json")):
        d = json.load(open(f))
        if d["settings"].get("quick"):
            continue
        if desktop is None:
            desktop = d
    return desktop, pi


def bsel(d, method, iters, frame, dtype="float32", thr=1, opt=True):
    for r in d["results"]:
        if (r["method"], r["iterations"], r["frame"], r["dtype"], r["threads"], r["dft_optimal_size"]) == (method, iters, frame, dtype, thr, opt):
            return r
    return None


def bench_table(d, title, label):
    cpu = tex_escape(d["system"]["cpu"])
    out = ["\\begin{table}[t]\\centering\\footnotesize",
           "\\caption{" + title + " Median ms per frame (frames per second), float32, 1 OpenCV thread, optimal DFT size; "
           + cpu + "; OpenCV " + d["system"]["opencv"] + ", NumPy " + d["system"]["numpy"]
           + ". $\\ge$10\\,FPS is marked $^{\\dagger}$, $\\ge$30\\,FPS $^{\\ddagger}$.}\\label{" + label + "}",
           "\\begin{adjustbox}{max width=\\linewidth}\\begin{tabular}{l" + "r" * len(BENCH_FRAMES) + "}\\toprule",
           "Method & " + " & ".join(f.replace("color", "colour") for f, _ in BENCH_FRAMES) + " \\\\\\midrule"]
    for m, it, _, lab in BENCH_METHODS:
        cells = []
        for f, _ in BENCH_FRAMES:
            r = bsel(d, m, it, f)
            mark = "" if r is None else ("$^{\\ddagger}$" if r["meets_30fps"] else ("$^{\\dagger}$" if r["meets_10fps"] else ""))
            cells.append("--" if r is None else f"{r['median_ms']:.1f} ({r['fps']:.1f}){mark}")
        out.append(lab + " & " + " & ".join(cells) + " \\\\")
    out.append("\\bottomrule\\end{tabular}\\end{adjustbox}\\end{table}")
    return "\n".join(out)


def bench_variants(d):
    cols = [("float32, 1 thr.", dict()), ("float64", dict(dtype="float64")), ("4 threads", dict(thr=4)),
            ("exact size", dict(opt=False))]
    out = ["\\begin{table}[t]\\centering\\footnotesize",
           "\\caption{Desktop, $640\\times480$ gray: effect of data type, OpenCV threads and DFT padding (median ms per frame), and "
           "peak memory increase in MB (" + tex_escape(d["results"][0]["memory_method"]) + ").}\\label{tab:benchvar}",
           "\\begin{adjustbox}{max width=\\linewidth}\\begin{tabular}{l" + "r" * len(cols) + "rr}\\toprule",
           "Method & " + " & ".join(c for c, _ in cols) + " & MB f32 & MB f64 \\\\\\midrule"]
    for m, it, _, lab in BENCH_METHODS:
        cells = []
        for _, kw in cols:
            r = bsel(d, m, it, "640x480", **kw)
            cells.append("--" if r is None else f"{r['median_ms']:.1f}")
        m32, m64 = bsel(d, m, it, "640x480"), bsel(d, m, it, "640x480", dtype="float64")
        out.append(lab + " & " + " & ".join(cells) + f" & {m32['peak_memory_mb']:.1f} & {m64['peak_memory_mb']:.1f} \\\\")
    out.append("\\bottomrule\\end{tabular}\\end{adjustbox}\\end{table}")
    return "\n".join(out)


def e6_assets(P):
    desktop, pi = load_bench()
    if desktop is None:
        write_tex("bench_desktop.tex", "\\textbf{Desktop benchmark missing.}\n")
        return
    write_tex("bench_desktop.tex", bench_table(desktop, "Desktop (measured on the i7-1165G7).", "tab:benchdesk"))
    write_tex("bench_variants.tex", bench_variants(desktop))
    macro("EBenchCPU", tex_escape(desktop["system"]["cpu"]))
    for m, it, tag, lab in BENCH_METHODS:
        for f, ft in BENCH_FRAMES:
            r = bsel(desktop, m, it, f)
            macro(f"EBench{tag}{ft}Ms", f"{r['median_ms']:.1f}")
            macro(f"EBench{tag}{ft}Fps", f"{r['fps']:.1f}")
        macro(f"EBench{tag}VGAMem", f"{bsel(desktop, m, it, '640x480')['peak_memory_mb']:.1f}")
        macro(f"EBench{tag}VGAMemSixtyFour", f"{bsel(desktop, m, it, '640x480', dtype='float64')['peak_memory_mb']:.1f}")
        macro(f"EBench{tag}VGAMsSixtyFour", f"{bsel(desktop, m, it, '640x480', dtype='float64')['median_ms']:.1f}")
        macro(f"EBench{tag}VGAMsFourThr", f"{bsel(desktop, m, it, '640x480', thr=4)['median_ms']:.1f}")
        macro(f"EBench{tag}VGAMsExact", f"{bsel(desktop, m, it, '640x480', opt=False)['median_ms']:.1f}")
    for f, ft in BENCH_FRAMES:
        for lim, nm in ((10, "Ten"), (30, "Thirty")):
            ok = [lab for m, it, tag, lab in BENCH_METHODS if bsel(desktop, m, it, f)["fps"] >= lim]
            macro(f"EBenchMeet{nm}{ft}", ", ".join(ok) if ok else "none")
    # figure: PSNR vs time and vs memory (320x240 frame; PSNR measured on 256x256 images in E1/E2)
    b = "motion_L15_a0"
    e2 = {r["param"]: r["psnr_mean"] for r in read_csv(f"{RES}/e2_sweeps.csv")
          if r["blur_id"] == b and abs(r["noise"] - 0.01) < 1e-9 and r["method"] == "lr"}
    psnr_of = {m: P[(b, 0.01, m)][0] for m in ("inverse", "wiener", "tikhonov")}
    cols = ["#D55E00", "#0072B2", "#009E73", "#CC79A7", "#E69F00", "#000000"]
    f = Figure(1, 2, w=270, h=190)
    for ai, (key, xl) in enumerate((("median_ms", "ms per frame (320x240)"), ("peak_memory_mb", "peak memory increase (MB, 320x240)"))):
        ax = f.ax(0, ai)
        ax.set_title("quality vs " + ("time" if ai == 0 else "memory"))
        ax.set_xlabel(xl)
        ax.set_ylabel("PSNR (dB)")
        ax.set_xscale("log")
        for (m, it, tag, lab), col in zip(BENCH_METHODS, cols):
            ps = psnr_of[m] if m != "lr" else e2[float(it)]
            ax.point(bsel(desktop, m, it, "320x240")[key], ps, label=lab, color=col)
        ax.hline(P[(b, 0.01, "blurred")][0], "#bbbbbb")
        if ai == 0:
            ax.legend()
    f.save(f"{FIG}/e6_quality_cost.png")
    macro("EBenchBlurredPsnr", f"{P[(b, 0.01, 'blurred')][0]:.2f}")


# ------------------------------------------------------------------------------------- E7/E8
def e7_table():
    if not have("e7_psf_baseline.csv"):
        return
    rows = read_csv(f"{RES}/e7_psf_baseline.csv")
    out = ["\\begin{table}[t]\\centering\\small",
           "\\caption{E7 automatic PSF baseline (grid search + normalised sparsity, Wiener with fixed $K$=0.01, noise 0.01). "
           "Parameter errors are relative (size) or in degrees (angle); PSNR in dB (mean over test images $\\times$ seeds).}\\label{tab:e7}",
           "\\begin{tabular}{lrrrrrr}\\toprule Blur & size err \\% & angle err $^\\circ$ & blurred & true PSF & estimated & wrong PSF \\\\\\midrule"]
    for b in sorted({r["blur_id"] for r in rows}):
        s = [r for r in rows if r["blur_id"] == b]
        mean = lambda k: float(np.nanmean([r[k] for r in s])) if not all(np.isnan(r[k]) for r in s) else float('nan')
        ang = mean('ang_err_deg')
        ang_s = "--" if np.isnan(ang) else f"{ang:.1f}"
        out.append(f"{blur_label(b)} & {mean('p1_err_pct'):.1f} & {ang_s} & {mean('psnr_blurred'):.2f} & {mean('psnr_true'):.2f} & {mean('psnr_est'):.2f} & {mean('psnr_wrong'):.2f} \\\\")
        tag = {"motion": "Motion", "gauss": "Gauss", "disk": "Disk"}[b.split("_")[0]]
        for k, nm in (("p1_err_pct", "SizeErr"), ("ang_err_deg", "AngErr"), ("psnr_blurred", "Blurred"), ("psnr_true", "True"), ("psnr_est", "Est"), ("psnr_wrong", "Wrong")):
            macro(f"ESeven{tag}{nm}", f"{mean(k):.2f}")
    out.append("\\bottomrule\\end{tabular}\\end{table}")
    write_tex("e7_psf_baseline.tex", "\n".join(out))


def misc_macros():
    n = sum(1 for r in read_csv(f"{RES}/tuned_params.csv") if r["method"] == "tikhonov" and r["param"] >= 0.999)
    macro("ETikAtBound", str(n))
    macro("ETikTotal", str(sum(1 for r in read_csv(f"{RES}/tuned_params.csv") if r["method"] == "tikhonov")))
    n = sum(1 for r in read_csv(f"{RES}/tuned_params.csv") if r["method"] == "lr" and r["param"] >= 99.5)
    macro("ELRAtBound", str(n))


def e8_macros():
    if not have("e8_lr_noise_models.csv"):
        return
    rows = read_csv(f"{RES}/e8_lr_noise_models.csv")
    tags = {("poisson", 100): "PoisA", ("poisson", 1000): "PoisB", ("gauss", 0.01): "GaussA", ("gauss", 0.03): "GaussB"}
    for b, bt in (("motion_L15_a0", "Motion"), ("gauss_s2", "Gauss")):
        for (m, lv), t in tags.items():
            s_ = [r for r in rows if r["blur_id"] == b and r["noise_model"] == m and abs(r["level"] - lv) < 1e-9]
            j = int(np.argmax([r["psnr_mean"] for r in s_]))
            macro(f"EEight{bt}{t}Iter", str(int(s_[j]["iteration"])))
            macro(f"EEight{bt}{t}Psnr", f"{s_[j]['psnr_mean']:.2f}")
            macro(f"EEight{bt}{t}Last", f"{s_[-1]['psnr_mean']:.2f}")


def consistency_table():
    if not have("consistency.csv"):
        return
    rows = read_csv(f"{RES}/consistency.csv")
    ims = [k[5:] for k in rows[0] if k.startswith("diff_")]
    out = ["\\begin{table}[t]\\centering\\footnotesize",
           "\\caption{Per-image check of the Wiener versus Tikhonov (Laplacian) comparison: PSNR difference Tikhonov minus Wiener (dB, mean over seeds) for each test image, tuned parameters. "
           "Positive = Tikhonov better. With four images this is a sign check, not a significance test.}\\label{tab:consist}",
           "\\begin{adjustbox}{max width=\\linewidth}\\begin{tabular}{llrrrrrr}\\toprule",
           "Blur & $\\sigma_n$ & " + " & ".join(i.replace("_", "\\_") for i in ims) + " & mean & images better \\\\\\midrule"]
    for r in rows:
        out.append(blur_label(r["blur_id"]) + f" & {r['noise']:g} & " + " & ".join(f"{r['diff_' + i]:+.2f}" for i in ims)
                   + f" & {r['mean_diff']:+.2f} & {int(r['images_tikhonov_better'])}/{int(r['n_images'])} \\\\")
    out.append("\\bottomrule\\end{tabular}\\end{adjustbox}\\end{table}")
    write_tex("consistency.tex", "\n".join(out))


def write_macros():
    lines = ["% AUTO-GENERATED by experiments/make_assets.py from results/*.csv. Do not edit."]
    for k, v in sorted(MACROS.items()):
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    cm = os.path.join(TAB, "macros_consistency.tex")
    if os.path.exists(cm):
        lines += [l for l in open(cm, encoding="utf8").read().splitlines() if l.startswith("\\newcommand")]
    write_tex("macros.tex", "\n".join(lines) + "\n")


if __name__ == "__main__":
    import sys
    quick = "--quick" in sys.argv

    def safe(fn, *a):
        """In --quick mode some conditions/experiments are absent: warn instead of failing."""
        if not quick:
            return fn(*a)
        try:
            return fn(*a)
        except Exception as e:  # noqa: BLE001
            print(f"[quick] skipped {fn.__name__}: {type(e).__name__}: {e}")

    P = e1_tables()
    for fn in (e2_macros, e3_tables, e4_tables, e5_tables, e7_table, misc_macros, e8_macros, consistency_table):
        safe(fn)
    safe(e6_assets, P)
    write_macros()
