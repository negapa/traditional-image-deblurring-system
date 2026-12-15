"""Per-frame deconvolution benchmark for modest hardware.

Depends ONLY on numpy and opencv-python-headless (plus the standard library). Self-contained: copy this one file.

    python bench_frame.py                 # full sweep  -> results/bench_<hostname>.json
    python bench_frame.py --quick         # small smoke test

Timed per frame: reflect padding, forward DFT, spectral filter / iteration, inverse DFT, crop. The kernel's
transfer function is precomputed once (a fixed PSF in a deployment) and is NOT part of the per-frame time.
OpenCV threads (cv2.setNumThreads) are varied; NumPy's own elementwise ops are single-threaded.
Peak memory: on Linux the increase of the process peak RSS (VmHWM, reset through /proc/self/clear_refs) during one
call; otherwise the peak of NumPy allocations seen by tracemalloc (excludes OpenCV-internal buffers).
Methods use a fixed PSF (horizontal box, length 15) and fixed parameters, because run time does not depend on them.
"""
import argparse
import json
import os
import platform
import socket
import statistics
import sys
import time
import tracemalloc

import cv2
import numpy as np

SIZES = [("320x240", 320, 240, 1), ("640x480", 640, 480, 1), ("1280x720", 1280, 720, 1), ("640x480 color", 640, 480, 3)]
METHODS = [("inverse", 0), ("wiener", 0), ("tikhonov", 0), ("lr", 10), ("lr", 30), ("lr", 100)]
PSF_LEN = 15


# ----------------------------------------------------------------------------- spectral helpers (cv2.dft)
def dft(a):
    return cv2.dft(a, flags=cv2.DFT_COMPLEX_OUTPUT)


def idft(f):
    return cv2.idft(f, flags=cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT)


def cmul(a, b, conj_b=False):
    ar, ai, br, bi = a[..., 0], a[..., 1], b[..., 0], b[..., 1]
    if conj_b:
        bi = -bi
    return np.stack((ar * br - ai * bi, ar * bi + ai * br), axis=-1)


def box_kernel(n=PSF_LEN):
    k = np.zeros((1, n), np.float64)
    k[:] = 1.0 / n
    return k


def make_otf(k, shape, dtype):
    h, w = shape
    pad = np.zeros(shape, dtype)
    kh, kw = k.shape
    pad[:kh, :kw] = k
    pad = np.roll(pad, (-(kh // 2), -(kw // 2)), axis=(0, 1))
    H = dft(np.ascontiguousarray(pad))
    lap = np.zeros(shape, dtype)
    lap[:3, :3] = [[0, -1, 0], [-1, 4, -1], [0, -1, 0]]
    lap = np.roll(lap, (-1, -1), axis=(0, 1))
    L = dft(np.ascontiguousarray(lap))
    return H, (H[..., 0] ** 2 + H[..., 1] ** 2), (L[..., 0] ** 2 + L[..., 1] ** 2)


class Deconvolver:
    """One channel, fixed frame size, fixed kernel, fixed dtype."""

    def __init__(self, h, w, dtype, dft_opt, k):
        self.h, self.w, self.dtype = h, w, dtype
        self.r = max(k.shape) // 2
        ph, pw = h + 2 * self.r, w + 2 * self.r
        if dft_opt:
            ph, pw = cv2.getOptimalDFTSize(ph), cv2.getOptimalDFTSize(pw)
        self.ph, self.pw = ph, pw
        self.top, self.left = (ph - h) // 2, (pw - w) // 2
        self.bottom, self.right = ph - h - self.top, pw - w - self.left
        self.H, self.H2, self.L2 = make_otf(k, (ph, pw), dtype)

    def pad(self, y):
        return cv2.copyMakeBorder(y, self.top, self.bottom, self.left, self.right, cv2.BORDER_REFLECT_101)

    def crop(self, x):
        return x[self.top:self.top + self.h, self.left:self.left + self.w]

    def run(self, method, iters, y):
        yp = self.pad(y)
        if method == "lr":
            yp = np.maximum(yp, 1e-6)
            x = yp.copy()
            for _ in range(iters):
                est = idft(cmul(dft(x), self.H))
                ratio = yp / np.maximum(est, 1e-12)
                corr = idft(cmul(dft(ratio.astype(self.dtype, copy=False)), self.H, conj_b=True))
                x = x * corr
            return self.crop(x)
        Y = dft(yp)
        if method == "inverse":
            keep = (self.H2 >= 0.05 ** 2)
            den = np.where(keep, self.H2, 1.0).astype(self.dtype)
            num = cmul(Y, self.H, conj_b=True) * (keep / den)[..., None].astype(self.dtype)
        elif method == "wiener":
            num = cmul(Y, self.H, conj_b=True) / (self.H2 + self.dtype(0.03))[..., None]
        elif method == "tikhonov":
            num = cmul(Y, self.H, conj_b=True) / (self.H2 + self.dtype(0.5) * self.L2 + self.dtype(1e-10))[..., None]
        else:
            raise ValueError(method)
        return self.crop(idft(num.astype(self.dtype, copy=False)))


# ----------------------------------------------------------------------------- measurement
def read_rss_hwm_kb():
    try:
        for line in open("/proc/self/status"):
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
    except OSError:
        pass
    return None


def read_rss_kb():
    try:
        for line in open("/proc/self/status"):
            if line.startswith("VmRSS:"):
                return int(line.split()[1])
    except OSError:
        pass
    return None


def peak_memory_mb(fn):
    """(megabytes, method string) for one call of fn."""
    if read_rss_hwm_kb() is not None:
        try:
            before = read_rss_kb()
            with open("/proc/self/clear_refs", "w") as f:
                f.write("5")
            fn()
            return (read_rss_hwm_kb() - before) / 1024.0, "increase of process peak RSS (VmHWM after clear_refs) during one call"
        except OSError:
            pass
    tracemalloc.start()
    fn()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak / 1e6, "tracemalloc peak of NumPy allocations (excludes OpenCV-internal buffers)"


def timed(frame_fn, repeats, warmups, budget_s):
    t0 = time.perf_counter()
    frame_fn()
    first = time.perf_counter() - t0
    for _ in range(max(0, warmups - 1)):
        frame_fn()
    n = repeats
    if first * (repeats + warmups) > budget_s:
        n = max(3, int(budget_s / max(first, 1e-9)) - warmups)
        n = min(n, repeats)
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        frame_fn()
        ts.append(time.perf_counter() - t0)
    q = statistics.quantiles(ts, n=4) if len(ts) >= 4 else [min(ts), statistics.median(ts), max(ts)]
    return statistics.median(ts), q[0], q[2], n


def cpu_model():
    try:
        for line in open("/proc/cpuinfo"):
            if line.lower().startswith(("model name", "hardware")):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    try:
        import winreg
        k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
    except Exception:
        return platform.processor() or "unknown"


def system_info():
    return {"hostname": socket.gethostname(), "cpu": cpu_model(), "logical_cpus": os.cpu_count(),
            "os": platform.platform(), "machine": platform.machine(), "python": sys.version.split()[0],
            "numpy": np.__version__, "opencv": cv2.__version__, "opencv_default_threads": cv2.getNumThreads(),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}


def run(args):
    sizes = SIZES[:2] if args.quick else SIZES
    methods = [("wiener", 0), ("lr", 10)] if args.quick else METHODS
    dtypes = [np.float32] if args.quick else [np.float32, np.float64]
    threads = [1] if args.quick else [1, 4]
    opts = [True] if args.quick else [True, False]
    k = box_kernel()
    rng = np.random.default_rng(0)
    results = []
    def configs():
        for s in sizes:
            for d in dtypes:
                for t in threads:
                    for o in opts:
                        # full factorial only for 640x480 gray (or with --full-factorial); other frames: base,
                        # float64 and 4-thread variants with the optimal DFT size (exact sizes can be very slow)
                        if args.full_factorial or s[0] == "640x480" or o:
                            if args.full_factorial or s[0] == "640x480" or (d, t) in ((dtypes[0], 1), (np.float64, 1), (dtypes[0], 4)):
                                yield s, d, t, o
    for (name, w, h, ch), dt, thr, opt in configs():
        cv2.setNumThreads(thr)
        engines = [Deconvolver(h, w, dt, opt, k) for _ in range(1)] * ch
        frame = [np.ascontiguousarray(rng.random((h, w)).astype(dt)) for _ in range(ch)]
        for method, iters in methods:
            def one():
                return [engines[c].run(method, iters, frame[c]) for c in range(ch)]
            med, q1, q3, n = timed(one, args.repeats, args.warmups, args.budget)
            mem, mem_how = peak_memory_mb(one)
            fps = 1.0 / med
            results.append({"frame": name, "width": w, "height": h, "channels": ch, "method": method,
                            "iterations": iters, "dtype": np.dtype(dt).name, "threads": thr, "dft_optimal_size": opt,
                            "padded_size": [engines[0].ph, engines[0].pw], "median_ms": med * 1e3, "q1_ms": q1 * 1e3,
                            "q3_ms": q3 * 1e3, "repeats_used": n, "fps": fps, "meets_10fps": fps >= 10,
                            "meets_30fps": fps >= 30, "peak_memory_mb": mem, "memory_method": mem_how})
            print(f"{name:14s} {method:9s}{iters:4d} {np.dtype(dt).name} thr={thr} opt={int(opt)}  "
                  f"{med * 1e3:9.2f} ms  {fps:7.2f} fps  {mem:7.1f} MB  (n={n})", flush=True)
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--warmups", type=int, default=3)
    ap.add_argument("--budget", type=float, default=120.0, help="max seconds per configuration; repeats are reduced (min 3) to fit")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--full-factorial", action="store_true", help="all dtype/thread/DFT-size combinations for every frame (slow)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    info = system_info()
    res = run(a)
    out = a.out or os.path.join("results", f"bench_{info['hostname']}.json")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    json.dump({"system": info, "settings": {"repeats": a.repeats, "warmups": a.warmups, "budget_s": a.budget,
                                            "psf": f"horizontal box, length {PSF_LEN}", "quick": a.quick, "full_factorial": a.full_factorial},
               "results": res}, open(out, "w"), indent=1)
    print("wrote", out)
