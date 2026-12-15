"""Inverse, Wiener, Tikhonov and Richardson-Lucy deconvolution (FFT based, float images in [0,1])."""
import numpy as np

from .ops import conv_circular, otf

METHODS = ("inverse", "wiener", "tikhonov", "lr")
_LAP = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], np.float64)


def inverse_filter(y, k, thresh=0.0):
    """X = Y/H; frequencies with |H| < thresh (or ~0) are zeroed (thresholded inverse, thesis eq. 3-2)."""
    H = otf(k, y.shape)
    keep = np.abs(H) >= max(thresh, 1e-12)
    X = np.where(keep, np.fft.rfft2(y) / np.where(keep, H, 1.0), 0.0)
    return np.fft.irfft2(X, s=y.shape)


def wiener(y, k, K):
    """X = conj(H) Y / (|H|^2 + K), K = noise-to-signal power ratio (constant)."""
    H = otf(k, y.shape)
    return np.fft.irfft2(np.conj(H) * np.fft.rfft2(y) / (np.abs(H) ** 2 + K), s=y.shape)


def tikhonov(y, k, lam, reg="laplacian"):
    """argmin ||h*x-y||^2 + lam ||Lx||^2, solved in the Fourier domain (circular)."""
    H = otf(k, y.shape)
    if reg == "identity":
        L2 = 1.0
    elif reg == "laplacian":
        L2 = np.abs(otf(_LAP, y.shape)) ** 2
    else:
        raise ValueError(reg)
    return np.fft.irfft2(np.conj(H) * np.fft.rfft2(y) / (np.abs(H) ** 2 + lam * L2), s=y.shape)


def _lr_iter(y, x, H):
    shape = y.shape
    est = np.fft.irfft2(np.fft.rfft2(x) * H, s=shape)
    ratio = y / np.maximum(est, 1e-12)
    corr = np.fft.irfft2(np.fft.rfft2(ratio) * np.conj(H), s=shape)
    return x * corr


def _pad_for(y, k, boundary):
    if boundary == "reflect":
        r = max(k.shape) // 2
        return np.pad(y, r, mode="symmetric"), r
    return y, 0


def lr_path(y, k, n_iter, boundary="circular"):
    """Generator of Richardson-Lucy iterates x_1..x_n (multiplicative update, x_0 = clipped y)."""
    yp, r = _pad_for(y, k, boundary)
    yp = np.maximum(yp, 1e-6)
    H = otf(k, yp.shape)
    x = yp.copy()
    for _ in range(n_iter):
        x = _lr_iter(yp, x, H)
        yield x[r:-r, r:-r] if r else x


def richardson_lucy(y, k, n_iter, boundary="circular"):
    x = None
    for x in lr_path(y, k, n_iter, boundary):
        pass
    return x


def edgetaper(y, k):
    """Edge tapering in the spirit of MATLAB's edgetaper: blend the image with its blurred version
    near the borders, using a window derived from the autocorrelation of the PSF marginals.
    (Not verified bit-exact against MATLAB.)"""
    def window(n, p):
        z = np.correlate(p, p, "full")
        z = z / z.max()
        m = len(p)
        full = np.zeros(n)
        for lag in range(-(m - 1), m):
            full[lag % n] = z[lag + m - 1]
        return 1.0 - full
    alpha = np.outer(window(y.shape[0], k.sum(axis=1)), window(y.shape[1], k.sum(axis=0)))
    return alpha * y + (1 - alpha) * conv_circular(y, k)


def deconvolve(method, y, k, param, boundary="reflect", reg="laplacian"):
    """Unified entry point. param = thresh | K | lambda | n_iter. boundary: circular | reflect | taper."""
    if method == "lr":
        if boundary == "taper":
            return richardson_lucy(edgetaper(y, k), k, int(param), "circular")
        return richardson_lucy(y, k, int(param), boundary)
    r = 0
    if boundary == "taper":
        y = edgetaper(y, k)
    elif boundary == "reflect":
        y, r = _pad_for(y, k, "reflect")
    if method == "inverse":
        x = inverse_filter(y, k, param)
    elif method == "wiener":
        x = wiener(y, k, param)
    elif method == "tikhonov":
        x = tikhonov(y, k, param, reg)
    else:
        raise ValueError(method)
    return x[r:-r, r:-r] if r else x
