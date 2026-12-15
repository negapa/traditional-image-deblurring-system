"""PSF generators. All kernels are odd-sized, non-negative and sum to 1."""
import numpy as np


def _normalise(k):
    return k / k.sum()


def motion_kernel(length, angle_deg):
    """Linear motion blur: anti-aliased segment of `length` pixels, angle CCW from the +x axis.

    length=L gives exactly a box of L pixels for angle 0.
    """
    length = max(float(length), 1.0)
    half = int(np.ceil((length - 1) / 2)) + 1
    ax = np.arange(-half, half + 1, dtype=np.float64)
    xx, yy = np.meshgrid(ax, ax)
    th = np.deg2rad(angle_deg)
    dx, dy = np.cos(th), -np.sin(th)          # image y axis points down
    t = np.clip(xx * dx + yy * dy, -(length - 1) / 2, (length - 1) / 2)
    dist = np.hypot(xx - t * dx, yy - t * dy)
    return _normalise(np.clip(1.0 - dist, 0.0, None))


def gaussian_kernel(sigma):
    sigma = float(sigma)
    half = max(1, int(np.ceil(3 * sigma)))
    ax = np.arange(-half, half + 1, dtype=np.float64)
    g = np.exp(-ax ** 2 / (2 * sigma ** 2))
    return _normalise(np.outer(g, g))


def disk_kernel(radius, supersample=7):
    """Uniform disk (defocus); pixel weight = area coverage (supersampled)."""
    radius = float(radius)
    half = int(np.ceil(radius)) + 1
    n = 2 * half + 1
    s = (np.arange(n * supersample) + 0.5) / supersample - n / 2
    xx, yy = np.meshgrid(s, s)
    inside = (xx ** 2 + yy ** 2 <= radius ** 2).astype(np.float64)
    k = inside.reshape(n, supersample, n, supersample).mean(axis=(1, 3))
    return _normalise(k)


def make_kernel(kind, *params):
    if kind == "motion":
        return motion_kernel(*params)
    if kind == "gauss":
        return gaussian_kernel(*params)
    if kind == "disk":
        return disk_kernel(*params)
    raise ValueError(kind)
