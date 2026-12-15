import cv2
import numpy as np


def conv_reflect(x, k):
    """True 2-D convolution with reflect (half-sample symmetric) boundary, in the spatial domain.

    Used to *generate* blurred data, so that the FFT-based (circular) deconvolvers
    do not simply invert their own model ("inverse crime").
    """
    return cv2.filter2D(np.asarray(x, np.float64), -1, np.ascontiguousarray(k[::-1, ::-1], np.float64),
                        borderType=cv2.BORDER_REFLECT)


def otf(k, shape):
    """rfft2 of the kernel zero-padded to `shape` with its centre moved to the origin."""
    kh, kw = k.shape
    pad = np.zeros(shape, np.float64)
    pad[:kh, :kw] = k
    pad = np.roll(pad, (-(kh // 2), -(kw // 2)), axis=(0, 1))
    return np.fft.rfft2(pad)


def conv_circular(x, k):
    return np.fft.irfft2(np.fft.rfft2(x) * otf(k, x.shape), s=x.shape)
