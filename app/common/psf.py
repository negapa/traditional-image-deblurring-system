import numpy as np
import cv2
from typing import Tuple, Optional


class PSFGenerator:

    
    # The three parametric kernels follow the evaluation package (thesis Section 3-2-3):
    # the motion line is anti-aliased, the Gaussian is cut at 3*sigma and
    # every pixel of the disk is weighted by how much of it lies inside the disk.
    # The kernel is then placed in the centre of the size x size window chosen in
    # the interface (and cut at the window edge if it is larger than the window).

    @staticmethod
    def _fit_to_window(kernel: np.ndarray, size: int) -> np.ndarray:
        size = max(3, size | 1)  # Ensure odd size
        out = np.zeros((size, size), dtype=np.float64)
        k = kernel.shape[0]
        if k <= size:
            o = (size - k) // 2
            out[o:o + k, o:o + k] = kernel
        else:
            o = (k - size) // 2
            out[:] = kernel[o:o + size, o:o + size]
        s = out.sum()
        if s > 0:
            out /= s
        else:
            out[size // 2, size // 2] = 1.0
        return out

    @staticmethod
    def motion_blur(size: int, angle: float, length: float) -> np.ndarray:
        """Straight motion of `length` pixels at `angle` degrees (counter-clockwise from +x).

        Each pixel gets weight max(0, 1 - distance to the segment), so the line is
        anti-aliased; for angle 0 this is exactly a box of `length` pixels.
        """
        length = max(float(length), 1.0)
        half = int(np.ceil((length - 1) / 2)) + 1
        ax = np.arange(-half, half + 1, dtype=np.float64)
        xx, yy = np.meshgrid(ax, ax)
        th = np.deg2rad(angle)
        dx, dy = np.cos(th), -np.sin(th)          # image y axis points down
        t = np.clip(xx * dx + yy * dy, -(length - 1) / 2, (length - 1) / 2)
        dist = np.hypot(xx - t * dx, yy - t * dy)
        kernel = np.clip(1.0 - dist, 0.0, None)
        return PSFGenerator._fit_to_window(kernel / kernel.sum(), size)

    @staticmethod
    def gaussian_blur(size: int, sigma: float) -> np.ndarray:
        """2-D Gaussian (thesis eq. 2-4), truncated at a radius of 3*sigma."""
        sigma = max(float(sigma), 1e-3)
        half = max(1, int(np.ceil(3 * sigma)))
        x = np.arange(-half, half + 1, dtype=np.float64)
        gauss_1d = np.exp(-x ** 2 / (2 * sigma ** 2))
        kernel = np.outer(gauss_1d, gauss_1d)
        return PSFGenerator._fit_to_window(kernel / kernel.sum(), size)

    @staticmethod
    def defocus_blur(size: int, radius: float, supersample: int = 7) -> np.ndarray:
        """Uniform disk of the given radius (thesis eq. 2-5); pixel weight = covered area."""
        radius = max(float(radius), 0.5)
        half = int(np.ceil(radius)) + 1
        n = 2 * half + 1
        s = (np.arange(n * supersample) + 0.5) / supersample - n / 2
        xx, yy = np.meshgrid(s, s)
        inside = (xx ** 2 + yy ** 2 <= radius ** 2).astype(np.float64)
        kernel = inside.reshape(n, supersample, n, supersample).mean(axis=(1, 3))
        return PSFGenerator._fit_to_window(kernel / kernel.sum(), size)

    @staticmethod
    def custom_from_image(image: np.ndarray) -> np.ndarray:

        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
        kernel = image.astype(np.float64)
        
        # Normalize
        kernel_sum = np.sum(kernel)
        if kernel_sum > 0:
            kernel /= kernel_sum
        else:
            # Fallback
            center = kernel.shape[0] // 2, kernel.shape[1] // 2
            kernel[center] = 1.0
            
        return kernel
    
    @staticmethod
    def resize_kernel(kernel: np.ndarray, new_size: int) -> np.ndarray:

        new_size = max(3, new_size | 1)
        resized = cv2.resize(kernel, (new_size, new_size), interpolation=cv2.INTER_LINEAR)
        
        # Re-normalize
        resized_sum = np.sum(resized)
        if resized_sum > 0:
            resized /= resized_sum
            
        return resized
    
    @staticmethod
    def pad_kernel_to_image_size(kernel: np.ndarray, image_shape: Tuple[int, int]) -> np.ndarray:

        h, w = image_shape[:2]
        kh, kw = kernel.shape[:2]
        
        # Create padded kernel
        padded = np.zeros((h, w), dtype=np.float64)
        
        # Center kernel
        start_h = (h - kh) // 2
        start_w = (w - kw) // 2
        
        padded[start_h:start_h+kh, start_w:start_w+kw] = kernel
        
        # Shift to put center at (0,0) for FFT
        padded = np.roll(padded, -(kh//2), axis=0)
        padded = np.roll(padded, -(kw//2), axis=1)
        
        return padded
    
    @staticmethod
    def visualize_kernel(kernel: np.ndarray, display_size: int = 200) -> np.ndarray:
        # Normalize to 0-255
        vis = kernel.copy()
        vis = (vis - vis.min()) / (vis.max() - vis.min() + 1e-10) * 255
        vis = vis.astype(np.uint8)
        
        # Resize for display
        vis = cv2.resize(vis, (display_size, display_size), interpolation=cv2.INTER_NEAREST)
        
        # Convert grayscale to BGR (black and white display)
        vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)
        
        return vis
    
    @staticmethod
    def edgetaper(image: np.ndarray, kernel: np.ndarray, gamma: float = 0.5) -> np.ndarray:
        if len(image.shape) == 3:
            # Process each channel
            channels = cv2.split(image)
            tapered_channels = [PSFGenerator._edgetaper_channel(ch, kernel, gamma) for ch in channels]
            return cv2.merge(tapered_channels)
        else:
            return PSFGenerator._edgetaper_channel(image, kernel, gamma)
    
    @staticmethod
    def _edgetaper_channel(channel: np.ndarray, kernel: np.ndarray, gamma: float) -> np.ndarray:

        h, w = channel.shape
        kh, kw = kernel.shape

        blurred = cv2.filter2D(channel, -1, kernel)
        
        # Create alpha mask (higher at edges)
        alpha_h = np.ones(h)
        alpha_w = np.ones(w)
        
        taper_size_h = min(kh * 2, h // 4)
        taper_size_w = min(kw * 2, w // 4)
        
        for i in range(taper_size_h):
            t = (i / taper_size_h) ** gamma
            alpha_h[i] = t
            alpha_h[-(i+1)] = t
            
        for i in range(taper_size_w):
            t = (i / taper_size_w) ** gamma
            alpha_w[i] = t
            alpha_w[-(i+1)] = t
        
        alpha = np.outer(alpha_h, alpha_w)

        result = channel * alpha + blurred * (1 - alpha)
        
        return result.astype(channel.dtype)


