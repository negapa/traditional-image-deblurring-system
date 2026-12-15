import numpy as np
import cv2
from typing import Dict, Any, Optional, List, Tuple, Callable
from enum import Enum
# from scipy.signal import fftconvolve


# ----------------------------------------------------------------------------
# Shared helpers (same approach as the evaluation package, thesis Sections 3-2-3 and 4-6):
# the image is extended by reflection by the kernel radius before the FFT, so the
# FFT does not wrap the left border onto the right one (no border stripes).
# ----------------------------------------------------------------------------

def pad_reflect(channel: np.ndarray, psf: np.ndarray) -> Tuple[np.ndarray, int]:
    """Reflect-pad the channel by the kernel radius on every side."""
    r = max(psf.shape) // 2
    return np.pad(channel, r, mode='symmetric'), r


def crop(padded: np.ndarray, r: int, rows: int, cols: int) -> np.ndarray:
    return padded[r:r + rows, r:r + cols]


def psf_to_otf(psf: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    """FFT of the kernel zero-padded to `shape`, with the kernel centre moved to (0, 0)."""
    kh, kw = psf.shape
    padded = np.zeros(shape, dtype=np.float64)
    padded[:kh, :kw] = psf
    padded = np.roll(padded, (-(kh // 2), -(kw // 2)), axis=(0, 1))
    return np.fft.fft2(padded)


def to_uint8(x: np.ndarray) -> np.ndarray:
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)


class DeblurMethod(Enum):
    WIENER = "wiener"
    LUCY_RICHARDSON = "lucy_richardson"
    TIKHONOV = "tikhonov"
    INVERSE = "inverse"
    # TV = "tv"


class WienerFilter:

    name = "Wiener Filter"
    
    parameters = {
        'nsr': {
            'name': 'NSR (Noise-to-Signal Ratio)',
            'type': 'float',
            'min': 0.0001,
            'max': 0.5,
            'default': 0.01,
            'step': 0.001,
            'tooltip': 'Higher values reduce noise but may blur edges'
        }
    }
    
    @staticmethod
    def deblur(image: np.ndarray, psf: np.ndarray, nsr: float = 0.01) -> np.ndarray:
        if len(image.shape) == 3:
            channels = cv2.split(image)
            deblurred_channels = [WienerFilter._deblur_channel(ch, psf, nsr) for ch in channels]
            return cv2.merge(deblurred_channels)
        else:
            return WienerFilter._deblur_channel(image, psf, nsr)
    
    @staticmethod
    def _deblur_channel(channel: np.ndarray, psf: np.ndarray, nsr: float) -> np.ndarray:
        channel_float = channel.astype(np.float64) / 255.0
        rows, cols = channel.shape
        y, r = pad_reflect(channel_float, psf)

        G = np.fft.fft2(y)
        H = psf_to_otf(psf, y.shape)
        F = np.conj(H) * G / (np.abs(H) ** 2 + nsr)          # thesis eq. (3-3)

        result = np.real(np.fft.ifft2(F))
        return to_uint8(crop(result, r, rows, cols))
    
    @staticmethod
    def estimate_optimal_nsr(image: np.ndarray, psf: np.ndarray) -> float:
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        noise_var = np.median(np.abs(laplacian)) / 0.6745
        signal_var = np.var(gray.astype(float))
        nsr = (noise_var ** 2) / (signal_var + 1e-10)
        return np.clip(nsr, 0.001, 0.1)


class LucyRichardson:

    
    name = "Richardson-Lucy"
    
    parameters = {
        'iterations': {
            'name': 'Iterations',
            'type': 'int',
            'min': 1,
            'max': 100,
            'default': 15,
            'step': 1,
        },
        'nsr': {
            'name': 'NSR (Damping)',
            'type': 'float',
            'min': 0.0,
            'max': 0.1,
            'default': 0.0,
            'step': 0.005,

        },
    }

    
    _DAMPING_K = 20.0
    
    @staticmethod
    def _prepare_psf(psf: np.ndarray) -> Optional[np.ndarray]:
        psf_copy = psf.astype(np.float64).copy()
        psf_sum = np.sum(psf_copy)
        if psf_sum <= 0:
            return None
        psf_copy /= psf_sum
        return psf_copy
    
    @staticmethod
    def _flip_psf(psf: np.ndarray) -> np.ndarray:
        return np.flipud(np.fliplr(psf))
    
    @staticmethod
    def _to_float(channel: np.ndarray) -> np.ndarray:
        if channel.dtype == np.uint8:
            return channel.astype(np.float64) / 255.0
        else:
            channel_float = channel.astype(np.float64)
            if channel_float.max() > 1.0:
                channel_float /= 255.0
            return np.clip(channel_float, 0, 1)
    
    @staticmethod
    def deblur(image: np.ndarray, psf: np.ndarray, iterations: int = 15,
               nsr: float = 0.0, clip_negative: bool = True, 
               progress_callback: Optional[Callable[[int], None]] = None) -> np.ndarray:
        psf_prepared = LucyRichardson._prepare_psf(psf)
        if psf_prepared is None:
            print("Warning: Invalid PSF (sum <= 0), returning input image")
            if image.dtype != np.uint8:
                return np.clip(image * 255, 0, 255).astype(np.uint8)
            return image.copy()
        
        psf_flipped = LucyRichardson._flip_psf(psf_prepared)
        
        if len(image.shape) == 3:
            channels = cv2.split(image)
            num_channels = len(channels)
            total_work = iterations * num_channels
            
            deblurred_channels = []
            for ch_idx, ch in enumerate(channels):
                def channel_progress(iter_progress, ch_idx=ch_idx):
                    if progress_callback:
                        channel_iters_done = int(iter_progress / 100 * iterations)
                        total_done = ch_idx * iterations + channel_iters_done
                        overall = int(100 * total_done / total_work)
                        progress_callback(overall)
                
                deblurred = LucyRichardson._deblur_channel(
                    ch, psf_prepared, psf_flipped, iterations, nsr, 
                    clip_negative, channel_progress
                )
                deblurred_channels.append(deblurred)
            
            if progress_callback:
                progress_callback(100)
            
            return cv2.merge(deblurred_channels)
        else:
            result = LucyRichardson._deblur_channel(
                image, psf_prepared, psf_flipped, iterations, nsr,
                clip_negative, progress_callback
            )
            if progress_callback:
                progress_callback(100)
            return result
    
    @staticmethod
    def _deblur_channel(channel: np.ndarray, psf: np.ndarray, psf_flipped: np.ndarray,
                        iterations: int, nsr: float, clip_negative: bool,
                        progress_callback: Optional[Callable[[int], None]] = None) -> np.ndarray:
        # Convolutions are done with the FFT on the reflect-padded image; correlation
        # with the flipped kernel is multiplication by conj(H).  psf_flipped is kept
        # in the signature for compatibility but is not needed in the FFT form.
        channel_float = LucyRichardson._to_float(channel)
        rows, cols = channel_float.shape
        y, r = pad_reflect(channel_float, psf)
        y = np.maximum(y, 1e-6)
        H = psf_to_otf(psf, y.shape)
        H_conj = np.conj(H)
        estimate = y.copy()                                   # x_0 = y
        eps = 1e-12

        # Optional damping: the correction is raised to 1/(1 + 20*nsr); nsr = 0 gives thesis eq. (3-6).
        damp = 1.0 / (1.0 + LucyRichardson._DAMPING_K * nsr) if nsr > 0 else 1.0

        for i in range(iterations):
            convolved = np.real(np.fft.ifft2(np.fft.fft2(estimate) * H))
            ratio = y / np.maximum(convolved, eps)
            correction = np.real(np.fft.ifft2(np.fft.fft2(ratio) * H_conj))
            correction = np.where(np.isfinite(correction), correction, 1.0)

            if damp < 1.0:
                estimate = estimate * np.power(np.maximum(correction, eps), damp)
            else:
                estimate = estimate * correction

            if clip_negative:
                estimate = np.maximum(estimate, 0)

            if progress_callback:
                progress_callback(int((i + 1) / iterations * 100))

        return to_uint8(crop(estimate, r, rows, cols))


class TikhonovFilter:

    
    name = "Tikhonov (Regularized)"
    
    parameters = {
        'lambda_reg': {
            'name': 'Lambda (λ)',
            'type': 'float',
            'min': 0.0001,
            'max': 1.0,
            'default': 0.01,
            'step': 0.001,
        },
        'regularizer': {
            'name': 'Regularizer Type',
            'type': 'choice',
            'options': ['laplacian', 'identity', 'gradient'],
            'default': 'laplacian',

        }
    }
    
    
    @staticmethod
    def deblur(image: np.ndarray, psf: np.ndarray, lambda_reg: float = 0.01,
               regularizer: str = 'laplacian') -> np.ndarray:

        if len(image.shape) == 3:
            channels = cv2.split(image)
            deblurred_channels = [
                TikhonovFilter._deblur_channel(ch, psf, lambda_reg, regularizer) 
                for ch in channels
            ]
            return cv2.merge(deblurred_channels)
        else:
            return TikhonovFilter._deblur_channel(image, psf, lambda_reg, regularizer)
    
    @staticmethod
    def _deblur_channel(channel: np.ndarray, psf: np.ndarray, 
                        lambda_reg: float, regularizer: str) -> np.ndarray:
        channel_float = channel.astype(np.float64) / 255.0
        rows, cols = channel.shape
        y, r = pad_reflect(channel_float, psf)
        prow, pcol = y.shape

        G = np.fft.fft2(y)
        H = psf_to_otf(psf, y.shape)
        L = TikhonovFilter._get_regularizer_fft(prow, pcol, regularizer)

        F = np.conj(H) * G / (np.abs(H) ** 2 + lambda_reg * np.abs(L) ** 2 + 1e-10)   # thesis eq. (3-5)
        result = np.real(np.fft.ifft2(F))
        return to_uint8(crop(result, r, rows, cols))
    
    @staticmethod
    def _get_regularizer_fft(rows: int, cols: int, regularizer_type: str) -> np.ndarray:
        if regularizer_type == 'identity':
            return np.ones((rows, cols), dtype=np.float64)
        elif regularizer_type == 'laplacian':
            laplacian = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=np.float64)
            L = np.zeros((rows, cols), dtype=np.float64)
            L[:3, :3] = laplacian
            L = np.roll(L, -1, axis=0)
            L = np.roll(L, -1, axis=1)
            return np.fft.fft2(L)
        elif regularizer_type == 'gradient':
            gx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64) / 4
            gy = gx.T
            Gx = np.zeros((rows, cols), dtype=np.float64)
            Gy = np.zeros((rows, cols), dtype=np.float64)
            Gx[:3, :3] = gx
            Gy[:3, :3] = gy
            Gx = np.roll(Gx, -1, axis=0)
            Gx = np.roll(Gx, -1, axis=1)
            Gy = np.roll(Gy, -1, axis=0)
            Gy = np.roll(Gy, -1, axis=1)
            Gx_fft = np.fft.fft2(Gx)
            Gy_fft = np.fft.fft2(Gy)
            return np.sqrt(np.abs(Gx_fft)**2 + np.abs(Gy_fft)**2)
        else:
            return np.ones((rows, cols), dtype=np.float64)


class InverseFilter:

    name = "Inverse Filter"
 
    parameters = {
        'threshold': {
            'name': 'Threshold',
            'type': 'float',
            'min': 0.0,
            'max': 0.5,
            'default': 0.0,
            'step': 0.001,
        },
        # 'use_pseudoinverse': {
        #     'name': 'Use Pseudo-inverse',
        #     'type': 'bool',
        #     'default': False,
        #     'tooltip': 'Use thresholded pseudo-inverse for stability'
        # }
    }
    
    
    @staticmethod
    def deblur(image: np.ndarray, psf: np.ndarray, threshold: float = 0.05,
               use_pseudoinverse: bool = True) -> np.ndarray:

        if len(image.shape) == 3:
            channels = cv2.split(image)
            deblurred_channels = [
                InverseFilter._deblur_channel(ch, psf, threshold, use_pseudoinverse) 
                for ch in channels
            ]
            return cv2.merge(deblurred_channels)
        else:
            return InverseFilter._deblur_channel(image, psf, threshold, use_pseudoinverse)
    
    @staticmethod
    def _deblur_channel(channel: np.ndarray, psf: np.ndarray, 
                        threshold: float, use_pseudoinverse: bool) -> np.ndarray:
        channel_float = channel.astype(np.float64) / 255.0
        rows, cols = channel.shape
        y, r = pad_reflect(channel_float, psf)

        G = np.fft.fft2(y)
        H = psf_to_otf(psf, y.shape)
        
        if use_pseudoinverse:
            H_mag = np.abs(H)
            H_inv = np.zeros_like(H)
            mask = H_mag >= max(threshold, 1e-12)       # as in the evaluation package: never divide by |H| = 0
            H_inv[mask] = np.conj(H[mask]) / (H_mag[mask] ** 2)
            F = G * H_inv
        else:
            eps = threshold
            F = G / (H + eps)

        result = np.real(np.fft.ifft2(F))
        return to_uint8(crop(result, r, rows, cols))


# ###############################################################################
# # TOTAL VARIATION


# class TVDeblur:
#     """Total Variation regularized deconvolution using ADMM."""
    
#     name = "Total Variation"
#     description = "TV-regularized deconvolution preserving edges while removing noise"
    
#     parameters = {
#         'lambda_tv': {
#             'name': 'Lambda (TV weight)',
#             'type': 'float',
#             'min': 0.0001,
#             'max': 0.2,
#             'default': 0.01,
#             'step': 0.0001,
#             'tooltip': 'TV regularization strength (higher = smoother, lower = sharper)'
#         },
#         'rho': {
#             'name': 'Rho (ADMM penalty)',
#             'type': 'float',
#             'min': 0.1,
#             'max': 10.0,
#             'default': 1.0,
#             'step': 0.1,
#             'tooltip': 'ADMM penalty parameter (affects convergence speed)'
#         },
#         'iterations': {
#             'name': 'Iterations',
#             'type': 'int',
#             'min': 5,
#             'max': 200,
#             'default': 50,
#             'step': 1,
#             'tooltip': 'Number of ADMM iterations'
#         },
#         'tolerance': {
#             'name': 'Tolerance',
#             'type': 'float',
#             'min': 0.000001,
#             'max': 0.01,
#             'default': 0.0001,
#             'step': 0.000001,
#             'tooltip': 'Convergence tolerance (relative change threshold)'
#         },
#         'epsilon': {
#             'name': 'Epsilon (smoothing)',
#             'type': 'float',
#             'min': 0.00000001,
#             'max': 0.01,
#             'default': 0.001,
#             'step': 0.00000001,
#             'tooltip': 'Small constant for numerical stability in TV'
#         },
#         'clip_to_valid': {
#             'name': 'Clip to Valid Range',
#             'type': 'bool',
#             'default': True,
#             'tooltip': 'Clip output to [0, 1] range'
#         },
#         'use_edgetaper': {
#             'name': 'Use Edge Tapering',
#             'type': 'bool',
#             'default': False,
#             'tooltip': 'Apply edge tapering to reduce boundary artifacts'
#         }
#     }
    
#     guidance = """
#     **Total Variation (TV) Deconvolution Tips:**
#     • Excellent for preserving sharp edges while smoothing noise
#     • Higher lambda → smoother result, less noise but may lose detail
#     • Lower lambda → sharper result but may amplify noise
#     • Rho affects convergence: too low = slow, too high = unstable
#     • Start with defaults, then adjust lambda based on noise level
#     """
    
#     @staticmethod
#     def deblur(image: np.ndarray, psf: np.ndarray,
#                lambda_tv: float = 0.01, rho: float = 1.0, iterations: int = 50,
#                tolerance: float = 1e-4, epsilon: float = 1e-3,
#                clip_to_valid: bool = True, use_edgetaper: bool = False,
#                progress_callback: Optional[Callable[[int], None]] = None) -> np.ndarray:
#         """Apply TV-regularized deconvolution using ADMM."""
#         if len(image.shape) == 3:
#             channels = cv2.split(image)
#             deblurred_channels = []
#             for ch in channels:
#                 deblurred = TVDeblur._deblur_channel(
#                     ch, psf, lambda_tv, rho, iterations, tolerance,
#                     epsilon, clip_to_valid, use_edgetaper, progress_callback
#                 )
#                 deblurred_channels.append(deblurred)
#             return cv2.merge(deblurred_channels)
#         else:
#             return TVDeblur._deblur_channel(
#                 image, psf, lambda_tv, rho, iterations, tolerance,
#                 epsilon, clip_to_valid, use_edgetaper, progress_callback
#             )
    
#     @staticmethod
#     def _deblur_channel(channel: np.ndarray, psf: np.ndarray,
#                         lambda_tv: float, rho: float, iterations: int,
#                         tolerance: float, epsilon: float,
#                         clip_to_valid: bool, use_edgetaper: bool,
#                         progress_callback: Optional[Callable[[int], None]] = None) -> np.ndarray:
#         y = channel.astype(np.float64) / 255.0
#         rows, cols = y.shape
        
#         psf = psf.astype(np.float64)
#         psf = psf / (np.sum(psf) + 1e-12)
        
#         if use_edgetaper:
#             y = TVDeblur._edgetaper(y, psf)
        
#         H = TVDeblur._pad_psf_fft(psf, rows, cols)
#         H_conj = np.conj(H)
#         H_abs_sq = np.abs(H) ** 2
        
#         Dx = np.zeros((rows, cols), dtype=np.float64)
#         Dx[0, 0] = -1
#         Dx[0, -1] = 1
#         Dx_fft = np.fft.fft2(Dx)
#         Dx_conj = np.conj(Dx_fft)
#         Dx_abs_sq = np.abs(Dx_fft) ** 2
        
#         Dy = np.zeros((rows, cols), dtype=np.float64)
#         Dy[0, 0] = -1
#         Dy[-1, 0] = 1
#         Dy_fft = np.fft.fft2(Dy)
#         Dy_conj = np.conj(Dy_fft)
#         Dy_abs_sq = np.abs(Dy_fft) ** 2
        
#         denom = H_abs_sq + rho * (Dx_abs_sq + Dy_abs_sq) + 1e-10
#         Y = np.fft.fft2(y)
        
#         x = y.copy()
#         vx = np.zeros_like(x)
#         vy = np.zeros_like(x)
#         ux = np.zeros_like(x)
#         uy = np.zeros_like(x)
#         x_prev = x.copy()
        
#         for k in range(iterations):
#             diff_x = vx - ux
#             diff_y = vy - uy
#             rhs = H_conj * Y + rho * (Dx_conj * np.fft.fft2(diff_x) + Dy_conj * np.fft.fft2(diff_y))
#             X = rhs / denom
#             x = np.real(np.fft.ifft2(X))
            
#             grad_x = np.roll(x, -1, axis=1) - x
#             grad_y = np.roll(x, -1, axis=0) - x
            
#             zx = grad_x + ux
#             zy = grad_y + uy
            
#             s = np.sqrt(zx**2 + zy**2 + epsilon**2)
#             shrink = np.maximum(0, s - lambda_tv / rho) / (s + 1e-12)
#             vx = shrink * zx
#             vy = shrink * zy
            
#             ux = ux + (grad_x - vx)
#             uy = uy + (grad_y - vy)
            
#             rel_change = np.linalg.norm(x - x_prev) / (np.linalg.norm(x_prev) + 1e-12)
#             x_prev = x.copy()
            
#             if rel_change < tolerance:
#                 if progress_callback:
#                     progress_callback(100)
#                 break
            
#             if progress_callback:
#                 progress_callback(int((k + 1) / iterations * 100))
        
#         if clip_to_valid:
#             x = np.clip(x, 0, 1)
#         return (x * 255).astype(np.uint8)
    
#     @staticmethod
#     def _pad_psf_fft(psf: np.ndarray, rows: int, cols: int) -> np.ndarray:
#         kh, kw = psf.shape
#         if kh > rows or kw > cols:
#             new_kh = min(kh, rows - 2) | 1
#             new_kw = min(kw, cols - 2) | 1
#             psf = cv2.resize(psf, (new_kw, new_kh))
#             psf = psf / (np.sum(psf) + 1e-12)
#             kh, kw = psf.shape
        
#         psf_padded = np.zeros((rows, cols), dtype=np.float64)
#         center_h = kh // 2
#         center_w = kw // 2
#         psf_padded[:kh - center_h, :kw - center_w] = psf[center_h:, center_w:]
#         psf_padded[:kh - center_h, cols - center_w:] = psf[center_h:, :center_w]
#         psf_padded[rows - center_h:, :kw - center_w] = psf[:center_h, center_w:]
#         psf_padded[rows - center_h:, cols - center_w:] = psf[:center_h, :center_w]
#         return np.fft.fft2(psf_padded)
    
#     @staticmethod
#     def _edgetaper(image: np.ndarray, psf: np.ndarray, gamma: float = 0.5) -> np.ndarray:
#         h, w = image.shape
#         kh, kw = psf.shape
#         blurred = cv2.filter2D(image, -1, psf, borderType=cv2.BORDER_REFLECT)
        
#         alpha_h = np.ones(h)
#         alpha_w = np.ones(w)
#         taper_size_h = min(kh * 2, h // 4)
#         taper_size_w = min(kw * 2, w // 4)
        
#         for i in range(taper_size_h):
#             t = (i / taper_size_h) ** gamma
#             alpha_h[i] = t
#             alpha_h[-(i + 1)] = t
        
#         for i in range(taper_size_w):
#             t = (i / taper_size_w) ** gamma
#             alpha_w[i] = t
#             alpha_w[-(i + 1)] = t
        
#         alpha = np.outer(alpha_h, alpha_w)
#         return image * alpha + blurred * (1 - alpha)
    
#     @staticmethod
#     def deblur_single(image: np.ndarray, **kwargs) -> np.ndarray:
#         """Alternative entry point for single-image deblurring."""
#         psf = kwargs.pop('psf', None)
#         if psf is None:
#             psf = np.zeros((3, 3), dtype=np.float64)
#             psf[1, 1] = 1.0
#         return TVDeblur.deblur(image, psf, **kwargs)


class DeblurEngine:
    
    METHODS = {
        DeblurMethod.WIENER: WienerFilter,
        DeblurMethod.LUCY_RICHARDSON: LucyRichardson,
        DeblurMethod.TIKHONOV: TikhonovFilter,
        DeblurMethod.INVERSE: InverseFilter,
    }
    
    METHOD_INFO = {
        DeblurMethod.WIENER: {'name': 'Wiener Filter'},
        DeblurMethod.LUCY_RICHARDSON: {'name': 'Richardson-Lucy'},
        DeblurMethod.TIKHONOV: {'name': 'Tikhonov (Regularized)'},
        DeblurMethod.INVERSE: {'name': 'Inverse Filter'},
    }
    
    def __init__(self):
        self.current_method = DeblurMethod.WIENER
        self.current_params = {}
        self.psf = None
        self.estimated_psf = None
        self.progress_callback = None
    
    def set_method(self, method: DeblurMethod):
        self.current_method = method
        self.current_params = self.get_default_params(method)
    
    def get_method_class(self, method: DeblurMethod = None):
        method = method or self.current_method
        return self.METHODS.get(method)
    
    def get_default_params(self, method: DeblurMethod = None) -> Dict[str, Any]:
        method = method or self.current_method
        method_class = self.METHODS.get(method)
        if method_class and hasattr(method_class, 'parameters'):
            return {key: param['default'] for key, param in method_class.parameters.items()}
        return {}
    
    def get_param_definitions(self, method: DeblurMethod = None) -> Dict[str, Dict]:
        method = method or self.current_method
        method_class = self.METHODS.get(method)
        if method_class and hasattr(method_class, 'parameters'):
            return method_class.parameters
        return {}
    
    def get_guidance(self, method: DeblurMethod = None) -> str:
        method = method or self.current_method
        method_class = self.METHODS.get(method)
        if method_class and hasattr(method_class, 'guidance'):
            return method_class.guidance
        return ""
    
    def set_params(self, params: Dict[str, Any]):
        self.current_params.update(params)
    
    def set_psf(self, psf: np.ndarray):
        self.psf = psf.astype(np.float64)
        psf_sum = np.sum(self.psf)
        if psf_sum > 0:
            self.psf /= psf_sum
    
    def set_progress_callback(self, callback: Callable[[int], None]):
        self.progress_callback = callback
    
    def deblur(self, image: np.ndarray, method: DeblurMethod = None,
               params: Dict[str, Any] = None, psf: np.ndarray = None) -> np.ndarray:
        try:
            method = method or self.current_method
            params = params or self.current_params
            psf = psf if psf is not None else self.psf
            
            if psf is None:
                print("Warning: No PSF provided for deblurring")
                return image.copy()
            
            if image is None:
                print("Warning: No image provided for deblurring")
                return None
            
            method_class = self.METHODS.get(method)
            if method_class is None:
                raise ValueError(f"Unknown method: {method}")
            
            psf = np.ascontiguousarray(psf.astype(np.float64))
            psf_sum = np.sum(psf)
            if psf_sum > 0:
                psf = psf / psf_sum
            
            if method == DeblurMethod.WIENER:
                return method_class.deblur(image, psf, nsr=params.get('nsr', 0.01))
            elif method == DeblurMethod.LUCY_RICHARDSON:
                return method_class.deblur(
                    image, psf,
                    iterations=params.get('iterations', 15),
                    nsr=params.get('nsr', 0.0),
                    clip_negative=params.get('clip_negative', True),
                    progress_callback=self.progress_callback
                )
            elif method == DeblurMethod.TIKHONOV:
                return method_class.deblur(
                    image, psf,
                    lambda_reg=params.get('lambda_reg', 0.01),
                    regularizer=params.get('regularizer', 'laplacian')
                )
            elif method == DeblurMethod.INVERSE:
                return method_class.deblur(
                    image, psf,
                    threshold=params.get('threshold', 0.05),
                    use_pseudoinverse=params.get('use_pseudoinverse', True)
                )
            # elif method == DeblurMethod.TV:
                # return method_class.deblur(
                #     image, psf,
                #     lambda_tv=params.get('lambda_tv', 0.01),
                #     rho=params.get('rho', 1.0),
                #     iterations=params.get('iterations', 50),
                #     tolerance=params.get('tolerance', 1e-4),
                #     epsilon=params.get('epsilon', 1e-3),
                #     clip_to_valid=params.get('clip_to_valid', True),
                #     use_edgetaper=params.get('use_edgetaper', False),
                #     progress_callback=self.progress_callback
                # )
            else:
                raise ValueError(f"Method {method} not implemented")
                
        except Exception as e:
            print(f"Deblurring error: {e}")
            import traceback
            traceback.print_exc()
            return image.copy() if image is not None else None
    
    def deblur_chain(self, image: np.ndarray, chain: List[Tuple[DeblurMethod, Dict[str, Any]]],
                     psf: np.ndarray = None) -> np.ndarray:
        result = image.copy()
        for method, params in chain:
            result = self.deblur(result, method, params, psf)
        return result
    
    def get_estimated_psf(self) -> Optional[np.ndarray]:
        return self.estimated_psf
    
    @staticmethod
    def list_methods() -> List[Dict[str, Any]]:
        return [
            {'id': method, 'name': info['name'], 'description': info['description']}
            for method, info in DeblurEngine.METHOD_INFO.items()
        ]
    
    # @staticmethod
    # def requires_psf(method: DeblurMethod) -> bool:
    #     return method not in [DeblurMethod.DRIZZLE]
    
    @staticmethod
    def is_iterative(method: DeblurMethod) -> bool:
        return method in [DeblurMethod.LUCY_RICHARDSON] #, DeblurMethod.TV

