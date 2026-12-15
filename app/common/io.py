import numpy as np
import cv2
from typing import Tuple, Optional, Union
from pathlib import Path


class ImageUtils:
    
    SUPPORTED_FORMATS = ['.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif', '.webp']
    
    @staticmethod
    def load_image(path: str, grayscale: bool = False) -> Optional[np.ndarray]:

        try:
            flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
            image = cv2.imread(str(path), flag)
            return image
        except Exception as e:
            print(f"Error loading image: {e}")
            return None
    
    @staticmethod
    def save_image(image: np.ndarray, path: str) -> bool:

        try:
            # Ensure proper format for saving
            if image.dtype == np.float64 or image.dtype == np.float32:
                image = np.clip(image * 255, 0, 255).astype(np.uint8)
            cv2.imwrite(str(path), image)
            return True
        except Exception as e:
            print(f"Error saving image: {e}")
            return False
    
    @staticmethod
    def to_float(image: np.ndarray) -> np.ndarray:

        if image.dtype == np.uint8:
            return image.astype(np.float64) / 255.0
        elif image.dtype in [np.float32, np.float64]:
            return image.astype(np.float64)
        else:
            return image.astype(np.float64) / np.iinfo(image.dtype).max
    
    @staticmethod
    def to_uint8(image: np.ndarray) -> np.ndarray:

        if image.dtype == np.uint8:
            return image
        else:
            return np.clip(image * 255, 0, 255).astype(np.uint8)
    
    @staticmethod
    def split_channels(image: np.ndarray) -> list:

        if len(image.shape) == 2:
            return [image]
        return cv2.split(image)
    
    @staticmethod
    def merge_channels(channels: list) -> np.ndarray:

        if len(channels) == 1:
            return channels[0]
        return cv2.merge(channels)
    
    @staticmethod
    def resize_for_display(image: np.ndarray, max_size: int = 800) -> np.ndarray:

        h, w = image.shape[:2]
        scale = min(max_size / w, max_size / h, 1.0)
        
        if scale < 1.0:
            new_w = int(w * scale)
            new_h = int(h * scale)
            return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        return image
    
    @staticmethod
    def get_optimal_dft_size(image: np.ndarray) -> Tuple[int, int]:

        rows, cols = image.shape[:2]
        optimal_rows = cv2.getOptimalDFTSize(rows)
        optimal_cols = cv2.getOptimalDFTSize(cols)
        return optimal_rows, optimal_cols
    
    @staticmethod
    def pad_for_fft(image: np.ndarray, optimal_size: Optional[Tuple[int, int]] = None) -> np.ndarray:

        if optimal_size is None:
            optimal_size = ImageUtils.get_optimal_dft_size(image)
            
        rows, cols = image.shape[:2]
        opt_rows, opt_cols = optimal_size
        
        pad_bottom = opt_rows - rows
        pad_right = opt_cols - cols
        
        return cv2.copyMakeBorder(image, 0, pad_bottom, 0, pad_right, cv2.BORDER_REFLECT)
    
    @staticmethod
    def crop_to_original(image: np.ndarray, original_shape: Tuple[int, int]) -> np.ndarray:

        rows, cols = original_shape
        return image[:rows, :cols]
    
    @staticmethod
    def estimate_noise_variance(image: np.ndarray) -> float:

        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
        # Use Laplacian for noise estimation
        laplacian = cv2.Laplacian(image, cv2.CV_64F)
        sigma = np.median(np.abs(laplacian)) / 0.6745
        return sigma ** 2
    
    @staticmethod
    def compute_psnr(original: np.ndarray, processed: np.ndarray) -> float:

        mse = np.mean((original.astype(float) - processed.astype(float)) ** 2)
        if mse == 0:
            return float('inf')
        max_pixel = 255.0 if original.dtype == np.uint8 else 1.0
        return 20 * np.log10(max_pixel / np.sqrt(mse))
    
    @staticmethod
    def compute_ssim(original: np.ndarray, processed: np.ndarray) -> float:

        C1 = 6.5025  # (0.01 * 255)^2
        C2 = 58.5225  # (0.03 * 255)^2
        
        original = original.astype(np.float64)
        processed = processed.astype(np.float64)
        
        # Mean
        mu1 = cv2.GaussianBlur(original, (11, 11), 1.5)
        mu2 = cv2.GaussianBlur(processed, (11, 11), 1.5)
        
        mu1_sq = mu1 ** 2
        mu2_sq = mu2 ** 2
        mu1_mu2 = mu1 * mu2
        
        # Variance
        sigma1_sq = cv2.GaussianBlur(original ** 2, (11, 11), 1.5) - mu1_sq
        sigma2_sq = cv2.GaussianBlur(processed ** 2, (11, 11), 1.5) - mu2_sq
        sigma12 = cv2.GaussianBlur(original * processed, (11, 11), 1.5) - mu1_mu2
        
        # SSIM
        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
                   ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
        
        return float(np.mean(ssim_map))
    
    @staticmethod
    def apply_gamma_correction(image: np.ndarray, gamma: float) -> np.ndarray:

        if image.dtype == np.uint8:
            inv_gamma = 1.0 / gamma
            table = np.array([((i / 255.0) ** inv_gamma) * 255 
                             for i in np.arange(0, 256)]).astype(np.uint8)
            return cv2.LUT(image, table)
        else:
            return np.power(image, 1.0 / gamma)
    
    @staticmethod
    def adjust_brightness_contrast(image: np.ndarray, brightness: float = 0, 
                                   contrast: float = 1.0) -> np.ndarray:

        result = image.astype(np.float64)
        result = result * contrast + brightness * 255
        return np.clip(result, 0, 255).astype(np.uint8)
    
    @staticmethod
    def convert_for_qt(image: np.ndarray) -> np.ndarray:

        if len(image.shape) == 3 and image.shape[2] == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return image


