import cv2
import numpy as np
import os
import logging

logger = logging.getLogger(__name__)

def load_image(filepath: str) -> np.ndarray:
    """Loads an RGB image from the specified filepath."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Image not found at {filepath}")
    
    bgr_img = cv2.imread(filepath)
    if bgr_img is None:
        raise ValueError(f"Failed to load image at {filepath}. It might be corrupted or an unsupported format.")
    
    rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    logger.debug(f"Loaded image {filepath} with shape {rgb_img.shape}")
    return rgb_img
