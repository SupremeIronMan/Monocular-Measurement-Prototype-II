import cv2
import numpy as np
from typing import Tuple, Optional

def select_roi(image: np.ndarray, window_name: str = "Select ROI") -> Optional[Tuple[int, int, int, int]]:
    """
    Opens an interactive window to select a Region of Interest (ROI).
    
    Args:
        image: RGB image as numpy array.
        window_name: Name of the OpenCV window.
        
    Returns:
        Bounding box as (x1, y1, x2, y2) or None if selection was cancelled.
    """
    bgr_img = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    
    # cv2.selectROI returns (x, y, w, h)
    roi = cv2.selectROI(window_name, bgr_img, showCrosshair=True, fromCenter=False)
    cv2.destroyWindow(window_name)
    
    x, y, w, h = roi
    if w == 0 or h == 0:
        return None
        
    return (int(x), int(y), int(x + w), int(y + h))
