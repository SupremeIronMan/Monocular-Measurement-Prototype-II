from dataclasses import dataclass
import numpy as np
from typing import Tuple

@dataclass
class CameraIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float

    def get_matrix(self) -> np.ndarray:
        """Returns the 3x3 intrinsic matrix."""
        return np.array([
            [self.fx, 0, self.cx],
            [0, self.fy, self.cy],
            [0, 0, 1]
        ], dtype=np.float32)

def pixel_to_3d(u: np.ndarray, v: np.ndarray, depth: np.ndarray, intrinsics: CameraIntrinsics) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Back-projects pixels to 3D camera coordinates.
    
    Args:
        u: Array of x-coordinates (column indices).
        v: Array of y-coordinates (row indices).
        depth: Array of depth values (Z).
        intrinsics: CameraIntrinsics object.
        
    Returns:
        X, Y, Z coordinates.
    """
    X = (u - intrinsics.cx) * depth / intrinsics.fx
    Y = (v - intrinsics.cy) * depth / intrinsics.fy
    Z = depth
    return X, Y, Z
