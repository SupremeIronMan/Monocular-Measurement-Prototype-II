from abc import ABC, abstractmethod
import numpy as np
from typing import Optional, Dict, Any, Tuple

class BaseDepthModel(ABC):
    @abstractmethod
    def load(self, device: str) -> None:
        """Loads the model onto the specified device."""
        pass

    @abstractmethod
    def predict(self, rgb_image: np.ndarray, camera_metadata: Optional[Dict[str, Any]] = None) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        """
        Predicts depth from an RGB image.
        
        Args:
            rgb_image: Input RGB image.
            camera_metadata: Optional dictionary with camera intrinsics.
            
        Returns:
            depth_map: Dense depth map.
            validity_mask: Boolean mask indicating valid depth regions.
            metadata: Dictionary containing metadata (e.g., metric/nonmetric, units).
        """
        pass

class BaseSegmentationModel(ABC):
    @abstractmethod
    def load(self, device: str) -> None:
        """Loads the model onto the specified device."""
        pass

    @abstractmethod
    def segment_box(self, rgb_image: np.ndarray, box: Tuple[int, int, int, int]) -> Tuple[np.ndarray, float, Dict[str, Any]]:
        """
        Segments an object given a bounding box.
        
        Args:
            rgb_image: Input RGB image.
            box: Bounding box (x1, y1, x2, y2).
            
        Returns:
            mask: Binary segmentation mask.
            score: Confidence score.
            metadata: Dictionary containing additional metadata.
        """
        pass
