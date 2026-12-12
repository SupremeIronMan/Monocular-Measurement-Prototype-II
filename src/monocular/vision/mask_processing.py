import numpy as np
from typing import Tuple, Dict, Any

def get_depth_statistics(depth_map: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
    """Calculates depth statistics within a mask."""
    valid_mask = mask & (depth_map > 0)
    if not np.any(valid_mask):
        return {"median": 0.0, "spread": 0.0, "valid_fraction": 0.0}
        
    depths = depth_map[valid_mask]
    median_depth = float(np.median(depths))
    
    # Use interquartile range for robust spread
    q1, q3 = np.percentile(depths, [25, 75])
    spread = float(q3 - q1)
    
    valid_fraction = float(np.sum(valid_mask) / np.sum(mask)) if np.sum(mask) > 0 else 0.0
    
    return {
        "median": median_depth,
        "spread": spread,
        "valid_fraction": valid_fraction
    }
