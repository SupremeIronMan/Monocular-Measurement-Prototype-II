import numpy as np
from typing import Dict, Any, Tuple
from .camera import CameraIntrinsics, pixel_to_3d

def estimate_dimensions(
    depth_map: np.ndarray, 
    mask: np.ndarray, 
    intrinsics: CameraIntrinsics, 
    is_metric: bool
) -> Dict[str, Any]:
    """
    Estimates 3D dimensions of the masked object.
    Requires metric depth and valid intrinsics.
    """
    if not is_metric:
        return {"error": "Depth is not metric scale", "valid": False}
        
    valid_mask = mask & (depth_map > 0)
    if not np.any(valid_mask):
        return {"error": "No valid depth pixels in mask", "valid": False}
        
    # Get pixel coordinates
    v, u = np.where(valid_mask)
    z = depth_map[valid_mask]
    
    # Back-project to 3D
    x, y, z = pixel_to_3d(u, v, z, intrinsics)
    
    # Filter outliers based on Z (e.g. 5th to 95th percentile)
    z_lower, z_upper = np.percentile(z, [5, 95])
    inliers = (z >= z_lower) & (z <= z_upper)
    
    if not np.any(inliers):
         return {"error": "All valid points rejected as outliers", "valid": False}
         
    x_in = x[inliers]
    y_in = y[inliers]
    z_in = z[inliers]
    
    # Simple camera-axis aligned extents
    width_m = float(np.max(x_in) - np.min(x_in))
    height_m = float(np.max(y_in) - np.min(y_in))
    depth_m = float(np.max(z_in) - np.min(z_in))
    
    return {
        "valid": True,
        "width_m": width_m,
        "height_m": height_m,
        "depth_m": depth_m,
        "centroid": [float(np.mean(x_in)), float(np.mean(y_in)), float(np.mean(z_in))]
    }

def save_pointcloud(filepath: str, x: np.ndarray, y: np.ndarray, z: np.ndarray, rgb: np.ndarray = None):
    """Saves a simple PLY pointcloud."""
    header = f"""ply
format ascii 1.0
element vertex {len(x)}
property float x
property float y
property float z
"""
    if rgb is not None:
        header += """property uchar red
property uchar green
property uchar blue
"""
    header += "end_header\n"
    
    with open(filepath, 'w') as f:
        f.write(header)
        for i in range(len(x)):
            if rgb is not None:
                r, g, b = rgb[i]
                f.write(f"{x[i]:.4f} {y[i]:.4f} {z[i]:.4f} {r} {g} {b}\n")
            else:
                f.write(f"{x[i]:.4f} {y[i]:.4f} {z[i]:.4f}\n")
