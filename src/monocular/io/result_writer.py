import os
import json
import numpy as np
import cv2
import matplotlib.pyplot as plt

class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NpEncoder, self).default(obj)

def save_outputs(
    output_dir: str, 
    image: np.ndarray, 
    depth_map: np.ndarray = None, 
    mask: np.ndarray = None, 
    report: dict = None
):
    os.makedirs(output_dir, exist_ok=True)
    
    # Save input image
    cv2.imwrite(os.path.join(output_dir, "input.jpg"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    
    if depth_map is not None:
        np.save(os.path.join(output_dir, "depth_raw.npy"), depth_map)
        
        # Save visualization
        plt.figure(figsize=(10, 8))
        plt.imshow(depth_map, cmap='plasma')
        plt.colorbar(label='Depth')
        plt.axis('off')
        plt.savefig(os.path.join(output_dir, "depth_visualization.png"), bbox_inches='tight', pad_inches=0)
        plt.close()
        
    if mask is not None:
        mask_img = (mask * 255).astype(np.uint8)
        cv2.imwrite(os.path.join(output_dir, "segmentation_mask.png"), mask_img)
        
        # Overlay
        overlay = image.copy()
        overlay[mask] = overlay[mask] * 0.5 + np.array([0, 255, 0]) * 0.5
        cv2.imwrite(os.path.join(output_dir, "segmentation_overlay.jpg"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
        
    if report is not None:
        with open(os.path.join(output_dir, "report.json"), 'w') as f:
            json.dump(report, f, indent=4, cls=NpEncoder)
