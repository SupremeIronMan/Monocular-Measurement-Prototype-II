import os
import torch
import numpy as np
from typing import Tuple, Dict, Any
import logging
from .base import BaseSegmentationModel

logger = logging.getLogger(__name__)

class MobileSAMAdapter(BaseSegmentationModel):
    def __init__(self, checkpoint_path="models/MobileSAM/weights/mobile_sam.pt"):
        self.checkpoint_path = os.path.abspath(checkpoint_path)
        self.device = "cpu"
        self.predictor = None

    def load(self, device: str) -> None:
        if not os.path.exists(self.checkpoint_path):
            raise FileNotFoundError(f"MobileSAM weights not found at {self.checkpoint_path}")
            
        self.device = device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Loading MobileSAM on {self.device} from {self.checkpoint_path}...")
        
        from mobile_sam import sam_model_registry, SamPredictor
        
        mobile_sam = sam_model_registry["vit_t"](checkpoint=self.checkpoint_path)
        mobile_sam = mobile_sam.to(self.device).eval()
        self.predictor = SamPredictor(mobile_sam)
        
        logger.info("MobileSAM loaded successfully.")

    def segment_box(self, rgb_image: np.ndarray, box: Tuple[int, int, int, int]) -> Tuple[np.ndarray, float, Dict[str, Any]]:
        if self.predictor is None:
            raise RuntimeError("Model not loaded. Call load() first.")
            
        # Ensure box is in correct format [x1, y1, x2, y2]
        input_box = np.array(box)
        
        self.predictor.set_image(rgb_image)
        
        masks, scores, logits = self.predictor.predict(
            point_coords=None,
            point_labels=None,
            box=input_box[None, :],
            multimask_output=False,
        )
        
        # masks is (1, H, W) for multimask_output=False
        mask = masks[0]
        score = float(scores[0])
        
        metadata = {
            "model": "MobileSAM_vit_t",
            "score": score
        }
        
        return mask, score, metadata
