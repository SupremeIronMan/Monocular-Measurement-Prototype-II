import pytest
import numpy as np
import os
from monocular.pipeline import MonocularPipeline
from monocular.geometry.camera import CameraIntrinsics

class MockDepthModel:
    def load(self, device): pass
    def predict(self, img, cam_meta=None):
        return np.ones(img.shape[:2]), np.ones(img.shape[:2], dtype=bool), {"is_metric": True, "unit": "meters"}

class MockSegModel:
    def load(self, device): pass
    def segment_box(self, img, box):
        mask = np.zeros(img.shape[:2], dtype=bool)
        x1, y1, x2, y2 = box
        mask[y1:y2, x1:x2] = True
        return mask, 0.9, {}

def test_pipeline_full(tmp_path):
    pipeline = MonocularPipeline(device="cpu")
    # Inject mocks
    pipeline.depth_model = MockDepthModel()
    pipeline.seg_model = MockSegModel()
    
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    bbox = (20, 20, 80, 80)
    intrinsics = CameraIntrinsics(100, 100, 50, 50)
    
    out_dir = str(tmp_path / "output")
    report = pipeline.run_full(img, bbox, intrinsics, out_dir)
    
    assert report["reliability"] == "USABLE"
    assert "dimensions" in report
    assert os.path.exists(os.path.join(out_dir, "report.json"))
    assert os.path.exists(os.path.join(out_dir, "pointcloud.ply"))
    assert os.path.exists(os.path.join(out_dir, "segmentation_mask.png"))
