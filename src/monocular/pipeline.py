
import os
import time
import logging
from typing import Optional, Tuple

import numpy as np

from .models.metric3d import Metric3DAdapter
from .models.mobilesam import MobileSAMAdapter
from .geometry.camera import CameraIntrinsics, pixel_to_3d
from .geometry.dimensions import estimate_dimensions, save_pointcloud
from .vision.mask_processing import get_depth_statistics
from .io.result_writer import save_outputs


logger = logging.getLogger(__name__)


class MonocularPipeline:
    def __init__(self, device: str = "auto", depth_variant="vit_small"):
        self.device = device

        self.depth_model = Metric3DAdapter(
            variant=depth_variant,
            device=device
        )

        self.seg_model = MobileSAMAdapter()

    def load_models(self, load_depth=True, load_seg=True):
        if load_depth:
            self.depth_model.load(self.device)

        if load_seg:
            self.seg_model.load(self.device)

    def run_depth(
        self,
        image: np.ndarray,
        intrinsics: Optional[CameraIntrinsics] = None
    ):
        t0 = time.time()

        cam_meta = None

        if intrinsics is not None:
            cam_meta = {
                "fx": intrinsics.fx,
                "fy": intrinsics.fy,
                "cx": intrinsics.cx,
                "cy": intrinsics.cy
            }

        depth_map, validity_mask, metadata = self.depth_model.predict(
            image,
            cam_meta
        )

        runtime = time.time() - t0

        return depth_map, validity_mask, metadata, runtime

    def run_segmentation(
        self,
        image: np.ndarray,
        bbox: Tuple[int, int, int, int]
    ):
        t0 = time.time()

        mask, score, metadata = self.seg_model.segment_box(
            image,
            bbox
        )

        runtime = time.time() - t0

        return mask, score, metadata, runtime

    def run_full(
        self,
        image: np.ndarray,
        bbox: Tuple[int, int, int, int],
        intrinsics: Optional[CameraIntrinsics],
        output_dir: str
    ):
        report = {
            "image_shape": image.shape,
            "bbox": bbox,
            "intrinsics_provided": intrinsics is not None,
            "depth_model": self.depth_model.model_name
        }

        # 1. Segmentation
        mask, score, seg_meta, seg_time = self.run_segmentation(
            image,
            bbox
        )

        report["segmentation"] = {
            "score": score,
            "metadata": seg_meta,
            "runtime": seg_time
        }

        # 2. Depth estimation
        depth_map, valid_mask, depth_meta, depth_time = self.run_depth(
            image,
            intrinsics
        )

        report["depth"] = {
            "metadata": depth_meta,
            "runtime": depth_time
        }

        # 3. Depth statistics
        stats = get_depth_statistics(depth_map, mask)
        report["depth_statistics"] = stats

        # 4. Dimension estimation and point cloud
        if intrinsics is not None and depth_meta.get("is_metric", False):
            dims = estimate_dimensions(
                depth_map,
                mask,
                intrinsics,
                is_metric=True
            )

            report["dimensions"] = dims

            valid_object_mask = mask.astype(bool) & valid_mask.astype(bool)

            v, u = np.where(valid_object_mask)
            z = depth_map[valid_object_mask]

            x, y, z = pixel_to_3d(
                u,
                v,
                z,
                intrinsics
            )

            rgb = image[valid_object_mask]

            os.makedirs(output_dir, exist_ok=True)

            save_pointcloud(
                os.path.join(output_dir, "pointcloud.ply"),
                x,
                y,
                z,
                rgb
            )

        # 5. Reliability assessment
        reliability = "USABLE"

        if stats["valid_fraction"] < 0.5:
            reliability = "LOW_RELIABILITY"

        if not report.get("dimensions", {}).get("valid", False):
            reliability = (
                "NOT_VALIDATED"
                if intrinsics is not None
                else "UNAVAILABLE"
            )

        report["reliability"] = reliability

        # 6. Save outputs
        save_outputs(
            output_dir,
            image,
            depth_map,
            mask,
            report
        )

        return report
