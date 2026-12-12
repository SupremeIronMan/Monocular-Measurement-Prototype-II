
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F


METRIC3D_ROOT = Path(__file__).resolve().parents[3] / "models" / "Metric3D"

if str(METRIC3D_ROOT) not in sys.path:
    sys.path.insert(0, str(METRIC3D_ROOT))


class Metric3DAdapter:
    def __init__(self, variant="vit_small", device="auto", model_name=None):
        if model_name is not None:
            variant = model_name

        normalized_variant = str(variant).lower().replace("-", "_")

        if normalized_variant not in ("vit_small", "metric3d_vit_small"):
            raise ValueError(
                "This adapter currently supports only Metric3D ViT-Small. "
                f"Received variant: {variant}"
            )

        self.model_name = "Metric3D-ViT-Small"
        self.device = self._resolve_device(device)

        from hubconf import metric3d_vit_small

        self.model = metric3d_vit_small(pretrain=True)
        self.model.to(self.device)
        self.model.eval()

        self.input_size = (616, 1064)

        self.mean = torch.tensor(
            [123.675, 116.28, 103.53],
            dtype=torch.float32
        )[:, None, None]

        self.std = torch.tensor(
            [58.395, 57.12, 57.375],
            dtype=torch.float32
        )[:, None, None]

    @staticmethod
    def _resolve_device(device):
        if device is None or str(device).lower() == "auto":
            return torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )

        resolved = torch.device(device)

        if resolved.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested, but CUDA is unavailable "
                "in this PyTorch installation."
            )

        return resolved

    def load(self, device=None):
        if device is not None:
            self.device = self._resolve_device(device)

        self.model.to(self.device)
        self.model.eval()

        return self

    @torch.inference_mode()
    def predict_depth(self, image_rgb, camera_metadata=None):
        if image_rgb is None:
            raise ValueError("Input image is None")

        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError("Expected an HxWx3 RGB image")

        if image_rgb.shape[0] == 0 or image_rgb.shape[1] == 0:
            raise ValueError("Input image has zero width or height")

        image_rgb = np.ascontiguousarray(
            image_rgb.astype(np.uint8)
        )

        original_h, original_w = image_rgb.shape[:2]
        input_h, input_w = self.input_size

        scale = min(
            input_h / original_h,
            input_w / original_w
        )

        resized_w = max(1, int(original_w * scale))
        resized_h = max(1, int(original_h * scale))

        resized = cv2.resize(
            image_rgb,
            (resized_w, resized_h),
            interpolation=cv2.INTER_LINEAR
        )

        pad_h = input_h - resized_h
        pad_w = input_w - resized_w

        top = pad_h // 2
        bottom = pad_h - top
        left = pad_w // 2
        right = pad_w - left

        padded = cv2.copyMakeBorder(
            resized,
            top,
            bottom,
            left,
            right,
            cv2.BORDER_CONSTANT,
            value=(123.675, 116.28, 103.53)
        )

        tensor = torch.from_numpy(
            padded.transpose(2, 0, 1).copy()
        ).float()

        tensor = (tensor - self.mean) / self.std
        tensor = tensor.unsqueeze(0).to(self.device)

        prediction, confidence, output = self.model.inference(
            {"input": tensor}
        )

        prediction = prediction.squeeze()

        if prediction.ndim != 2:
            raise RuntimeError(
                "Unexpected Metric3D prediction shape: "
                f"{tuple(prediction.shape)}"
            )

        prediction = prediction[
            top:input_h - bottom if bottom else input_h,
            left:input_w - right if right else input_w
        ]

        prediction = F.interpolate(
            prediction[None, None],
            size=(original_h, original_w),
            mode="bilinear",
            align_corners=True
        )[0, 0]

        focal_px = None

        if isinstance(camera_metadata, dict):
            focal_px = camera_metadata.get("fx")

            if focal_px is None:
                focal_px = camera_metadata.get("focal_length_px")

        metric_scale_applied = False

        if focal_px is not None:
            focal_px = float(focal_px)

            if np.isfinite(focal_px) and focal_px > 0:
                prediction = prediction * (focal_px / 1000.0)
                metric_scale_applied = True

        depth = prediction.cpu().numpy().astype(np.float32)

        valid = np.isfinite(depth) & (depth > 0)

        if valid.mean() < 0.10:
            raise RuntimeError(
                "Metric3D produced an invalid depth map: "
                f"only {valid.mean():.1%} pixels are positive. "
                "Refusing to silently convert the prediction to zeros."
            )

        depth[~np.isfinite(depth)] = 0
        depth = np.clip(depth, 0, 300)

        metadata = {
            "model": "Metric3D",
            "variant": self.model_name,
            "device": str(self.device),
            "valid_pixel_ratio": float(valid.mean()),
            "depth_min": float(depth[valid].min()) if valid.any() else None,
            "depth_max": float(depth[valid].max()) if valid.any() else None,
            "depth_mean": float(depth[valid].mean()) if valid.any() else None,
            "is_metric": metric_scale_applied,
            "metric_scale_applied": metric_scale_applied,
            "focal_length_px": focal_px if metric_scale_applied else None
        }

        return depth, valid.astype(np.uint8), metadata

    def predict(self, image_rgb, camera_metadata=None):
        return self.predict_depth(image_rgb, camera_metadata)

    def __call__(self, image_rgb, camera_metadata=None):
        return self.predict_depth(image_rgb, camera_metadata)
