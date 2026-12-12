# Model Integration Guide

This document describes how to integrate alternative depth or segmentation models into the Monocular Measurement Prototype without modifying the core pipeline logic.

## Abstraction Layer

All models must implement their respective abstract base classes defined in `src/monocular/models/base.py`.

### Integrating a New Depth Model

1. Create a new Python file in `src/monocular/models/` (e.g., `newdepth.py`).
2. Subclass `BaseDepthModel`.
3. Implement `load(self, device: str) -> None`:
   - Initialize and load your model weights to the target device.
4. Implement `predict(self, rgb_image: np.ndarray, camera_metadata: Optional[Dict[str, Any]] = None) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]`:
   - **Preprocess**: Format the `rgb_image` (H,W,3 uint8 RGB array) for your model.
   - **Infer**: Run inference.
   - **Postprocess**: Resize the output depth map back to the original image dimensions. Apply metric scaling using `camera_metadata` if your model supports it.
   - **Return**: 
     - `depth_map`: (H,W) float32 numpy array.
     - `validity_mask`: (H,W) boolean numpy array indicating valid pixels.
     - `metadata`: Dict containing at least `"is_metric": bool` and `"unit": str`.

### Integrating a New Segmentation Model

1. Create a new Python file in `src/monocular/models/` (e.g., `newseg.py`).
2. Subclass `BaseSegmentationModel`.
3. Implement `load(self, device: str) -> None`:
   - Load the segmentation model to the target device.
4. Implement `segment_box(self, rgb_image: np.ndarray, box: Tuple[int, int, int, int]) -> Tuple[np.ndarray, float, Dict[str, Any]]`:
   - **Preprocess**: The `box` is provided as `(x1, y1, x2, y2)`.
   - **Infer**: Generate the object mask.
   - **Return**:
     - `mask`: (H,W) boolean numpy array.
     - `score`: float indicating confidence.
     - `metadata`: Dict with any extra info.

### Updating the Pipeline

Once your new adapter is created, update `src/monocular/pipeline.py` to import and instantiate your new class in the `MonocularPipeline.__init__` method, optionally exposing it via CLI arguments.
