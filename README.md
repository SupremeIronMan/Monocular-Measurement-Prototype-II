# Smartphone-Based Monocular Object Distance and Dimension Estimation

This is a research prototype for estimating object dimensions and depth using a single RGB smartphone image. 

It leverages **Metric3D** (v2) for metric depth estimation and **MobileSAM** for lightweight, promptable object segmentation.

## Architecture

- **Depth Model**: Metric3D (ViT-Small) for robust zero-shot metric depth estimation.
- **Segmentation Model**: MobileSAM (ViT-Tiny) for fast object masking via bounding box prompts.
- **Geometry**: Back-projection from pixel coordinates to 3D camera coordinates using provided or inferred camera intrinsics.

## Installation (Windows)

1. Create a virtual environment and activate it:
   ```powershell
   python -m venv venv
   .\venv\Scripts\activate
   ```

2. Install the package and dependencies:
   ```powershell
   pip install --upgrade pip
   pip install -e .[dev,models]
   pip install mmengine xformers
   ```

3. Clone required models and install them:
   ```powershell
   # MobileSAM
   git clone https://github.com/ChaoningZhang/MobileSAM models/MobileSAM
   pip install -e models/MobileSAM

   # Metric3D
   git clone https://github.com/YvanYin/Metric3D models/Metric3D
   ```

4. Download model weights:
   ```powershell
   Invoke-WebRequest -Uri "https://github.com/ChaoningZhang/MobileSAM/raw/master/weights/mobile_sam.pt" -OutFile "models/MobileSAM/weights/mobile_sam.pt"
   ```
   *(Metric3D weights will be downloaded automatically by torch.hub upon first use)*

## CLI Usage

### Check Environment
```powershell
python -m monocular.cli doctor
```

### Full Pipeline (Depth + Segmentation + Dimensions)
```powershell
# With an explicit bounding box
python -m monocular.cli run --image datasets/images/box.jpg --bbox 100 80 400 450 --device cpu --output outputs/box

# Interactive bounding box selection
python -m monocular.cli run --image datasets/images/box.jpg --interactive --device auto --output outputs/box
```

### Depth Only
```powershell
python -m monocular.cli depth --image datasets/images/box.jpg --device auto --output outputs/depth_only
```

### Segmentation Only
```powershell
python -m monocular.cli segment --image datasets/images/box.jpg --bbox 100 80 400 450 --device auto --output outputs/seg_only
```

## Output Artifacts

The pipeline generates an output directory containing:
- `input.jpg`: A copy of the input image.
- `depth_raw.npy`: Raw numpy array of the depth map (in meters if metric scale).
- `depth_visualization.png`: Colormap visualization of the depth map.
- `segmentation_mask.png`: Binary mask of the selected object.
- `segmentation_overlay.jpg`: Object mask overlaid on the original image.
- `pointcloud.ply`: 3D point cloud of the masked object.
- `report.json`: Comprehensive measurement report including valid depth fractions, estimated object dimensions (width, height, depth in meters), model confidence, and reliability status.
