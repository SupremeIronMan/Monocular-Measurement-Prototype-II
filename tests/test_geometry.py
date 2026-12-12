import pytest
import numpy as np
from monocular.geometry.camera import CameraIntrinsics, pixel_to_3d
from monocular.geometry.dimensions import estimate_dimensions
from monocular.vision.mask_processing import get_depth_statistics

def test_camera_intrinsics():
    intrinsics = CameraIntrinsics(fx=1000.0, fy=1000.0, cx=500.0, cy=500.0)
    mat = intrinsics.get_matrix()
    assert mat.shape == (3, 3)
    assert mat[0, 0] == 1000.0
    assert mat[0, 2] == 500.0

def test_pixel_to_3d():
    intrinsics = CameraIntrinsics(fx=1000.0, fy=1000.0, cx=500.0, cy=500.0)
    u = np.array([500.0, 1500.0])
    v = np.array([500.0, 500.0])
    z = np.array([2.0, 2.0])
    
    x, y, z_out = pixel_to_3d(u, v, z, intrinsics)
    assert np.allclose(x, [0.0, 2.0])
    assert np.allclose(y, [0.0, 0.0])
    assert np.allclose(z_out, [2.0, 2.0])

def test_depth_statistics():
    depth_map = np.ones((100, 100)) * 2.0
    depth_map[0:50, :] = 0.0 # invalid
    mask = np.zeros((100, 100), dtype=bool)
    mask[25:75, 25:75] = True
    
    stats = get_depth_statistics(depth_map, mask)
    assert stats["median"] == 2.0
    assert stats["spread"] == 0.0
    assert stats["valid_fraction"] == 0.5

def test_estimate_dimensions_invalid():
    depth_map = np.ones((10, 10))
    mask = np.ones((10, 10), dtype=bool)
    intrinsics = CameraIntrinsics(fx=100, fy=100, cx=5, cy=5)
    
    res = estimate_dimensions(depth_map, mask, intrinsics, is_metric=False)
    assert res["valid"] == False
    assert "error" in res

def test_estimate_dimensions_valid():
    depth_map = np.ones((100, 100)) * 10.0 # 10 meters away
    mask = np.zeros((100, 100), dtype=bool)
    mask[40:60, 40:60] = True # 20x20 pixels
    
    intrinsics = CameraIntrinsics(fx=1000.0, fy=1000.0, cx=50.0, cy=50.0)
    res = estimate_dimensions(depth_map, mask, intrinsics, is_metric=True)
    
    assert res["valid"] == True
    # At 10m with fx=1000, 1 pixel = 10/1000 = 0.01m.
    # 20 pixels = 0.2m approximately. (max - min)
    # The max pixel is 59, min is 40 -> 19 pixels difference -> 0.19m
    assert np.isclose(res["width_m"], 0.19)
    assert np.isclose(res["height_m"], 0.19)
    assert res["depth_m"] == 0.0
