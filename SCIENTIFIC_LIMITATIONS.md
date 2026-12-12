# Scientific Limitations

This document outlines the limitations and assumptions embedded in the Monocular Measurement Prototype. When interpreting the estimated object dimensions, users must be aware of the following factors that fundamentally restrict the accuracy of single-image 3D metrology.

## 1. Single-Image Depth Ambiguity & Scale Uncertainty

Monocular depth models like Metric3D predict relative depth based on learned priors (e.g., perspective lines, object sizes, shading). While the model attempts to map these relative depths into a metric scale (e.g., meters), the mapping relies heavily on the training data distribution.

- **Absence of Absolute Scale**: A small object close to the camera can produce the same image as a large object far away. Without external anchors (like known camera height or a reference object of known size), the estimated "metric" scale is an educated guess by the neural network.
- **Intrinsic Parameters Constraint**: To convert metric depth into physical dimensions in world units, the true camera focal length ($f_x$, $f_y$) is required. If the prototype runs with assumed/default intrinsics, the resulting measurements will be proportionally incorrect.

## 2. Camera Calibration Limitations

Smartphones rarely embed their true focal length and sensor size in easily readable, uncompressed formats (EXIF data is often stripped or represents 35mm-equivalent values instead of true physical focal lengths).
- When intrinsics are missing, the pipeline defaults to rough approximations.
- Any error in the assumed focal length propagates linearly into the dimension estimates.

## 3. Perspective and Object Orientation

The prototype computes the physical dimensions of the bounding box projected into the camera's X and Y axes.
- **Camera-Axis Extents vs. True Object Dimensions**: If an object (e.g., a car or a box) is rotated relative to the camera, the prototype measures the extents of its visible projection, not its true length/width.
- **No Orientation Estimation**: Currently, the system does not fit 3D bounding boxes or estimate object pose. Thus, "width" and "height" refer to the span across the camera's sensor plane at the object's estimated depth.

## 4. Occlusion and Boundaries

- MobileSAM segmentation provides a 2D mask. If an object is partially occluded, the prototype only measures the visible portion.
- Depth models often struggle at object boundaries, leading to "bleeding" or "halo" artifacts where foreground objects blend into the background depth. This introduces noise at the edges of the point cloud, potentially skewing the dimension estimates (which rely on the maximum extents of the filtered inliers).

## 5. Model Domain Bias

Pre-trained models like Metric3D and MobileSAM carry biases from their training datasets:
- They perform best in scenarios similar to their training data (e.g., indoor rooms, street scenes).
- They may fail entirely on out-of-domain images, such as microscopic images, drone footage, abstract art, or unusual lighting conditions.

## 6. Reflective and Transparent Surfaces

Depth estimation relies on visible texture and shading. Surfaces like mirrors, glass windows, or highly polished metals will often trick the depth network, yielding completely invalid depth (e.g., estimating the depth of the reflection instead of the surface itself).

## Conclusion

The measurements provided by this prototype should be treated as **estimates with associated uncertainty**. They are suitable for qualitative analysis, filtering, or relative comparisons, but should not replace calibrated stereo cameras, LiDAR, or physical measuring tools for tasks requiring high precision or safety guarantees.
