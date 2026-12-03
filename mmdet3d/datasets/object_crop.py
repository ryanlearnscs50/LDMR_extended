"""NumPy-only oriented object crop shared by legacy and modern adapters."""
import numpy as np


def extract_object_points(scene_points: np.ndarray,
                          bbox: np.ndarray,
                          debug_info: str = 'unknown',
                          crop_margin: float = 0.0,
                          crop_tolerance: float = 1e-6) -> np.ndarray:
    """Crop an oriented box and return points in its local box frame.

    Boxes are ``[cx, cy, cz, dx, dy, dz, yaw]`` with a gravity centre.
    Returned XYZ values are centred on the box and aligned with its axes.
    """
    del debug_info
    points = np.asarray(scene_points)
    box = np.asarray(bbox, dtype=np.float32).reshape(-1)
    if points.ndim != 2:
        raise ValueError(f'scene_points must be 2D, got {points.shape}.')
    if box.size < 6:
        raise ValueError(f'bbox must have at least 6 values, got {box.size}.')
    if points.shape[0] == 0:
        return np.empty((0, points.shape[1]), dtype=points.dtype)
    if not np.all(np.isfinite(box[:6])) or np.any(box[3:6] <= 0):
        return np.empty((0, points.shape[1]), dtype=points.dtype)

    # Evaluate crop membership in double precision, as TR3D_OBJ does.
    # Rounding the translated coordinates first can move boundary points
    # across even an explicitly matched geometric tolerance.
    local_xyz = points[:, :3].astype(np.float64) - box[:3].astype(np.float64)
    yaw = float(box[6]) if box.size >= 7 else 0.0
    if abs(yaw) > 1e-7:
        c, s = np.cos(yaw), np.sin(yaw)
        # Row-vector rotation by -yaw: world coordinates -> box axes.
        local_xyz = local_xyz @ np.array(
            [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float32)
    half = box[3:6].astype(np.float64) * (0.5 + float(crop_margin))
    mask = np.all(np.abs(local_xyz) <= half + crop_tolerance, axis=1)
    cropped = points[mask].copy()
    cropped[:, :3] = local_xyz[mask]
    return cropped
