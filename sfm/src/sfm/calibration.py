"""Chessboard camera calibration and calibration file I/O."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .io import load_image

logger = logging.getLogger(__name__)


def save_calibration(
    path: str | Path,
    K: np.ndarray,
    dist: Optional[np.ndarray] = None,
    image_size: Optional[Tuple[int, int]] = None,
    rms: Optional[float] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """Save intrinsics and distortion coefficients as JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if dist is None:
        dist = np.zeros(5, dtype=np.float64)
    payload: Dict[str, Any] = {
        "K": np.asarray(K, dtype=np.float64).reshape(3, 3).tolist(),
        "distortion": np.asarray(dist, dtype=np.float64).ravel().tolist(),
        "image_size": list(image_size) if image_size is not None else None,
        "rms_reprojection_error": None if rms is None else float(rms),
    }
    if metadata:
        payload["metadata"] = metadata
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def load_calibration(path: str | Path) -> Dict[str, Any]:
    """Load a calibration JSON (or NPZ) file.

    Returns a dict with keys ``K`` (3x3 float64), ``distortion`` (1d float64),
    ``image_size`` and ``rms_reprojection_error``.
    """
    path = Path(path)
    if path.suffix.lower() == ".npz":
        data = np.load(path, allow_pickle=False)
        K = np.asarray(data["K"], dtype=np.float64)
        dist = np.asarray(data["distortion"], dtype=np.float64).ravel()
        return {
            "K": K,
            "distortion": dist,
            "image_size": None,
            "rms_reprojection_error": None,
        }
    if path.suffix.lower() == ".par" or path.name.lower().endswith("_par.txt"):
        from .metrics import load_middlebury_par

        par = load_middlebury_par(path)
        first = next(iter(par.values()))
        return {
            "K": first["K"].copy(),
            "distortion": np.zeros(5, dtype=np.float64),
            "image_size": None,
            "rms_reprojection_error": None,
        }
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    return {
        "K": np.asarray(payload["K"], dtype=np.float64).reshape(3, 3),
        "distortion": np.asarray(payload.get("distortion", np.zeros(5)), dtype=np.float64).ravel(),
        "image_size": tuple(payload["image_size"]) if payload.get("image_size") else None,
        "rms_reprojection_error": payload.get("rms_reprojection_error"),
    }


def calibrate_chessboard(
    image_paths: Sequence[str | Path],
    pattern_size: Tuple[int, int] = (9, 6),
    square_size: float = 1.0,
    save_debug_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Calibrate a single camera from chessboard images.

    ``pattern_size`` is the number of *inner* corners as (columns, rows).
    ``square_size`` sets the metric scale of the board (any unit).
    Uses OpenCV's chessboard detector and Zhang's calibration method.
    """
    pattern_size = (int(pattern_size[0]), int(pattern_size[1]))
    objp = np.zeros((pattern_size[0] * pattern_size[1], 3), np.float32)
    grid = np.mgrid[0:pattern_size[0], 0:pattern_size[1]].T.reshape(-1, 2)
    objp[:, :2] = grid.astype(np.float32) * float(square_size)

    object_points: List[np.ndarray] = []
    image_points: List[np.ndarray] = []
    used_names: List[str] = []
    image_size: Optional[Tuple[int, int]] = None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-4)

    debug_dir = Path(save_debug_dir) if save_debug_dir is not None else None
    if debug_dir is not None:
        debug_dir.mkdir(parents=True, exist_ok=True)

    for path in image_paths:
        path = Path(path)
        rgb = load_image(path)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        h, w = gray.shape[:2]
        if image_size is None:
            image_size = (w, h)
        elif image_size != (w, h):
            logger.warning("Skipping %s: inconsistent image size %s vs %s", path.name, (w, h), image_size)
            continue
        flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
        found, corners = cv2.findChessboardCorners(gray, pattern_size, flags)
        if not found:
            logger.warning("Chessboard not found in %s", path.name)
            continue
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        object_points.append(objp.copy())
        image_points.append(corners.astype(np.float32))
        used_names.append(path.name)
        if debug_dir is not None:
            vis = cv2.drawChessboardCorners(rgb.copy(), pattern_size, corners, found)
            cv2.imwrite(str(debug_dir / f"corners_{path.stem}.png"), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))

    if len(image_points) < 3:
        raise RuntimeError(
            f"Need at least 3 valid chessboard images, found {len(image_points)}"
        )
    assert image_size is not None
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        object_points, image_points, image_size, None, None
    )
    per_image_errors: List[float] = []
    for i in range(len(object_points)):
        projected, _ = cv2.projectPoints(
            object_points[i], rvecs[i], tvecs[i], K, dist
        )
        err = np.linalg.norm(
            projected.reshape(-1, 2) - image_points[i].reshape(-1, 2), axis=1
        ).mean()
        per_image_errors.append(float(err))
    logger.info(
        "Calibrated from %d images: rms=%.4f px, K=\n%s\ndist=%s",
        len(image_points), rms, K, dist.ravel(),
    )
    return {
        "K": np.asarray(K, dtype=np.float64),
        "distortion": np.asarray(dist, dtype=np.float64).ravel(),
        "rms_reprojection_error": float(rms),
        "image_size": image_size,
        "used_images": used_names,
        "per_image_mean_errors": per_image_errors,
        "pattern_size": list(pattern_size),
        "square_size": float(square_size),
    }
