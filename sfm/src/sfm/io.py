"""Image and video I/O, basic filtering, resizing and undistortion."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def natural_sort_key(path: str | Path) -> List[Any]:
    """Sort key that orders ``img2`` before ``img10``."""
    parts = re.split(r"(\d+)", Path(path).name.lower())
    return [int(p) if p.isdigit() else p for p in parts]


def list_image_paths(directory: str | Path) -> List[Path]:
    """Return sorted image files in a directory (natural filename order)."""
    directory = Path(directory)
    paths = [
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    return sorted(paths, key=natural_sort_key)


def load_image(path: str | Path) -> np.ndarray:
    """Load an image as uint8 RGB.

    OpenCV reads BGR; we convert to RGB so the rest of the project uses a
    single convention (and Matplotlib colors match).
    """
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def resize_max_side(
    image: np.ndarray, max_side: int
) -> Tuple[np.ndarray, float]:
    """Resize an image so its longest side is at most ``max_side``.

    Returns the resized image and the scale factor ``s = new / old``. Intrinsic
    matrices must be scaled as ``K[0, :] *= s`` and ``K[1, :] *= s``.
    """
    if max_side is None or max_side <= 0:
        return image.copy(), 1.0
    h, w = image.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return image.copy(), 1.0
    scale = float(max_side) / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, scale


def scale_intrinsics(K: np.ndarray, scale: float) -> np.ndarray:
    """Scale an intrinsic matrix after resizing an image by ``scale``."""
    K_scaled = np.array(K, dtype=np.float64, copy=True)
    K_scaled[0, :] *= scale
    K_scaled[1, :] *= scale
    return K_scaled


def variance_of_laplacian(image: np.ndarray) -> float:
    """Sharpness score: variance of the Laplacian of the grayscale image.

    Blurry images have low high-frequency content and therefore a small
    variance. This is the standard fast blur detector used for frame filtering.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return float(lap.var())


def frame_motion_score(
    prev_gray: np.ndarray, gray: np.ndarray, work_width: int = 160
) -> float:
    """Mean absolute grayscale difference after downsampling to ``work_width``.

    A small score means the new frame is almost identical to the last kept
    frame (static camera / repeated frame), so it adds no parallax or new
    information.
    """
    def _small(g: np.ndarray) -> np.ndarray:
        h, w = g.shape[:2]
        scale = min(1.0, float(work_width) / max(1, w))
        if scale < 1.0:
            g = cv2.resize(
                g,
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        return g.astype(np.float32)

    a, b = _small(prev_gray), _small(gray)
    if a.shape != b.shape:
        b = cv2.resize(b, (a.shape[1], a.shape[0]))
    return float(np.mean(np.abs(a - b)))


def extract_video_frames(
    video_path: str | Path,
    output_dir: str | Path,
    frame_step: int = 5,
    blur_threshold: float = 30.0,
    motion_threshold: float = 0.8,
    max_side: int = 640,
) -> List[Path]:
    """Decode a video, sample frames and filter blurry / static frames.

    Steps:
      1. Read every ``frame_step``-th frame.
      2. Resize so the longest side is at most ``max_side``.
      3. Reject frames whose Laplacian variance is below ``blur_threshold``.
      4. Reject frames whose mean absolute difference from the last kept
         grayscale frame is below ``motion_threshold``.

    Kept frames are written as PNG files to ``output_dir`` and their sorted
    paths are returned.
    """
    video_path = Path(video_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    kept: List[Path] = []
    last_gray: Optional[np.ndarray] = None
    frame_idx = -1
    kept_idx = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frame_idx += 1
        if frame_idx % max(1, int(frame_step)) != 0:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb, _ = resize_max_side(rgb, max_side)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        sharpness = variance_of_laplacian(gray)
        if sharpness < blur_threshold:
            logger.info("Frame %d rejected: blurry (var_lap=%.1f)", frame_idx, sharpness)
            continue
        if last_gray is not None:
            motion = frame_motion_score(last_gray, gray)
            if motion < motion_threshold:
                logger.info("Frame %d rejected: little motion (score=%.2f)", frame_idx, motion)
                continue
        out_path = output_dir / f"frame_{kept_idx:04d}.png"
        cv2.imwrite(str(out_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        kept.append(out_path)
        kept_idx += 1
        last_gray = gray
    cap.release()
    logger.info("Extracted %d frames from %s", len(kept), video_path)
    return sorted(kept, key=natural_sort_key)


def collect_input_paths(
    source: str | Path,
    cfg: Dict[str, Any],
    frame_output_dir: Optional[str | Path] = None,
) -> List[Path]:
    """Turn a directory, a video file or a list of images into image paths."""
    source = Path(source)
    if isinstance(source, (list, tuple)):
        return [Path(p) for p in source]
    if source.is_dir():
        paths = list_image_paths(source)
        if not paths:
            raise FileNotFoundError(f"No images found in {source}")
        return paths
    if source.suffix.lower() in IMAGE_EXTENSIONS:
        return [source]
    # Otherwise treat it as a video.
    data_cfg = cfg.get("data", {})
    if frame_output_dir is None:
        frame_output_dir = source.parent / f"{source.stem}_frames"
    return extract_video_frames(
        source,
        frame_output_dir,
        frame_step=int(data_cfg.get("frame_step", 5)),
        blur_threshold=float(data_cfg.get("blur_threshold", 30.0)),
        motion_threshold=float(data_cfg.get("motion_threshold", 0.8)),
        max_side=int(data_cfg.get("max_side", 640)),
    )


def undistort_image(
    image: np.ndarray, K: np.ndarray, dist: Optional[np.ndarray]
) -> np.ndarray:
    """Remove lens distortion with OpenCV using the calibrated K and dist.

    The returned image is a pinhole image with the same size and same K (zero
    distortion). If ``dist`` is None or all zeros, the image is unchanged.
    """
    if dist is None or np.allclose(dist, 0.0):
        return image.copy()
    return cv2.undistort(image, np.asarray(K, dtype=np.float64), np.asarray(dist, dtype=np.float64))


def approximate_intrinsics(
    width: int, height: int, cfg: Dict[str, Any]
) -> np.ndarray:
    """Build an approximate pinhole K when no calibration is available.

    Uses ``data.focal_length`` if given, otherwise
    ``focal_length_factor * max(width, height)``, principal point at image
    centre, zero skew. A warning is logged because reconstruction accuracy will
    be limited by the unknown focal length.
    """
    data_cfg = cfg.get("data", {})
    focal = data_cfg.get("focal_length")
    if focal is None:
        factor = float(data_cfg.get("focal_length_factor", 1.2))
        focal = factor * max(width, height)
    logger.warning(
        "No calibration file supplied: using approximate intrinsics "
        "f=%.2f px, cx=%.1f, cy=%.1f (zero distortion).",
        float(focal), width / 2.0, height / 2.0,
    )
    return np.array(
        [
            [float(focal), 0.0, width / 2.0],
            [0.0, float(focal), height / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def load_and_prepare_images(
    paths: Sequence[str | Path],
    cfg: Dict[str, Any],
    K: np.ndarray,
    dist: Optional[np.ndarray],
) -> Tuple[List[np.ndarray], List[str], np.ndarray]:
    """Load, resize and optionally undistort all images.

    Returns (images_rgb, names, K_scaled) where ``K_scaled`` matches the
    resized/undistorted images. All input images are expected to share the same
    resolution; if they do not, the first scaled K is still used but a warning
    is logged.
    """
    max_side = int(cfg.get("data", {}).get("max_side", 640))
    do_undistort = bool(cfg.get("data", {}).get("undistort", True))
    images: List[np.ndarray] = []
    names: List[str] = []
    K_scaled: Optional[np.ndarray] = None
    ref_shape: Optional[Tuple[int, int]] = None
    for p in paths:
        p = Path(p)
        img = load_image(p)
        img, scale = resize_max_side(img, max_side)
        if K_scaled is None:
            K_scaled = scale_intrinsics(K, scale)
        elif abs(scale - 1.0) > 1e-9 and ref_shape is not None and img.shape[:2] == ref_shape:
            # If the first image was already <= max_side it had scale 1; any
            # other shape means heterogeneous input. Keep first K and warn.
            pass
        if ref_shape is None:
            ref_shape = img.shape[:2]
        elif img.shape[:2] != ref_shape:
            logger.warning("Image %s has different size %s vs %s", p.name, img.shape[:2], ref_shape)
        if do_undistort:
            img = undistort_image(img, K_scaled, dist)
        images.append(img)
        names.append(p.name)
    if K_scaled is None:
        raise ValueError("No images supplied")
    return images, names, K_scaled


def dataset_metadata(
    images: Sequence[np.ndarray],
    source: str,
    cfg: Dict[str, Any],
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Describe an input sequence for the report (section 7 requirement)."""
    h, w = (images[0].shape[:2] if images else (0, 0))
    meta: Dict[str, Any] = {
        "source": str(source),
        "image_count": len(images),
        "resolution": [int(w), int(h)],
        "motion_type": "unknown",
        "lighting": "unknown",
        "texture": "unknown",
        "detector": cfg.get("features", {}).get("detector"),
    }
    if extra:
        meta.update(extra)
    return meta
