"""Feature detection and description (SIFT or ORB via OpenCV)."""

from __future__ import annotations

import logging
from typing import Any, Dict, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def _to_gray(image: np.ndarray) -> np.ndarray:
    """Convert RGB uint8 to grayscale uint8."""
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def detect_features(
    image: np.ndarray, cfg: Dict[str, Any]
) -> Tuple[np.ndarray, np.ndarray]:
    """Detect keypoints and compute descriptors with SIFT or ORB.

    Returns
    -------
    keypoints : (N, 2) float64 array of pixel locations ``(u, v)``.
    descriptors : (N, D) array. SIFT descriptors are float32 with D=128 and
        are compared with L2 distance; ORB descriptors are uint8 bit strings
        (D=32 bytes) compared with Hamming distance.
    """
    feat_cfg = cfg.get("features", {})
    detector_name = str(feat_cfg.get("detector", "sift")).lower()
    max_features = int(feat_cfg.get("max_features", 2000))
    gray = _to_gray(image)

    if detector_name == "sift":
        detector = cv2.SIFT_create(
            nfeatures=max_features,
            nOctaveLayers=3,
            contrastThreshold=float(feat_cfg.get("sift_contrast_threshold", 0.04)),
            edgeThreshold=float(feat_cfg.get("sift_edge_threshold", 10.0)),
            sigma=float(feat_cfg.get("sift_sigma", 1.6)),
        )
    elif detector_name == "orb":
        detector = cv2.ORB_create(
            nfeatures=max_features,
            scaleFactor=float(feat_cfg.get("orb_scale_factor", 1.2)),
            nlevels=int(feat_cfg.get("orb_nlevels", 8)),
            edgeThreshold=int(feat_cfg.get("orb_edge_threshold", 31)),
            fastThreshold=int(feat_cfg.get("orb_fast_threshold", 20)),
        )
    else:
        raise ValueError(f"Unsupported feature detector: {detector_name}")

    keypoints, descriptors = detector.detectAndCompute(gray, None)
    if not keypoints or descriptors is None:
        return np.zeros((0, 2), dtype=np.float64), np.zeros(
            (0, 128 if detector_name == "sift" else 32),
            dtype=np.float32 if detector_name == "sift" else np.uint8,
        )
    pts = np.array([kp.pt for kp in keypoints], dtype=np.float64)
    if detector_name == "sift":
        descriptors = np.asarray(descriptors, dtype=np.float32)
    else:
        descriptors = np.asarray(descriptors, dtype=np.uint8)
    return pts, descriptors


def detect_all_features(
    images: SequenceImage, cfg: Dict[str, Any]
) -> Tuple[list[np.ndarray], list[np.ndarray]]:
    """Run :func:`detect_features` for a list of images.

    Also logs per-image feature counts, which helps explain low registration in
    weak-texture or blurry datasets.
    """
    all_kp: list[np.ndarray] = []
    all_desc: list[np.ndarray] = []
    for i, img in enumerate(images):
        kp, desc = detect_features(img, cfg)
        all_kp.append(kp)
        all_desc.append(desc)
        logger.debug("Image %d: %d features", i, len(kp))
    counts = [len(k) for k in all_kp]
    if counts:
        logger.info(
            "Detected features: total=%d, min=%d, median=%.0f, max=%d",
            sum(counts), min(counts), float(np.median(counts)), max(counts),
        )
    return all_kp, all_desc


# Type alias kept simple to avoid importing typing overloads across modules.
SequenceImage = list[np.ndarray] | tuple[np.ndarray, ...]
