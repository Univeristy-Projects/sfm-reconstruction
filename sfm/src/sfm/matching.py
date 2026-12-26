"""Descriptor matching with ratio test and mutual cross-check.

The matching is implemented directly with NumPy so the project does not rely
on OpenCV's matcher classes. SIFT descriptors are compared by Euclidean
distance; ORB descriptors are compared by Hamming distance.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# Number of set bits for every possible byte value, used for fast Hamming
# distance computation on packed ORB descriptors.
_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def l2_distance_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise Euclidean distances between rows of ``a`` and ``b``."""
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    n1, n2 = a.shape[0], b.shape[0]
    out = np.empty((n1, n2), dtype=np.float32)
    b_sq = np.einsum("ij,ij->i", b, b)
    chunk = 512
    for start in range(0, n1, chunk):
        end = min(n1, start + chunk)
        aa = a[start:end]
        a_sq = np.einsum("ij,ij->i", aa, aa)
        # ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b
        sq = a_sq[:, None] + b_sq[None, :] - 2.0 * (aa @ b.T)
        np.maximum(sq, 0.0, out=sq)
        out[start:end] = np.sqrt(sq)
    return out


def hamming_distance_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise Hamming distances between packed uint8 bit descriptors."""
    a = np.asarray(a, dtype=np.uint8)
    b = np.asarray(b, dtype=np.uint8)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError("ORB descriptors must be 2D arrays with equal width")
    n1, nbytes = a.shape
    n2 = b.shape[0]
    out = np.zeros((n1, n2), dtype=np.uint16)
    chunk = 128
    for start in range(0, n1, chunk):
        end = min(n1, start + chunk)
        block = out[start:end]
        aa = a[start:end]
        for k in range(nbytes):
            # XOR each byte column and look up how many bits differ.
            block += _POPCOUNT[aa[:, k][:, None] ^ b[:, k][None, :]]
    return out


def match_descriptors(
    desc1: np.ndarray,
    desc2: np.ndarray,
    ratio: float = 0.75,
    cross_check: bool = True,
    metric: str | None = None,
) -> np.ndarray:
    """Match two descriptor sets with Lowe's ratio test and cross-check.

    Parameters
    ----------
    desc1, desc2 : arrays (N1, D) and (N2, D).
    ratio : maximum allowed ``d_best / d_second_best``.
    cross_check : if True keep a pair only when each descriptor is the other's
        nearest neighbour (mutual nearest neighbour).
    metric : ``"l2"`` or ``"hamming"``. Inferred from dtype when omitted
        (float -> l2, uint8 -> hamming).

    Returns
    -------
    matches : (M, 2) int64 array of ``(index_in_1, index_in_2)`` pairs.
    """
    if desc1 is None or desc2 is None or len(desc1) == 0 or len(desc2) == 0:
        return np.zeros((0, 2), dtype=np.int64)
    if len(desc2) < 2:
        # Ratio test is undefined with fewer than two candidate descriptors.
        return np.zeros((0, 2), dtype=np.int64)
    if metric is None:
        metric = "hamming" if desc1.dtype == np.uint8 else "l2"
    if metric == "l2":
        D = l2_distance_matrix(desc1, desc2)
    elif metric == "hamming":
        D = hamming_distance_matrix(desc1, desc2).astype(np.float32)
    else:
        raise ValueError(f"Unknown descriptor metric: {metric}")

    n1 = D.shape[0]
    # Find the two closest descriptors in desc2 for every query in desc1.
    part_idx = np.argpartition(D, kth=1, axis=1)[:, :2]
    part_dist = np.take_along_axis(D, part_idx, axis=1)
    order = np.argsort(part_dist, axis=1)
    best_idx = part_idx[np.arange(n1), order[:, 0]]
    d_best = part_dist[np.arange(n1), order[:, 0]]
    d_second = part_dist[np.arange(n1), order[:, 1]]

    # Lowe's ratio test: ambiguous matches have d_best close to d_second.
    keep = d_best <= float(ratio) * d_second
    # Guard against a degenerate 0/0 case (duplicate identical descriptors).
    keep &= d_second > 0.0

    if cross_check:
        nearest_in_2 = np.argmin(D, axis=0)
        keep &= nearest_in_2[best_idx] == np.arange(n1)

    rows = np.nonzero(keep)[0]
    return np.stack([rows, best_idx[rows]], axis=1).astype(np.int64)


def match_image_pairs(
    descriptors: list[np.ndarray],
    cfg: Dict[str, Any],
) -> Tuple[Dict[Tuple[int, int], np.ndarray], Dict[str, float]]:
    """Compute pairwise matches between nearby images.

    By default each image ``i`` is matched against the next ``window`` images
    ``i+1 ... i+window``. ``matching.exhaustive: true`` matches every pair.
    Returns a dict ``{(i, j): matches (M,2)}`` with ``i < j`` and timing info.
    """
    matching_cfg = cfg.get("matching", {})
    ratio = float(matching_cfg.get("ratio", 0.75))
    cross_check = bool(matching_cfg.get("cross_check", True))
    window = int(matching_cfg.get("window", 3))
    exhaustive = bool(matching_cfg.get("exhaustive", False))
    detector = str(cfg.get("features", {}).get("detector", "sift")).lower()
    metric = "hamming" if detector == "orb" else "l2"
    n = len(descriptors)

    pairs: Dict[Tuple[int, int], np.ndarray] = {}
    t0 = time.perf_counter()
    total_matches = 0
    used_pairs = 0
    for i in range(n):
        js = range(i + 1, n) if exhaustive else range(i + 1, min(n, i + window + 1))
        for j in js:
            m = match_descriptors(
                descriptors[i], descriptors[j], ratio=ratio,
                cross_check=cross_check, metric=metric,
            )
            pairs[(i, j)] = m
            total_matches += len(m)
            used_pairs += 1
    elapsed = time.perf_counter() - t0
    logger.info(
        "Matched %d image pairs: total=%d, mean=%.1f matches/pair (%.2fs)",
        used_pairs, total_matches,
        total_matches / used_pairs if used_pairs else 0.0, elapsed,
    )
    return pairs, {"matching_seconds": float(elapsed), "matched_pairs": used_pairs}
