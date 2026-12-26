"""Two-view geometry: normalized 8-point, essential matrix, decomposition.

Conventions
-----------
* Pixel points have shape (N, 2) in (u, v) order.
* The epipolar constraint is ``x2^T F x1 = 0`` (pixel homogeneous coords).
* The essential matrix is ``E = K^T F K`` and satisfies
  ``x2_cam^T E x1_cam = 0`` with normalized camera homogeneous rays.
* Camera pose maps world to camera: ``x_cam = R X + t``.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .ransac import RansacResult, ransac

logger = logging.getLogger(__name__)


def normalize_points(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Hartley normalization: centroid to origin, mean distance sqrt(2).

    Returns normalized inhomogeneous points (N, 2) and the 3x3 transform T such
    that ``[x_norm; 1] ~ T [x; 1]``.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("points must have shape (N, 2)")
    centroid = pts.mean(axis=0)
    shifted = pts - centroid
    mean_dist = float(np.mean(np.linalg.norm(shifted, axis=1)))
    if mean_dist < 1e-12:
        scale = 1.0
    else:
        scale = np.sqrt(2.0) / mean_dist
    T = np.array(
        [
            [scale, 0.0, -scale * centroid[0]],
            [0.0, scale, -scale * centroid[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    pts_h = np.column_stack([pts, np.ones(len(pts))])
    norm_h = (T @ pts_h.T).T
    return norm_h[:, :2], T


def fundamental_8point(pts1: np.ndarray, pts2: np.ndarray) -> np.ndarray:
    """Estimate the fundamental matrix with the normalized 8-point algorithm.

    Each correspondence contributes one row to ``A``:
    ``[u2 u1, u2 v1, u2, v2 u1, v2 v1, v2, u1, v1, 1]`` with ``x2^T F x1=0``.
    The solution is the right singular vector for the smallest singular value
    of ``A``. We enforce rank 2 by zeroing the smallest singular value of F,
    then denormalize: ``F = T2^T F_norm T1``.
    """
    pts1 = np.asarray(pts1, dtype=np.float64)
    pts2 = np.asarray(pts2, dtype=np.float64)
    if len(pts1) < 8 or len(pts2) < 8 or len(pts1) != len(pts2):
        raise ValueError("8-point algorithm needs at least 8 correspondences")
    p1n, T1 = normalize_points(pts1)
    p2n, T2 = normalize_points(pts2)
    x1, y1 = p1n[:, 0], p1n[:, 1]
    x2, y2 = p2n[:, 0], p2n[:, 1]
    A = np.stack(
        [
            x2 * x1, x2 * y1, x2,
            y2 * x1, y2 * y1, y2,
            x1, y1, np.ones_like(x1),
        ],
        axis=1,
    )
    # full_matrices=True is essential for the minimal 8-point case: A is 8x9
    # so the right singular vector for the zero singular value is the 9th row
    # of Vt, which full_matrices=False would drop.
    _, _, Vt = np.linalg.svd(A, full_matrices=True)
    F_norm = Vt[-1].reshape(3, 3)
    # Enforce rank 2: singular values (s1, s2, 0).
    U, S, VtF = np.linalg.svd(F_norm)
    S[2] = 0.0
    F_norm = U @ np.diag(S) @ VtF
    F = T2.T @ F_norm @ T1
    norm = np.linalg.norm(F)
    if norm > 0:
        F = F / norm
    return F


def sampson_error_squared(
    F: np.ndarray, pts1: np.ndarray, pts2: np.ndarray
) -> np.ndarray:
    """Squared Sampson distance (in pixels^2) for every correspondence.

    The first-order geometric distance from ``x2`` to the epipolar line
    ``F x1`` is ``(x2^T F x1) / sqrt((F x1)_1^2 + (F x1)_2^2)``; the Sampson
    error averages the forward and backward first-order distances.
    """
    pts1 = np.asarray(pts1, dtype=np.float64)
    pts2 = np.asarray(pts2, dtype=np.float64)
    x1 = np.column_stack([pts1, np.ones(len(pts1))])
    x2 = np.column_stack([pts2, np.ones(len(pts2))])
    Fx1 = x1 @ F.T          # (N, 3)
    Ftx2 = x2 @ F           # (N, 3) = F^T x2 per row
    num = np.einsum("ij,ij->i", x2, Fx1)
    denom = (
        Fx1[:, 0] ** 2 + Fx1[:, 1] ** 2
        + Ftx2[:, 0] ** 2 + Ftx2[:, 1] ** 2
    )
    out = np.full(len(pts1), np.inf, dtype=np.float64)
    valid = denom > 1e-18
    out[valid] = (num[valid] ** 2) / denom[valid]
    return out


def enforce_essential(E: np.ndarray) -> np.ndarray:
    """Project a 3x3 matrix to an essential matrix with singular values (1,1,0)."""
    U, S, Vt = np.linalg.svd(np.asarray(E, dtype=np.float64))
    s = 0.5 * (S[0] + S[1])
    return U @ np.diag([s, s, 0.0]) @ Vt


def essential_from_fundamental(F: np.ndarray, K: np.ndarray) -> np.ndarray:
    """``E = K^T F K``, then force singular values to ``(1, 1, 0)``."""
    K = np.asarray(K, dtype=np.float64)
    return enforce_essential(K.T @ np.asarray(F, dtype=np.float64) @ K)


def _triangulate_two_view_normalized(
    x1: np.ndarray, x2: np.ndarray, R: np.ndarray, t: np.ndarray
) -> np.ndarray:
    """Linear two-view triangulation from normalized camera coordinates.

    ``x1`` and ``x2`` are (N,2) homogeneous-normalized image points (K=I),
    cameras are ``[I | 0]`` and ``[R | t]``. Returns (N,3) world points.
    """
    x1 = np.asarray(x1, dtype=np.float64)
    x2 = np.asarray(x2, dtype=np.float64)
    n = len(x1)
    P1 = np.hstack([np.eye(3), np.zeros((3, 1))])
    P2 = np.hstack([R, t.reshape(3, 1)])
    # Build the (N, 4, 4) DLT system: each view contributes two rows
    # x * P3 - P1 and y * P3 - P2.
    A = np.empty((n, 4, 4), dtype=np.float64)
    A[:, 0, :] = x1[:, 0:1] * P1[2][None, :] - P1[0][None, :]
    A[:, 1, :] = x1[:, 1:2] * P1[2][None, :] - P1[1][None, :]
    A[:, 2, :] = x2[:, 0:1] * P2[2][None, :] - P2[0][None, :]
    A[:, 3, :] = x2[:, 1:2] * P2[2][None, :] - P2[1][None, :]
    _, _, Vt = np.linalg.svd(A)
    Xh = Vt[:, -1, :]
    w = Xh[:, 3:4]
    X = np.full((n, 3), np.nan, dtype=np.float64)
    good = np.abs(w[:, 0]) > 1e-15
    X[good] = Xh[good, :3] / w[good]
    return X


def _normalized_points(pts: np.ndarray, K: Optional[np.ndarray]) -> np.ndarray:
    """Convert pixel points to normalized camera rays (N,2) using K^-1."""
    pts = np.asarray(pts, dtype=np.float64)
    if K is None:
        return pts
    K_inv = np.linalg.inv(np.asarray(K, dtype=np.float64))
    h = np.column_stack([pts, np.ones(len(pts))])
    rays = h @ K_inv.T
    z = rays[:, 2:3]
    z = np.where(np.abs(z) < 1e-15, 1e-15, z)
    return rays[:, :2] / z


def decompose_essential(E: np.ndarray) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Decompose E into four candidate ``(R, t)`` poses with det(R)=+1.

    If ``E = U diag(1,1,0) V^T`` then the two rotations are
    ``U W V^T`` and ``U W^T V^T`` (``W`` is a 90 degree z-rotation), and the
    translation is ``±u3`` (third column of U), unit length. We correct any
    improper rotation by negating it (equivalent to using -E, which leaves the
    epipolar constraint unchanged).
    """
    E = enforce_essential(E)
    U, _, Vt = np.linalg.svd(E)
    if np.linalg.det(U @ Vt) < 0:
        # Choose the sign convention with det(U V^T)=+1 by flipping Vt.
        Vt = -Vt
    W = np.array(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    R1 = U @ W @ Vt
    R2 = U @ W.T @ Vt
    if np.linalg.det(R1) < 0:
        R1 = -R1
    if np.linalg.det(R2) < 0:
        R2 = -R2
    t = U[:, 2]
    t = t / max(np.linalg.norm(t), 1e-15)
    return [(R1, t), (R1, -t), (R2, t), (R2, -t)]


def recover_pose_from_essential(
    E: np.ndarray,
    pts1: np.ndarray,
    pts2: np.ndarray,
    K: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Recover the relative pose from E using the cheirality check.

    All four decompositions are tested. For each candidate we triangulate the
    correspondences and count how many points have positive depth in both
    cameras (``z > 0`` in ``x_cam = R X + t``). The best candidate is returned
    together with the triangulated points and its in-front mask.
    """
    x1 = _normalized_points(pts1, K)
    x2 = _normalized_points(pts2, K)
    best_count = -1
    best: Optional[Dict[str, Any]] = None
    for R, t in decompose_essential(E):
        X = _triangulate_two_view_normalized(x1, x2, R, t)
        z1 = X[:, 2]
        X2 = (R @ X.T).T + t.reshape(1, 3)
        z2 = X2[:, 2]
        in_front = (z1 > 0.0) & (z2 > 0.0) & np.all(np.isfinite(X), axis=1)
        count = int(np.count_nonzero(in_front))
        if count > best_count:
            best_count = count
            best = {
                "R": R,
                "t": t,
                "points3d": X,
                "in_front": in_front,
                "n_in_front": count,
            }
    assert best is not None
    return best


def estimate_fundamental_ransac(
    pts1: np.ndarray,
    pts2: np.ndarray,
    K: Optional[np.ndarray] = None,
    threshold_px: float = 1.0,
    confidence: float = 0.999,
    max_iters: int = 2000,
    seed: int = 0,
    min_inliers: int = 8,
) -> Dict[str, Any]:
    """RANSAC over the 8-point algorithm with squared Sampson threshold.

    ``threshold_px`` is compared after squaring against squared Sampson
    distances. Returns a dict with ``F``, optional ``E``, ``inliers`` mask,
    ``n_inliers``, ``inlier_ratio`` and ``n_iterations``.
    """
    pts1 = np.asarray(pts1, dtype=np.float64)
    pts2 = np.asarray(pts2, dtype=np.float64)
    data = (pts1, pts2)

    def fit_model(data_tuple: Tuple[np.ndarray, np.ndarray], idx: np.ndarray) -> np.ndarray:
        p1, p2 = data_tuple
        return fundamental_8point(p1[idx], p2[idx])

    def residual(model: np.ndarray, data_tuple: Tuple[np.ndarray, np.ndarray]) -> np.ndarray:
        p1, p2 = data_tuple
        return sampson_error_squared(model, p1, p2)

    res: RansacResult = ransac(
        data=data,
        n_data=len(pts1),
        sample_size=8,
        fit_model=fit_model,
        residual_fn=residual,
        threshold=float(threshold_px) ** 2,
        max_iters=max_iters,
        confidence=confidence,
        seed=seed,
        min_inliers=min_inliers,
        refit=True,
    )
    out: Dict[str, Any] = {
        "F": res.model,
        "E": None,
        "inliers": res.inliers,
        "n_inliers": res.n_inliers,
        "inlier_ratio": res.inlier_ratio,
        "n_iterations": res.n_iterations,
        "success": res.success,
    }
    if res.success and res.model is not None and K is not None:
        out["E"] = essential_from_fundamental(res.model, K)
    return out


def homography_dlt(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Direct Linear Transform homography mapping ``src`` to ``dst``.

    Uses Hartley normalization on both point sets and a homogeneous 9-vector
    solved by SVD (smallest singular vector). Requires at least 4 points.
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if len(src) < 4 or len(src) != len(dst):
        raise ValueError("Homography DLT needs at least 4 correspondences")
    s_n, Ts = normalize_points(src)
    d_n, Td = normalize_points(dst)
    x, y = s_n[:, 0], s_n[:, 1]
    u, v = d_n[:, 0], d_n[:, 1]
    A = np.zeros((2 * len(src), 9), dtype=np.float64)
    A[0::2, 0:3] = np.column_stack([-x, -y, -np.ones_like(x)])
    A[0::2, 6:9] = np.column_stack([u * x, u * y, u])
    A[1::2, 3:6] = np.column_stack([-x, -y, -np.ones_like(x)])
    A[1::2, 6:9] = np.column_stack([v * x, v * y, v])
    # A is 8x9 for the minimal 4-point case; use full SVD to keep the null
    # space row (the 9th row of Vt).
    _, _, Vt = np.linalg.svd(A, full_matrices=True)
    H_n = Vt[-1].reshape(3, 3)
    H = np.linalg.inv(Td) @ H_n @ Ts
    if abs(H[2, 2]) > 1e-12:
        H = H / H[2, 2]
    else:
        H = H / max(np.linalg.norm(H), 1e-15)
    return H


def homography_transfer_error_squared(
    H: np.ndarray, src: np.ndarray, dst: np.ndarray
) -> np.ndarray:
    """Symmetric squared pixel transfer error for a homography.

    Forward error ``||proj(H x) - x'||^2`` and backward error
    ``||proj(H^-1 x') - x||^2`` are averaged. Returns a 1D array of squared
    pixel errors (inf where projection is invalid).
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)

    def _proj(A: np.ndarray, p: np.ndarray) -> np.ndarray:
        h = np.column_stack([p, np.ones(len(p))])
        q = h @ A.T
        w = q[:, 2]
        out = np.full((len(p), 2), np.nan)
        good = np.abs(w) > 1e-15
        out[good] = q[good, :2] / w[good, None]
        return out

    p_fwd = _proj(H, src)
    e_fwd = np.sum((p_fwd - dst) ** 2, axis=1)
    try:
        H_inv = np.linalg.inv(H)
        p_bwd = _proj(H_inv, dst)
        e_bwd = np.sum((p_bwd - src) ** 2, axis=1)
        err = 0.5 * (e_fwd + e_bwd)
    except np.linalg.LinAlgError:
        err = e_fwd
    err = np.where(np.isfinite(err), err, np.inf)
    return err


def estimate_homography_ransac(
    src: np.ndarray,
    dst: np.ndarray,
    threshold_px: float = 4.0,
    confidence: float = 0.999,
    max_iters: int = 2000,
    seed: int = 0,
) -> Dict[str, Any]:
    """RANSAC estimate of a homography using symmetric transfer error."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    data = (src, dst)

    def fit_model(data_tuple: Tuple[np.ndarray, np.ndarray], idx: np.ndarray) -> np.ndarray:
        s, d = data_tuple
        return homography_dlt(s[idx], d[idx])

    def residual(model: np.ndarray, data_tuple: Tuple[np.ndarray, np.ndarray]) -> np.ndarray:
        s, d = data_tuple
        return homography_transfer_error_squared(model, s, d)

    res = ransac(
        data=data,
        n_data=len(src),
        sample_size=4,
        fit_model=fit_model,
        residual_fn=residual,
        threshold=float(threshold_px) ** 2,
        max_iters=max_iters,
        confidence=confidence,
        seed=seed,
        min_inliers=4,
        refit=True,
    )
    return {
        "H": res.model,
        "inliers": res.inliers,
        "n_inliers": res.n_inliers,
        "inlier_ratio": res.inlier_ratio,
        "n_iterations": res.n_iterations,
        "success": res.success,
    }
