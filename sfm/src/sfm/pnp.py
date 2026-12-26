"""Perspective-n-Point (PnP): DLT solver, RANSAC, and pose refinement."""

from __future__ import annotations

import logging
from typing import Any, Dict, Tuple

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .ransac import ransac

logger = logging.getLogger(__name__)


class PlanarDegeneracyError(ValueError):
    """Raised when DLT PnP is applied to nearly coplanar 3D points."""


def planar_ratio(points3d: np.ndarray) -> float:
    """Ratio of smallest to largest singular value of centred 3D points.

    A value near zero means the points lie (almost) in a plane, where the
    linear 12-parameter DLT PnP system is rank deficient and cannot uniquely
    recover the camera pose.
    """
    X = np.asarray(points3d, dtype=np.float64)
    if len(X) < 3:
        return 0.0
    Xc = X - X.mean(axis=0, keepdims=True)
    S = np.linalg.svd(Xc, compute_uv=False)
    if S[0] < 1e-15:
        return 0.0
    return float(S[-1] / S[0])


def solve_pnp_dlt(
    points3d: np.ndarray,
    points2d_normalized: np.ndarray,
    planar_tol: float = 0.01,
) -> Tuple[np.ndarray, np.ndarray]:
    """Linear DLT PnP on normalized image coordinates.

    Parameters
    ----------
    points3d : (N, 3) world points, N >= 6.
    points2d_normalized : (N, 2) coordinates in the normalized camera
        (``x_n = (K^-1 [u, v, 1])[:2] / z``), so the unknown projection matrix
        is directly ``[R | t]`` up to scale.
    planar_tol : if the planar singular-value ratio is below this value, raise
        :class:`PlanarDegeneracyError`.

    Math
    ----
    Each correspondence gives two linear constraints on the 12 entries of the
    projection matrix ``P`` (``x' ~ P X``). The 3D points are first transformed
    by a similarity ``T3`` (centroid to origin, RMS distance sqrt(3)) for
    numerical conditioning. After solving for ``P'`` by SVD we convert back
    with ``P = P' T3``. Then ``P = [M | p4]``: SVD of ``M = U S V^T`` yields
    rotation ``R = U V^T`` (sign chosen so det(R)=+1) and translation
    ``t = p4 / mean(S)``.
    """
    X = np.asarray(points3d, dtype=np.float64)
    x = np.asarray(points2d_normalized, dtype=np.float64)
    if len(X) < 6 or len(X) != len(x):
        raise ValueError("DLT PnP needs at least 6 correspondences")
    ratio = planar_ratio(X)
    if ratio < float(planar_tol):
        raise PlanarDegeneracyError(
            f"3D points are nearly planar (singular ratio={ratio:.5f} < {planar_tol})"
        )

    # Condition 3D coordinates: X' = s (X - centroid).
    centroid = X.mean(axis=0)
    centered = X - centroid
    rms = float(np.sqrt(np.mean(np.sum(centered ** 2, axis=1))))
    if rms < 1e-12:
        raise PlanarDegeneracyError("3D points are coincident")
    scale3 = np.sqrt(3.0) / rms
    T3 = np.eye(4, dtype=np.float64)
    T3[:3, :3] = scale3 * np.eye(3)
    T3[:3, 3] = -scale3 * centroid
    Xh = np.hstack([X, np.ones((len(X), 1))]) @ T3.T  # (N, 4) transformed homogeneous

    n = len(X)
    A = np.zeros((2 * n, 12), dtype=np.float64)
    A[0::2, 0:4] = Xh
    A[0::2, 8:12] = -x[:, 0:1] * Xh
    A[1::2, 4:8] = Xh
    A[1::2, 8:12] = -x[:, 1:2] * Xh
    _, _, Vt = np.linalg.svd(A, full_matrices=False)
    P_prime = Vt[-1].reshape(3, 4)
    P = P_prime @ T3

    M = P[:, :3]
    p4 = P[:, 3]
    # If det(M) < 0, negating P makes the SVD rotation proper without changing
    # the projective camera.
    if np.linalg.det(M) < 0:
        P = -P
        M = P[:, :3]
        p4 = P[:, 3]
    U, S, VtM = np.linalg.svd(M)
    R = U @ VtM
    if np.linalg.det(R) < 0:
        R = U @ np.diag([1.0, 1.0, -1.0]) @ VtM
    scale = float(np.mean(S))
    if scale < 1e-15:
        raise ValueError("Degenerate projection matrix in DLT PnP")
    t = p4 / scale
    return R.astype(np.float64), t.astype(np.float64)


def _project_points(
    X: np.ndarray, K: np.ndarray, R: np.ndarray, t: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Project N world points, returning pixel coords (N,2) and depths (N,)."""
    Xc = (R @ X.T).T + t.reshape(1, 3)
    z = Xc[:, 2]
    z_safe = np.where(np.abs(z) < 1e-12, 1e-12, z)
    h = (K @ Xc.T).T
    uv = h[:, :2] / z_safe[:, None]
    return uv, z


def pnp_residuals(
    points3d: np.ndarray,
    pixels: np.ndarray,
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
) -> np.ndarray:
    """Per-correspondence pixel reprojection error for a candidate pose."""
    uv, z = _project_points(points3d, K, R, t)
    err = np.linalg.norm(uv - pixels, axis=1)
    # Points behind the camera are never valid PnP inliers.
    err = np.where(z > 1e-12, err, np.inf)
    return err


def pnp_ransac(
    points3d: np.ndarray,
    pixels: np.ndarray,
    K: np.ndarray,
    threshold_px: float = 4.0,
    confidence: float = 0.999,
    max_iters: int = 2000,
    seed: int = 0,
    planar_tol: float = 0.01,
    min_inliers: int = 6,
) -> Dict[str, Any]:
    """6-point DLT PnP inside RANSAC on normalized coordinates.

    Minimal samples are 6 correspondences; the DLT solver requires the sampled
    3D points to be non-planar, otherwise the sample is counted as a planar
    degeneracy and skipped. Residuals are pixel reprojection distances, so the
    RANSAC threshold is in pixels directly. The result includes planar sample
    rejection statistics.
    """
    X = np.asarray(points3d, dtype=np.float64)
    uv_px = np.asarray(pixels, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    if len(X) < 6:
        return {
            "R": None, "t": None, "inliers": np.zeros(len(X), dtype=bool),
            "n_inliers": 0, "inlier_ratio": 0.0, "n_iterations": 0,
            "success": False, "planar_rejections": 0, "planar_input": False,
        }
    K_inv = np.linalg.inv(K)
    h2 = np.column_stack([uv_px, np.ones(len(uv_px))])
    xy_norm = h2 @ K_inv.T
    xy_norm = xy_norm[:, :2] / xy_norm[:, 2:3]
    data = (X, xy_norm, uv_px)
    planar_counts = {"count": 0, "input_planar": planar_ratio(X) < planar_tol}

    def fit_model(data_tuple: Any, idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        X_all, x_norm_all, _ = data_tuple
        try:
            return solve_pnp_dlt(X_all[idx], x_norm_all[idx], planar_tol=planar_tol)
        except PlanarDegeneracyError:
            planar_counts["count"] += 1
            raise

    def residual_fn(model: Tuple[np.ndarray, np.ndarray], data_tuple: Any) -> np.ndarray:
        R, t = model
        _, _, pixels = data_tuple
        return pnp_residuals(X, pixels, K, R, t)

    res = ransac(
        data=data,
        n_data=len(X),
        sample_size=6,
        fit_model=fit_model,
        residual_fn=residual_fn,
        threshold=float(threshold_px),
        max_iters=max_iters,
        confidence=confidence,
        seed=seed,
        min_inliers=min_inliers,
        refit=True,
    )
    # Local optimization inside PnP RANSAC: a minimal 6-point DLT sample can
    # be poorly conditioned on noisy triangulated points, so its linear refit
    # may still leave the inlier set small even when the scene is well posed.
    # Nonlinear refinement on the current best inliers usually pulls the pose
    # into the correct basin and expands the inlier set. Repeat while it grows.
    inlier_mask = np.asarray(res.inliers, dtype=bool).copy()
    n_inliers = int(res.n_inliers)
    R_final: np.ndarray | None = None
    t_final: np.ndarray | None = None
    if res.model is not None and n_inliers >= 6:
        R_cur, t_cur = res.model
        for _ in range(3):
            if n_inliers < 6:
                break
            try:
                R_ref, t_ref, _ = refine_pose(
                    X[inlier_mask], uv_px[inlier_mask], K, R_cur, t_cur,
                    max_nfev=50,
                )
            except Exception:
                break
            err = pnp_residuals(X, uv_px, K, R_ref, t_ref)
            new_mask = np.isfinite(err) & (err <= float(threshold_px))
            new_count = int(np.count_nonzero(new_mask))
            if new_count < n_inliers:
                break
            R_cur, t_cur = R_ref, t_ref
            grew = new_count > n_inliers
            inlier_mask, n_inliers = new_mask, new_count
            if not grew:
                break
        R_final, t_final = R_cur, t_cur

    final_success = bool(
        R_final is not None and n_inliers >= int(min_inliers)
    )
    out: Dict[str, Any] = {
        "R": None,
        "t": None,
        "inliers": inlier_mask,
        "n_inliers": n_inliers,
        "inlier_ratio": (n_inliers / float(len(X))) if len(X) else 0.0,
        "n_iterations": res.n_iterations,
        "success": final_success,
        "planar_rejections": int(planar_counts["count"]),
        "planar_input": bool(planar_counts["input_planar"]),
    }
    if final_success:
        out["R"], out["t"] = R_final, t_final
    if planar_counts["count"] > 0:
        logger.warning(
            "DLT PnP skipped %d nearly-planar minimal samples "
            "(input planar=%s, ratio=%.5f).",
            planar_counts["count"], planar_counts["input_planar"],
            planar_ratio(X),
        )
    return out


def refine_pose(
    points3d: np.ndarray,
    pixels: np.ndarray,
    K: np.ndarray,
    R0: np.ndarray,
    t0: np.ndarray,
    max_nfev: int = 100,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Nonlinear pose refinement minimizing pixel reprojection error.

    Parameters are a rotation vector (axis-angle, 3) and translation (3).
    Returns refined ``(R, t, mean_error_px)``.
    """
    X = np.asarray(points3d, dtype=np.float64)
    uv_obs = np.asarray(pixels, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    r0 = Rotation.from_matrix(np.asarray(R0, dtype=np.float64)).as_rotvec()
    x0 = np.concatenate([r0, np.asarray(t0, dtype=np.float64).ravel()])

    def residual_fn(params: np.ndarray) -> np.ndarray:
        R = Rotation.from_rotvec(params[:3]).as_matrix()
        t = params[3:6]
        uv, _ = _project_points(X, K, R, t)
        return (uv - uv_obs).ravel()

    result = least_squares(
        residual_fn, x0, method="trf", x_scale="jac", max_nfev=max_nfev,
        loss="linear",
    )
    R = Rotation.from_rotvec(result.x[:3]).as_matrix()
    t = result.x[3:6]
    err = np.linalg.norm(_project_points(X, K, R, t)[0] - uv_obs, axis=1)
    return R, t, float(np.mean(err))
