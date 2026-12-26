"""Tests for DLT triangulation/filtering and PnP + pose refinement."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from sfm.pnp import (
    PlanarDegeneracyError,
    pnp_ransac,
    pnp_residuals,
    planar_ratio,
    refine_pose,
    solve_pnp_dlt,
)
from sfm.synthetic import make_two_view_scene
from sfm.triangulation import (
    camera_center,
    max_ray_angle_deg,
    project_point,
    projection_matrix,
    triangulate_and_filter,
    triangulate_dlt,
)


def test_projection_helpers_and_dlt_triangulation_exact():
    scene = make_two_view_scene(n_points=60, noise_px=0.0, seed=1)
    K = scene["K"]
    (R0, t0), (R1, t1) = scene["cameras"]
    points = scene["points3d"]
    uv0, _ = scene["observations"]
    uv1 = scene["observations"][1]

    # Camera center convention C = -R^T t.
    C0 = camera_center(R0, t0)
    C1 = camera_center(R1, t1)
    assert np.allclose(C0, 0.0)
    assert np.allclose(C1, np.array([scene["baseline"], 0.0, 0.0]), atol=1e-8)

    P0 = projection_matrix(K, R0, t0)
    P1 = projection_matrix(K, R1, t1)
    X = triangulate_dlt([P0, P1], [uv0[0], uv1[0]])
    assert X is not None
    assert np.allclose(X, points[0], atol=1e-6)

    # Projection helpers agree with direct formula.
    uv_hat, depth = project_point(points[0], K, R0, t0)
    assert np.allclose(uv_hat, uv0[0], atol=1e-10)
    assert depth == pytest.approx(points[0, 2])
    assert triangulate_dlt([P0], [uv0[0]]) is None


def test_triangulate_and_filter_accepts_and_rejects():
    scene = make_two_view_scene(n_points=80, noise_px=0.0, seed=2)
    K = scene["K"]
    cameras = {0: scene["cameras"][0], 1: scene["cameras"][1]}
    obs = {0: scene["observations"][0][0], 1: scene["observations"][1][0]}
    X, info = triangulate_and_filter(obs, cameras, K,
                                     max_reproj_error_px=1e-4, min_angle_deg=1.0)
    assert X is not None and info["accepted"]
    assert info["reason"] == "ok"
    assert info["mean_reproj_error_px"] < 1e-5
    assert info["min_depth"] > 0
    assert info["max_angle_deg"] > 1.0

    # A more permissive filter still accepts; too-small angle rejects.
    tiny = make_two_view_scene(n_points=20, baseline=0.005, seed=2)
    tiny_cameras = {0: tiny["cameras"][0], 1: tiny["cameras"][1]}
    tiny_obs = {0: tiny["observations"][0][0], 1: tiny["observations"][1][0]}
    X_tiny, info_tiny = triangulate_and_filter(
        tiny_obs, tiny_cameras, tiny["K"], max_reproj_error_px=10.0, min_angle_deg=2.0
    )
    assert X_tiny is None
    assert info_tiny["reason"] in ("ray_angle_too_small", "cheirality_failed")

    # Corrupt one observation to trigger the reprojection filter.
    corrupt_obs = {0: obs[0], 1: obs[1] + np.array([80.0, 50.0])}
    X_bad, info_bad = triangulate_and_filter(
        corrupt_obs, cameras, K, max_reproj_error_px=1.0, min_angle_deg=0.0
    )
    assert X_bad is None
    assert info_bad["reason"] in (
        "reprojection_error_too_high", "cheirality_failed"
    )

    # Too few views.
    X_one, info_one = triangulate_and_filter({0: obs[0]}, cameras, K)
    assert X_one is None and info_one["reason"] == "fewer_than_two_views"

    centers = [camera_center(*cameras[i]) for i in cameras]
    assert max_ray_angle_deg(scene["points3d"][0], centers) > 0.0
    assert max_ray_angle_deg(scene["points3d"][0], centers[:1]) == 0.0


def _two_view_pnp_problem(seed=4, outlier_fraction=0.0, noise_px=0.0):
    scene = make_two_view_scene(
        n_points=120, noise_px=noise_px,
        outlier_fraction=outlier_fraction, seed=seed,
    )
    R_gt, t_gt = scene["cameras"][1]
    return scene, R_gt, t_gt


def test_pnp_dlt_exact_pose():
    scene, R_gt, t_gt = _two_view_pnp_problem(seed=4)
    K = scene["K"]
    X = scene["points3d"]
    uv = scene["observations"][1]
    K_inv = np.linalg.inv(K)
    h = np.column_stack([uv, np.ones(len(uv))])
    xy = h @ K_inv.T
    xy = xy[:, :2] / xy[:, 2:3]
    R, t = solve_pnp_dlt(X, xy)
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-6)
    assert np.linalg.det(R) == pytest.approx(1.0)
    R_err = R_gt.T @ R
    angle = np.degrees(np.arccos(np.clip((np.trace(R_err) - 1) / 2, -1, 1)))
    assert angle < 0.05
    # t is recovered up to the overall projective scale; DLT normalizes by mean(S).
    scale = np.linalg.norm(t_gt) / np.linalg.norm(t)
    assert scale > 0
    assert np.linalg.norm(t * scale - t_gt) < 1e-3 * max(1.0, np.linalg.norm(t_gt))
    errs = pnp_residuals(X, uv, K, R, t)
    assert np.max(errs) < 1e-3


def test_pnp_planar_degeneracy_detection():
    rng = np.random.default_rng(0)
    z = 5.0
    X_planar = np.column_stack([
        rng.uniform(-1, 1, size=20),
        rng.uniform(-1, 1, size=20),
        np.full(20, z),
    ])
    assert planar_ratio(X_planar) < 1e-6
    # Consistent pixels don't matter: planar DLT must raise before solving.
    uv = np.column_stack([320 + 100 * X_planar[:, 0], 240 + 100 * X_planar[:, 1]])
    K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
    with pytest.raises(PlanarDegeneracyError):
        solve_pnp_dlt(X_planar, uv, planar_tol=0.01)
    res = pnp_ransac(
        X_planar, uv, K, threshold_px=4.0, max_iters=40, seed=0,
        planar_tol=0.01, min_inliers=6,
    )
    assert not res["success"]
    assert res["planar_input"] is True
    assert res["planar_rejections"] == 40
    assert res["R"] is None and res["t"] is None


def test_pnp_ransac_with_30_percent_outliers():
    scene, R_gt, t_gt = _two_view_pnp_problem(
        seed=6, outlier_fraction=0.30, noise_px=0.0
    )
    K = scene["K"]
    X = scene["points3d"]
    uv = scene["observations"][1]
    res = pnp_ransac(
        X, uv, K, threshold_px=1.0, confidence=0.999,
        max_iters=1500, seed=2, min_inliers=50,
    )
    assert res["success"] and res["R"] is not None and res["t"] is not None
    assert res["n_inliers"] >= 60
    R_est, t_est = res["R"], res["t"]
    R_err = R_gt.T @ R_est
    angle = np.degrees(np.arccos(np.clip((np.trace(R_err) - 1) / 2, -1, 1)))
    assert angle < 0.5
    t_dir_true = t_gt / np.linalg.norm(t_gt)
    t_dir_est = t_est / np.linalg.norm(t_est)
    dir_angle = np.degrees(np.arccos(np.clip(np.dot(t_dir_true, t_dir_est), -1, 1)))
    assert dir_angle < 0.5
    inliers = np.asarray(res["inliers"], dtype=bool)
    assert np.count_nonzero(inliers & ~scene["outlier_mask"]) >= 0.9 * np.count_nonzero(~scene["outlier_mask"])
    # Returned pose reprojects its inliers below the threshold.
    errs = pnp_residuals(X, uv, K, R_est, t_est)
    assert np.all(errs[inliers] <= 1.0 + 1e-9)


def test_refine_pose_reduces_reprojection_error():
    scene, R_gt, t_gt = _two_view_pnp_problem(seed=8, noise_px=0.4)
    K = scene["K"]
    X = scene["points3d"]
    uv = scene["observations"][1]
    perturb = Rotation.from_rotvec(np.array([0.03, -0.02, 0.025])).as_matrix()
    R0 = perturb @ R_gt
    t0 = t_gt + np.array([0.06, -0.04, 0.05])
    err_before = pnp_residuals(X, uv, K, R0, t0)
    R_ref, t_ref, mean_err = refine_pose(X, uv, K, R0, t0, max_nfev=100)
    err_after = pnp_residuals(X, uv, K, R_ref, t_ref)
    assert np.mean(err_after) < np.mean(err_before)
    assert mean_err == pytest.approx(np.mean(err_after), rel=1e-6)
    R_err = R_gt.T @ R_ref
    angle_after = np.degrees(np.arccos(np.clip((np.trace(R_err) - 1) / 2, -1, 1)))
    R_err0 = R_gt.T @ R0
    angle_before = np.degrees(np.arccos(np.clip((np.trace(R_err0) - 1) / 2, -1, 1)))
    assert angle_after < angle_before
