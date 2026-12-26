"""Tests for tracks, bundle adjustment, metrics and exports/visualization."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from sfm.bundle import (
    build_sparsity_pattern,
    bundle_adjust,
    error_stats,
    observation_errors,
    remove_outlier_points_with_pixels,
)
from sfm.export import (
    estimate_point_colors,
    export_cameras_json,
    export_metrics_json,
    export_ply,
)
from sfm.metrics import (
    evaluate_against_ground_truth,
    load_middlebury_par,
    reprojection_summary,
    rotation_error_deg,
    track_length_stats,
    umeyama_similarity,
)
from sfm.synthetic import make_multi_view_scene, make_two_view_scene
from sfm.tracks import build_tracks, tracks_by_image
from sfm.visualize import (
    save_3d_plot,
    save_match_visualization,
    save_reprojection_histogram,
)


def test_build_tracks_rejects_conflicting_same_image_matches():
    matches = {
        (0, 1): np.array([[0, 0], [0, 1]], dtype=np.int64),
        (1, 2): np.array([[0, 0], [1, 0]], dtype=np.int64),
    }
    tracks, stats = build_tracks(matches)
    assert stats["n_tracks"] == 1
    assert stats["max_track_length"] == 3
    assert tracks == [{0: 0, 1: 0, 2: 0}]
    # Every track has at most one keypoint per image by construction.
    for tr in tracks:
        assert len(tr) == len(set(tr.keys()))
    by_img = tracks_by_image(tracks)
    assert by_img == {0: [0], 1: [0], 2: [0]}

    # Disjoint tracks can both be built.
    matches2 = {
        (0, 1): np.array([[0, 0], [1, 1]], dtype=np.int64),
        (1, 2): np.array([[1, 2]], dtype=np.int64),
    }
    tracks2, stats2 = build_tracks(matches2)
    assert stats2["n_tracks"] == 2
    assert stats2["mean_track_length"] == pytest.approx(2.5)
    assert len(tracks_by_image(tracks2)) == 3


def test_bundle_adjust_reduces_error_and_fixes_first_camera():
    scene = make_two_view_scene(n_points=80, noise_px=0.8, seed=12)
    K = scene["K"]
    cameras = {0: scene["cameras"][0], 1: scene["cameras"][1]}
    points = {i: X.copy() for i, X in enumerate(scene["points3d"])}
    obs = []
    for i in range(len(points)):
        obs.append((0, i, scene["observations"][0][i]))
        obs.append((1, i, scene["observations"][1][i]))
    before_err = observation_errors(cameras, points, obs, K)
    assert np.mean(before_err) > 0.5

    result = bundle_adjust(
        cameras, points, obs, K, fixed_cameras={0},
        max_nfev=100, loss="linear", anchor_cameras=(0, 1),
    )
    assert result["success"]
    assert result["after"]["mean"] < result["before"]["mean"]
    assert result["after"]["mean"] < np.mean(before_err)
    assert result["n_cameras_optimized"] == 1
    assert result["n_points_optimized"] == len(points)
    assert result["n_observations"] == len(obs)
    # First camera is untouched.
    R0_after, t0_after = result["cameras"][0]
    assert np.allclose(R0_after, cameras[0][0])
    assert np.allclose(t0_after, cameras[0][1])
    # Other camera and points were updated and remain finite.
    R1_after, t1_after = result["cameras"][1]
    assert np.all(np.isfinite(R1_after)) and np.all(np.isfinite(t1_after))
    assert np.allclose(R1_after @ R1_after.T, np.eye(3), atol=1e-8)
    assert any(not np.allclose(result["points"][i], points[i]) for i in points)
    # Anchoring keeps the initial-pair baseline length at 1.
    C0 = -result["cameras"][0][0].T @ result["cameras"][0][1]
    C1 = -result["cameras"][1][0].T @ result["cameras"][1][1]
    assert np.linalg.norm(C1 - C0) == pytest.approx(1.0, rel=1e-6)
    assert error_stats(before_err)["n"] == len(before_err)

    # Empty observations are handled gracefully.
    empty = bundle_adjust(cameras, points, [], K)
    assert empty["nfev"] == 0 and empty["success"]


def test_bundle_adjust_sparsity_pattern_shape_and_support():
    obs = [(0, 10, np.array([1.0, 2.0])), (1, 10, np.array([3.0, 4.0])),
           (1, 11, np.array([5.0, 6.0]))]
    cam_col0 = {1: 0}  # camera 0 fixed
    pt_col0 = {10: 6, 11: 9}
    sp = build_sparsity_pattern(obs, cam_col0, pt_col0, n_params=12)
    assert sp.shape == (6, 12)
    # Residual row 0/1 (camera 0 fixed) only depends on point 10 columns 6..8.
    dense = sp.toarray()
    assert dense[0, 6:9].all() and dense[0, :6].sum() == 0
    # Row 2/3 (camera 1 free) depends on camera 1 cols 0..5 and point 10 cols 6..8.
    assert dense[2, 0:6].all() and dense[2, 6:9].all()
    assert dense[4, 0:6].all() and dense[4, 9:12].all()
    # Point 11 is not tied to camera 0.
    assert dense[0, 9:12].sum() == 0


def test_remove_outlier_points_with_pixels():
    scene = make_two_view_scene(n_points=10, noise_px=0.0, seed=14)
    K = scene["K"]
    cameras = {0: scene["cameras"][0], 1: scene["cameras"][1]}
    X = scene["points3d"]
    uv0, uv1 = scene["observations"]
    points = {0: X[0].copy(), 1: X[1].copy(), 2: np.array([0.0, 0.0, -5.0])}
    tracks = [
        {0: 0, 1: 0},
        {0: 1, 1: 1},
        {0: 2, 1: 2},
    ]
    keypoints = [
        np.stack([uv0[0], uv0[1], np.array([10.0, 10.0])]),
        np.stack([uv1[0], uv1[1] + np.array([25.0, 0.0]), np.array([10.0, 10.0])]),
    ]
    res = remove_outlier_points_with_pixels(
        cameras, points, tracks, keypoints, K,
        threshold_px=4.0, min_observations=2,
    )
    assert 0 in res["points"]
    assert 1 in res["removed_ids"]  # 25 px reprojection error
    assert 2 in res["removed_ids"]  # behind camera / negative depth
    assert res["n_removed"] == 2 and res["n_kept"] == 1
    assert res["mean_errors"][0] < 1e-6


def test_umeyama_similarity_and_rotation_error_exact():
    rng = np.random.default_rng(7)
    src = rng.normal(size=(30, 3))
    R_true = Rotation.from_euler("xyz", [25.0, -15.0, 40.0], degrees=True).as_matrix()
    scale_true = 2.3
    t_true = np.array([1.5, -2.0, 0.75])
    dst = scale_true * (src @ R_true.T) + t_true
    scale, R, t = umeyama_similarity(src, dst, with_scale=True)
    assert scale == pytest.approx(scale_true, rel=1e-9)
    assert np.allclose(R, R_true, atol=1e-9)
    assert np.allclose(t, t_true, atol=1e-8)
    assert rotation_error_deg(R, R_true) < 1e-6
    R_perturbed = Rotation.from_euler("z", 5.0, degrees=True).as_matrix() @ R_true
    assert rotation_error_deg(R_perturbed, R_true) == pytest.approx(5.0, abs=1e-5)


def test_load_middlebury_par_synthetic_and_real():
    K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
    R = Rotation.from_euler("y", 10.0, degrees=True).as_matrix()
    t = np.array([0.1, 0.2, 5.0])
    line = "view1.png " + " ".join(
        f"{v:.10f}" for v in list(K.ravel()) + list(R.ravel()) + list(t)
    )
    path = Path(__file__).parent / "_tmp_par.txt"
    try:
        path.write_text(line + "\n", encoding="utf-8")
        parsed = load_middlebury_par(path)
        assert list(parsed.keys()) == ["view1.png"]
        assert np.allclose(parsed["view1.png"]["K"], K)
        assert np.allclose(parsed["view1.png"]["R"], R)
        assert np.allclose(parsed["view1.png"]["t"], t)
    finally:
        if path.exists():
            path.unlink()

    real_par = Path(__file__).resolve().parents[1] / "data" / "templeRing" / "templeR_par.txt"
    if real_par.exists():
        real = load_middlebury_par(real_par)
        assert len(real) == 47
        entry = next(iter(real.values()))
        assert entry["K"].shape == (3, 3)
        assert np.allclose(entry["R"] @ entry["R"].T, np.eye(3), atol=1e-4)


def test_evaluate_against_ground_truth_perfect_and_similarity_transform():
    scene = make_multi_view_scene(n_views=5, n_points=60, noise_px=0.0, seed=6)
    names = [f"view{i}.png" for i in range(5)]
    cameras = {i: scene["cameras"][i] for i in range(5)}
    gt = {
        names[i]: {"R": scene["cameras"][i][0], "t": scene["cameras"][i][1],
                   "K": scene["K"]}
        for i in range(5)
    }
    metrics = evaluate_against_ground_truth(cameras, names, gt)
    assert metrics["evaluated_cameras"] == 5
    assert metrics["position_rmse"] == pytest.approx(0.0, abs=1e-9)
    assert metrics["rotation_error_mean_deg"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["translation_direction_error_mean_deg"] == pytest.approx(0.0, abs=1e-5)
    assert len(metrics["per_camera"]) == 5

    # Apply an arbitrary world similarity to all estimated poses. Evaluation
    # must recover the alignment and still report zero error. Use camera
    # centres in general (non-collinear) position so the similarity rotation
    # is uniquely determined.
    rng = np.random.default_rng(12)
    centers = rng.normal(size=(6, 3))
    # Avoid a nearly planar configuration.
    centers[:, 2] += 0.5 * centers[:, 0] ** 2
    names2 = [f"cam{i}.png" for i in range(len(centers))]
    gt2 = {}
    for i, C in enumerate(centers):
        R_gt = Rotation.from_euler(
            "xyz", rng.uniform(-30, 30, size=3), degrees=True
        ).as_matrix()
        gt2[names2[i]] = {"R": R_gt, "t": -R_gt @ C, "K": scene["K"]}
    R_g = Rotation.from_euler("xyz", [20.0, -35.0, 10.0], degrees=True).as_matrix()
    s_g = 1.7
    t_g = np.array([0.5, -1.0, 2.0])
    transformed = {}
    for i, C in enumerate(centers):
        R_gt = gt2[names2[i]]["R"]
        C_new = s_g * (R_g @ C) + t_g
        R_new = R_gt @ R_g.T
        transformed[i] = (R_new, -R_new @ C_new)
    metrics2 = evaluate_against_ground_truth(transformed, names2, gt2)
    assert metrics2["position_rmse"] == pytest.approx(0.0, abs=1e-7)
    assert metrics2["rotation_error_mean_deg"] == pytest.approx(0.0, abs=1e-5)
    assert metrics2["translation_direction_error_mean_deg"] == pytest.approx(0.0, abs=1e-4)
    assert metrics2["similarity_scale"] == pytest.approx(1.0 / s_g, rel=1e-6)

    # Too few cameras returns an explanatory error, not a crash.
    too_few = evaluate_against_ground_truth(
        {0: cameras[0], 1: cameras[1]}, names, gt
    )
    assert too_few["evaluated_cameras"] == 2 and "error" in too_few


def test_reprojection_summary_and_track_length_stats():
    scene = make_two_view_scene(n_points=50, noise_px=0.0, seed=15)
    K = scene["K"]
    cameras = {0: scene["cameras"][0], 1: scene["cameras"][1]}
    points = {i: X for i, X in enumerate(scene["points3d"])}
    obs = [(0, i, scene["observations"][0][i]) for i in points]
    obs += [(1, i, scene["observations"][1][i]) for i in points]
    summary = reprojection_summary(cameras, points, obs, K)
    assert summary["n"] == 2 * len(points)
    assert summary["mean"] < 1e-6
    tracks = [{0: i, 1: i} for i in range(len(points))]
    stats = track_length_stats(tracks, points)
    assert stats["mean_track_length"] == pytest.approx(2.0)
    assert stats["max_track_length"] == 2
    assert error_stats(np.array([]))["n"] == 0


def test_exports_and_visualization_outputs(tmp_path):
    points = {0: np.array([1.0, 2.0, 3.0]), 1: np.array([-1.0, 0.5, 4.0])}
    colors = {0: np.array([255, 0, 0], dtype=np.uint8),
              1: np.array([0, 255, 0], dtype=np.uint8)}
    ply_path = tmp_path / "points.ply"
    export_ply(ply_path, points, colors)
    lines = ply_path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "ply" and "element vertex 2" in lines
    header_end = lines.index("end_header")
    assert len(lines[header_end + 1:]) == 2
    assert lines[header_end + 1].endswith("255 0 0")

    cameras = {
        0: (np.eye(3), np.zeros(3)),
        1: (np.eye(3), np.array([0.0, 0.0, 1.0])),
    }
    cam_path = tmp_path / "cameras.json"
    export_cameras_json(cam_path, cameras, ["a.png", "b.png"], np.eye(3),
                        extra={"first_camera_index": 0})
    payload = json.loads(cam_path.read_text(encoding="utf-8"))
    assert len(payload["cameras"]) == 2
    assert payload["first_camera_index"] == 0
    assert payload["cameras"][1]["camera_center"] == pytest.approx([0.0, 0.0, -1.0])

    metrics_path = tmp_path / "metrics.json"
    export_metrics_json(metrics_path, {"success": True, "value": np.float64(1.5)})
    assert json.loads(metrics_path.read_text(encoding="utf-8"))["value"] == 1.5

    # Color estimation samples image at keypoint locations.
    image = np.zeros((10, 10, 3), dtype=np.uint8)
    image[3, 4] = np.array([10, 20, 30], dtype=np.uint8)
    keypoints = [np.array([[4.0, 3.0]])]
    est_colors = estimate_point_colors(
        [image], keypoints, [{0: 0}], {0: np.array([0.0, 0.0, 1.0])}
    )
    assert np.array_equal(est_colors[0], np.array([10, 20, 30], dtype=np.uint8))

    # Visualisation functions create non-empty PNG files.
    img1 = np.zeros((40, 50, 3), dtype=np.uint8)
    img2 = np.zeros((40, 50, 3), dtype=np.uint8)
    vis_path = tmp_path / "matches.png"
    save_match_visualization(
        img1, img2, np.array([[5.0, 6.0], [10.0, 12.0]]),
        np.array([[7.0, 8.0], [11.0, 13.0]]),
        np.array([[0, 0], [1, 1]]), vis_path,
    )
    assert vis_path.exists() and vis_path.stat().st_size > 0
    hist_path = tmp_path / "hist.png"
    save_reprojection_histogram(
        np.array([0.5, 1.0, 2.0]), np.array([0.2, 0.3, 0.5]), hist_path
    )
    assert hist_path.exists() and hist_path.stat().st_size > 0
    plot_path = tmp_path / "scene.png"
    save_3d_plot(
        np.stack(list(points.values())), np.stack(list(colors.values())),
        cameras, plot_path,
    )
    assert plot_path.exists() and plot_path.stat().st_size > 0
    # Matplotlib output should be decodable by OpenCV.
    assert cv2.imread(str(plot_path)) is not None
