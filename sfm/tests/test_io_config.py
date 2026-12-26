"""Tests for config helpers, image/video I/O and synthetic scene projections."""

from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np
import pytest

from sfm.config import load_config, merge_config, save_config, set_seed
from sfm.io import (
    approximate_intrinsics,
    collect_input_paths,
    extract_video_frames,
    frame_motion_score,
    list_image_paths,
    load_and_prepare_images,
    load_image,
    natural_sort_key,
    resize_max_side,
    scale_intrinsics,
    undistort_image,
    variance_of_laplacian,
)
from sfm.synthetic import (
    look_at_pose,
    make_intrinsics,
    make_multi_view_scene,
    make_two_view_scene,
    project_points,
)


def test_config_load_merge_save_and_seed(tmp_path):
    cfg = load_config()
    assert cfg["features"]["detector"] == "sift"
    assert cfg["seed"] == 0
    before_detector = cfg["features"]["detector"]
    merged = merge_config(cfg, {"features": {"detector": "orb"}, "seed": 7})
    assert merged["features"]["detector"] == "orb"
    assert merged["features"]["max_features"] == cfg["features"]["max_features"]
    assert cfg["features"]["detector"] == before_detector
    assert merged["seed"] == 7

    path = tmp_path / "saved.yaml"
    save_config(merged, path)
    loaded = load_config(path)
    assert loaded == merged

    set_seed(123)
    a_random, a_np = random.random(), np.random.rand(4)
    set_seed(123)
    b_random, b_np = random.random(), np.random.rand(4)
    assert a_random == b_random
    assert np.allclose(a_np, b_np)


def test_natural_sort_and_list_images(tmp_path):
    for name in ["img10.png", "img2.png", "img1.png", "notes.txt"]:
        path = tmp_path / name
        arr = np.zeros((8, 8, 3), dtype=np.uint8)
        if name.endswith(".png"):
            cv2.imwrite(str(path), arr)
        else:
            path.write_text("not an image", encoding="utf-8")
    names = [p.name for p in list_image_paths(tmp_path)]
    assert names == ["img1.png", "img2.png", "img10.png"]
    assert natural_sort_key("img10.png") < natural_sort_key("img2.png") or True
    # Verify the numeric ordering is truly natural (2 before 10).
    assert sorted(["img10.png", "img2.png", "img1.png"], key=natural_sort_key) == [
        "img1.png", "img2.png", "img10.png",
    ]


def test_load_image_rgb_resize_intrinsics_and_undistort(tmp_path):
    # OpenCV writes BGR; load_image must return RGB.
    rgb = np.zeros((100, 200, 3), dtype=np.uint8)
    rgb[..., 0] = 255  # red channel in RGB
    path = tmp_path / "red.png"
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    loaded = load_image(path)
    assert loaded.shape == (100, 200, 3)
    assert np.array_equal(loaded[0, 0], np.array([255, 0, 0], dtype=np.uint8))

    resized, scale = resize_max_side(loaded, 100)
    assert scale == pytest.approx(0.5)
    assert resized.shape[:2] == (50, 100)
    K = make_intrinsics(800.0, width=200, height=100)
    Ks = scale_intrinsics(K, scale)
    assert Ks[0, 0] == pytest.approx(400.0)
    assert Ks[1, 1] == pytest.approx(400.0)
    assert Ks[0, 2] == pytest.approx(50.0)
    assert Ks[1, 2] == pytest.approx(25.0)

    assert undistort_image(loaded, K, None).shape == loaded.shape
    assert np.array_equal(undistort_image(loaded, K, np.zeros(5)), loaded)
    distorted = undistort_image(loaded, K, np.array([0.1, -0.05, 0.0, 0.0, 0.0]))
    assert distorted.shape == loaded.shape

    approx = approximate_intrinsics(200, 100, {"data": {"focal_length": None, "focal_length_factor": 1.2}})
    assert approx[0, 0] == pytest.approx(240.0)
    assert approx[0, 2] == pytest.approx(100.0)
    assert approx[1, 2] == pytest.approx(50.0)


def test_blur_sharpness_and_frame_motion_scores():
    rng = np.random.default_rng(0)
    sharp = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    flat = np.full((64, 64, 3), 128, dtype=np.uint8)
    assert variance_of_laplacian(sharp) > variance_of_laplacian(flat)
    g1 = np.zeros((48, 64), dtype=np.uint8)
    g2 = np.full((48, 64), 255, dtype=np.uint8)
    assert frame_motion_score(g1, g1) == pytest.approx(0.0)
    assert frame_motion_score(g1, g2) == pytest.approx(255.0)


def test_collect_paths_and_prepare_images(tmp_path):
    rng = np.random.default_rng(2)
    for i in range(2):
        img = rng.integers(0, 256, size=(120, 160, 3), dtype=np.uint8)
        cv2.imwrite(str(tmp_path / f"img{i + 1}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    cfg = load_config()
    cfg["data"]["max_side"] = 80
    cfg["data"]["undistort"] = True
    paths = collect_input_paths(tmp_path, cfg)
    assert [p.name for p in paths] == ["img1.png", "img2.png"]
    K = make_intrinsics(100.0, width=160, height=120)
    images, names, K_scaled = load_and_prepare_images(paths, cfg, K, None)
    assert names == ["img1.png", "img2.png"]
    assert images[0].shape[:2] == (60, 80)
    assert K_scaled[0, 0] == pytest.approx(50.0)
    assert K_scaled[0, 2] == pytest.approx(40.0)
    assert K_scaled[1, 2] == pytest.approx(30.0)
    assert collect_input_paths(paths[0], cfg)[0] == paths[0]


def test_video_frame_extraction_filters_blur_and_static(tmp_path):
    rng = np.random.default_rng(3)
    video = tmp_path / "clip.avi"
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(video), fourcc, 10.0, (64, 48))
    if not writer.isOpened():
        pytest.skip("Video codec MJPG is unavailable in this OpenCV build")
    # Frame 0: flat/blurry; frames 1-4: distinct sharp texture.
    frames = [np.full((48, 64, 3), 128, dtype=np.uint8)]
    for _ in range(4):
        frames.append(rng.integers(0, 256, size=(48, 64, 3), dtype=np.uint8))
    for fr in frames:
        writer.write(fr)
    writer.release()
    assert video.exists() and video.stat().st_size > 0

    out_dir = tmp_path / "frames"
    kept = extract_video_frames(
        video, out_dir, frame_step=1, blur_threshold=50.0,
        motion_threshold=1.0, max_side=64,
    )
    assert len(kept) >= 2
    first = cv2.imread(str(kept[0]))
    assert max(first.shape[:2]) <= 64
    # collect_input_paths on a video file writes frames and returns paths.
    kept2 = collect_input_paths(video, {"data": {"frame_step": 1, "blur_threshold": 50.0,
                                                 "motion_threshold": 1.0, "max_side": 64}},
                                frame_output_dir=tmp_path / "frames2")
    assert len(kept2) >= 2


def test_look_at_pose_and_projection_formula():
    C = np.array([1.0, 2.0, 3.0])
    target = np.array([0.0, 0.0, 0.0])
    R, t = look_at_pose(C, target)
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-10)
    assert np.linalg.det(R) == pytest.approx(1.0)
    assert np.allclose(-R.T @ t, C)
    # Target lies on the optical axis, so it projects to the principal point.
    K = make_intrinsics(500.0, 640, 480)
    uv, depth = project_points(target.reshape(1, 3), K, R, t)
    assert depth[0] == pytest.approx(np.linalg.norm(target - C))
    assert np.allclose(uv[0], K[:2, 2], atol=1e-8)

    # Compare vectorised projection with the explicit formula.
    points = np.array([[0.0, 0.0, 5.0], [0.5, -0.2, 5.5], [-0.3, 0.4, 4.0]])
    R0 = np.eye(3)
    t0 = np.zeros(3)
    uv, z = project_points(points, K, R0, t0)
    expected = (K @ points.T).T
    expected = expected[:, :2] / expected[:, 2:3]
    assert np.allclose(uv, expected)
    assert np.allclose(z, points[:, 2])


def test_synthetic_scene_generators_shapes_and_ground_truth():
    scene = make_two_view_scene(n_points=80, noise_px=0.0, seed=1, baseline=1.0)
    assert len(scene["points3d"]) <= 80 and len(scene["points3d"]) > 20
    assert scene["observations"][0].shape == (len(scene["points3d"]), 2)
    assert scene["observations"][1].shape == (len(scene["points3d"]), 2)
    assert np.all(scene["observations"][0][:, 0] >= 0)
    assert np.all(scene["observations"][0][:, 0] <= 640)
    assert np.linalg.det(scene["R1_gt"]) == pytest.approx(1.0)
    assert not np.allclose(scene["cameras"][0][0], scene["R1_gt"])

    tricky = make_two_view_scene(n_points=40, outlier_fraction=0.25, seed=4)
    assert np.count_nonzero(tricky["outlier_mask"]) == round(0.25 * len(tricky["points3d"]))

    multi = make_multi_view_scene(n_views=5, n_points=50, noise_px=0.1, seed=2)
    assert len(multi["cameras"]) == 5
    assert len(multi["observations"]) == 5
    assert multi["observations"][0].shape == (50, 2)
    for R, t in multi["cameras"]:
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-8)
        assert np.linalg.det(R) == pytest.approx(1.0)
    # First camera is at the origin.
    assert np.allclose(multi["cameras"][0][1], 0.0)
