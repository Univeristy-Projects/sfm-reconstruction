"""Tests for chessboard calibration, calibration I/O and feature/matching code."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from sfm.calibration import (
    calibrate_chessboard,
    load_calibration,
    save_calibration,
)
from sfm.config import load_config
from sfm.features import detect_all_features, detect_features
from sfm.matching import (
    hamming_distance_matrix,
    l2_distance_matrix,
    match_descriptors,
    match_image_pairs,
)
from sfm.synthetic import make_intrinsics


def test_calibration_save_load_roundtrip(tmp_path):
    K = make_intrinsics(650.0, 640, 480)
    dist = np.array([0.1, -0.05, 0.001, -0.002, 0.0])
    path = tmp_path / "calibration.json"
    save_calibration(path, K, dist, image_size=(640, 480), rms=0.25,
                     metadata={"used_images": ["a.png"]})
    cal = load_calibration(path)
    assert np.allclose(cal["K"], K)
    assert np.allclose(cal["distortion"], dist)
    assert cal["image_size"] == (640, 480)
    assert cal["rms_reprojection_error"] == pytest.approx(0.25)
    # Calibration JSON should be plain JSON text.
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["K"][0][0] == pytest.approx(650.0)


def test_load_calibration_from_middlebury_par(tmp_path):
    # Tiny synthetic par line with known K, R, t.
    K = make_intrinsics(500.0, 640, 480)
    R = np.eye(3)
    t = np.array([0.0, 0.0, 5.0])
    line = "frame1.png " + " ".join(
        f"{v:.8f}" for v in list(K.ravel()) + list(R.ravel()) + list(t)
    )
    par = tmp_path / "sample_par.txt"
    par.write_text(line + "\n", encoding="utf-8")
    cal = load_calibration(par)
    assert np.allclose(cal["K"], K)
    assert np.allclose(cal["distortion"], 0.0)


def _render_checkerboard_dataset(tmp_path, n_views=6):
    """Render a planar checkerboard viewed by a known camera for calibration test."""
    cols, rows = 9, 6
    square_px = 40
    square_size = 0.025
    board_w = (cols + 2) * square_px
    board_h = (rows + 2) * square_px
    board = np.full((board_h, board_w, 3), 255, dtype=np.uint8)
    for sy in range(rows + 1):
        for sx in range(cols + 1):
            x0 = (sx + 1) * square_px
            y0 = (sy + 1) * square_px
            if (sx + sy) % 2 == 0:
                board[y0:y0 + square_px, x0:x0 + square_px] = 0

    K_true = make_intrinsics(500.0, 640, 480)
    # Board image pixels -> physical board coordinates centred at inner grid.
    M = np.array(
        [
            [square_size / square_px, 0.0, -6.0 * square_size],
            [0.0, square_size / square_px, -4.5 * square_size],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    paths = []
    poses = [
        ([0.0, 0.0, 0.0], [0.0, 0.0, 0.50]),
        ([0.25, 0.0, 0.0], [0.0, 0.0, 0.52]),
        ([-0.22, 0.05, 0.0], [0.0, 0.0, 0.52]),
        ([0.0, 0.25, 0.0], [0.0, 0.0, 0.52]),
        ([0.05, -0.25, 0.0], [0.0, 0.0, 0.52]),
        ([0.18, 0.18, 0.1], [0.0, 0.0, 0.56]),
    ]
    for i, (rvec, tvec) in enumerate(poses[:n_views]):
        R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64))
        H = K_true @ np.column_stack([R[:, 0], R[:, 1], np.asarray(tvec)]) @ M
        img = cv2.warpPerspective(
            board, H, (640, 480), flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255),
        )
        p = tmp_path / f"board_{i}.png"
        cv2.imwrite(str(p), img)
        paths.append(p)
    return paths, K_true


def test_chessboard_calibration_on_synthetic_views(tmp_path):
    paths, K_true = _render_checkerboard_dataset(tmp_path)
    debug_dir = tmp_path / "debug"
    result = calibrate_chessboard(paths, pattern_size=(9, 6), square_size=0.025,
                                  save_debug_dir=debug_dir)
    assert len(result["used_images"]) >= 3
    assert result["K"].shape == (3, 3)
    assert result["distortion"].shape == (5,)
    assert result["rms_reprojection_error"] < 3.0
    assert 0.5 * K_true[0, 0] < result["K"][0, 0] < 1.5 * K_true[0, 0]
    assert len(list(debug_dir.glob("corners_*.png"))) == len(result["used_images"])
    with pytest.raises(RuntimeError):
        calibrate_chessboard(paths[:1], pattern_size=(9, 6))


def _textured_image(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.zeros((360, 480, 3), dtype=np.float32)
    # Random smooth blobs plus bright geometric shapes to yield SIFT/ORB keypoints.
    for _ in range(80):
        cx, cy = rng.integers(20, 460), rng.integers(20, 340)
        rx, ry = rng.integers(5, 35), rng.integers(5, 35)
        color = rng.uniform(0, 255, size=3)
        cv2.ellipse(base, (int(cx), int(cy)), (int(rx), int(ry)),
                    float(rng.uniform(0, 180)), 0, 360, color.tolist(), -1)
    for _ in range(30):
        p1 = tuple(int(v) for v in rng.integers(0, 480, size=2))
        p2 = tuple(int(v) for v in rng.integers(0, 480, size=2))
        p3 = tuple(int(v) for v in rng.integers(0, 360, size=2))
        p4 = tuple(int(v) for v in rng.integers(0, 360, size=2))
        color = tuple(int(v) for v in rng.integers(0, 255, size=3))
        cv2.line(base, (p1[0], p3[1]), (p2[0], p4[1]), color, 2)
    noise = rng.normal(0, 15, size=base.shape)
    img = np.clip(base + noise, 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(img, (0, 0), 0.8)


def test_sift_and_orb_feature_detection():
    img = _textured_image(5)
    cfg = load_config()
    kp_sift, desc_sift = detect_features(img, cfg)
    assert kp_sift.shape[1] == 2 and len(kp_sift) == len(desc_sift)
    assert len(kp_sift) > 20
    assert desc_sift.dtype == np.float32 and desc_sift.shape[1] == 128
    assert kp_sift[:, 0].min() >= 0 and kp_sift[:, 0].max() < 480
    assert kp_sift[:, 1].min() >= 0 and kp_sift[:, 1].max() < 360

    cfg_orb = load_config()
    cfg_orb["features"]["detector"] = "orb"
    cfg_orb["features"]["max_features"] = 500
    kp_orb, desc_orb = detect_features(img, cfg_orb)
    assert len(kp_orb) > 10 and len(kp_orb) == len(desc_orb)
    assert desc_orb.dtype == np.uint8 and desc_orb.shape[1] == 32
    assert len(kp_orb) <= 500

    kps, descs = detect_all_features([img, img], cfg_orb)
    assert len(kps) == 2 and len(descs) == 2
    # Blank image returns empty arrays with the right dimensions.
    blank_kp, blank_desc = detect_features(np.zeros((60, 80, 3), dtype=np.uint8), cfg)
    assert blank_kp.shape == (0, 2) and blank_desc.shape[0] == 0


def test_distance_matrices_l2_and_hamming():
    a = np.array([[1.0, 0.0], [0.0, 2.0]], dtype=np.float32)
    b = np.array([[0.0, 0.0], [0.0, 0.0]], dtype=np.float32)
    dist = l2_distance_matrix(a, b)
    assert dist.shape == (2, 2)
    assert np.allclose(dist[:, 0], [1.0, 2.0])

    # Hamming: 0b1010 vs 0b1001 differ in two bits.
    a_bits = np.array([[0b10101010]], dtype=np.uint8)
    b_bits = np.array([[0b10011001], [0b10101010]], dtype=np.uint8)
    h = hamming_distance_matrix(a_bits, b_bits)
    assert h.shape == (1, 2)
    assert h[0, 0] == 4
    assert h[0, 1] == 0


def test_match_descriptors_ratio_crosscheck_and_metric():
    desc1 = np.array(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32
    )
    desc2 = np.vstack([desc1, desc1 + 5.0]).astype(np.float32)
    matches = match_descriptors(desc1, desc2, ratio=0.8, cross_check=True, metric="l2")
    assert matches.shape == (3, 2)
    assert np.array_equal(matches, np.array([[0, 0], [1, 1], [2, 2]]))

    # Ratio test rejects an ambiguous query whose best and second-best are equal.
    q = np.array([[1.5, 0.0]], dtype=np.float32)
    ambiguous = np.array([[1.0, 0.0], [2.0, 0.0]], dtype=np.float32)
    assert match_descriptors(q, ambiguous, ratio=0.9, cross_check=False).shape == (0, 2)
    # Distances 0.5 vs 1.0 => ratio 0.5 accepted at 0.75, rejected at 0.4.
    separable = np.array([[1.0, 0.0], [2.5, 0.0]], dtype=np.float32)
    assert match_descriptors(q, separable, ratio=0.75, cross_check=False).shape == (1, 2)
    assert match_descriptors(q, separable, ratio=0.4, cross_check=False).shape == (0, 2)

    # Cross-check keeps a mutual match. Query 0 wants desc2[0], and query 1
    # also wants desc2[0] (checked below), so the non-mutual match is removed.
    d1 = np.array([[0.0, 0.0], [0.1, 0.0]], dtype=np.float32)
    d2 = np.array([[0.05, 0.0], [10.0, 0.0]], dtype=np.float32)
    without_cc = match_descriptors(d1, d2, ratio=0.95, cross_check=False)
    with_cc = match_descriptors(d1, d2, ratio=0.95, cross_check=True)
    assert len(with_cc) <= len(without_cc)
    assert [tuple(row) for row in with_cc] == [(0, 0)]

    # Make the second query strictly closer to desc2[0] so that desc2[0]'s
    # nearest query is 1; then (0,0) and (1,0) are not mutual, and only (1,0)
    # survives cross-checking.
    d1b = np.array([[0.10, 0.0], [0.0, 0.0]], dtype=np.float32)
    with_cc_b = match_descriptors(d1b, d2, ratio=0.95, cross_check=True)
    assert [tuple(row) for row in with_cc_b] == [(1, 0)]

    # ORB-style packed uint8 Hamming matching.
    orb1 = np.array([[0b00000000], [0b11111111]], dtype=np.uint8)
    orb2 = np.array([[0b00000000], [0b11111111], [0b01010101]], dtype=np.uint8)
    m = match_descriptors(orb1, orb2, ratio=0.8, cross_check=True, metric="hamming")
    assert m.tolist() == [[0, 0], [1, 1]]
    assert match_descriptors(np.zeros((0, 3), dtype=np.float32),
                             desc1, 0.75, True, "l2").shape == (0, 2)


def test_match_image_pairs_window_and_exhaustive():
    # Identical descriptor sets => each pair matches every feature.
    descs = [
        np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float32) + 0.01 * i
        for i in range(5)
    ]
    cfg = load_config()
    cfg["matching"]["window"] = 2
    cfg["matching"]["exhaustive"] = False
    pairs, info = match_image_pairs(descs, cfg)
    expected_window = {(i, j) for i in range(5) for j in range(i + 1, min(5, i + 3))}
    assert set(pairs.keys()) == expected_window
    assert info["matched_pairs"] == len(expected_window)
    for m in pairs.values():
        assert m.shape == (3, 2)

    cfg["matching"]["exhaustive"] = True
    pairs_all, info_all = match_image_pairs(descs, cfg)
    assert len(pairs_all) == 10
    assert info_all["matched_pairs"] == 10
