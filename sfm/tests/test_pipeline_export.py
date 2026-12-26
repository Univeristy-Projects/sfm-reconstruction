"""End-to-end pipeline tests, saved output checks and forbidden-API guard."""

from __future__ import annotations

import json
import re
from pathlib import Path

import cv2
import numpy as np
import pytest

from sfm.config import load_config
from sfm.io import load_and_prepare_images
from sfm.metrics import load_middlebury_par
from sfm.pipeline import run_reconstruction
from sfm.synthetic import make_two_view_scene

SFM_ROOT = Path(__file__).resolve().parents[1]
TEMPLE_DIR = SFM_ROOT / "data" / "templeRing"
TEMPLE_PAR = TEMPLE_DIR / "templeR_par.txt"


def test_no_forbidden_opencv_calls_in_main_pipeline():
    """The main package must not call ready-made geometry/matching APIs."""
    forbidden = [
        "findEssentialMat", "findFundamentalMat", "recoverPose",
        "triangulatePoints", "solvePnP", "BFMatcher", "FlannBasedMatcher",
    ]
    src_dir = SFM_ROOT / "src" / "sfm"
    violations = []
    for path in sorted(src_dir.glob("*.py")):
        text = path.read_text(encoding="utf-8")
        for token in forbidden:
            if token in text:
                violations.append(f"{path.name}: {token}")
    assert not violations, "Forbidden OpenCV API referenced: " + ", ".join(violations)


def test_pipeline_end_to_end_on_small_real_subset(tmp_path):
    if not TEMPLE_PAR.exists():
        pytest.skip("templeRing dataset is not present")
    par = load_middlebury_par(TEMPLE_PAR)
    K_raw = next(iter(par.values()))["K"]
    # Five consecutive angular views (high overlap) from templeRing.
    subset_names = [
        "templeR0040.png", "templeR0006.png", "templeR0007.png",
        "templeR0008.png", "templeR0009.png",
    ]
    paths = [TEMPLE_DIR / n for n in subset_names]
    if not all(p.exists() for p in paths):
        pytest.skip("templeRing images are not present")

    cfg = load_config(SFM_ROOT / "configs" / "templeRing.yaml")
    cfg["data"]["max_side"] = 480
    cfg["features"]["max_features"] = 2000
    cfg["matching"]["verification_max_iters"] = 300
    cfg["two_view"]["ransac_max_iters"] = 800
    cfg["two_view"]["homography_max_iters"] = 800
    cfg["pnp"]["ransac_max_iters"] = 800
    cfg["bundle_adjustment"]["local_window"] = 3
    cfg["bundle_adjustment"]["global_every"] = 100
    cfg["bundle_adjustment"]["max_nfev"] = 25

    images, names, K = load_and_prepare_images(paths, cfg, K_raw, None)
    assert K[0, 0] == pytest.approx(K_raw[0, 0] * (480.0 / 640.0))
    result = run_reconstruction(
        images, names, K, cfg,
        output_dir=tmp_path, source="templeRing_test_subset",
        extra_dataset_meta={
            "motion_type": "ring orbit test subset",
            "lighting": "studio",
            "texture": "plaster temple",
        },
        gt_par=par, save_outputs=True, ba_mode="full",
    )
    metrics = result["metrics"]
    assert result["success"] is True
    assert metrics["success"] is True
    assert metrics["num_images"] == 5
    assert metrics["registered_images"] >= 4
    assert metrics["registered_ratio"] >= 0.8
    assert metrics["num_points"] > 20
    assert metrics["reprojection_after_ba"]["mean"] < 2.0
    assert metrics["initial_pair"]["n_inliers"] >= 50
    assert metrics["pnp"]["n_accepted"] == metrics["registered_images"] - 2
    assert metrics["ground_truth"]["evaluated_cameras"] >= 4
    # Acceptance thresholds are tested on the full 47-view run; this reduced
    # 5-view smoke test only checks that GT evaluation runs and is sane.
    assert metrics["ground_truth"]["rotation_error_median_deg"] < 10.0
    assert "templeRing_test_subset" in metrics["dataset"]["source"]

    # All required section 6.8 outputs exist on disk.
    for filename in [
        "points.ply", "cameras.json", "metrics.json", "config_used.yaml",
        "match_visualization.png", "reconstruction_3d.png",
        "reprojection_histogram.png",
    ]:
        path = tmp_path / filename
        assert path.exists() and path.stat().st_size > 0, filename
    saved_metrics = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert saved_metrics["registered_images"] == metrics["registered_images"]
    ply_lines = (tmp_path / "points.ply").read_text(encoding="utf-8").splitlines()
    vertex_line = [l for l in ply_lines if l.startswith("element vertex")][0]
    n_vertices = int(vertex_line.split()[-1])
    assert n_vertices == metrics["num_points"]
    cameras_payload = json.loads((tmp_path / "cameras.json").read_text(encoding="utf-8"))
    assert len(cameras_payload["cameras"]) == metrics["registered_images"]
    assert cv2.imread(str(tmp_path / "reconstruction_3d.png")) is not None


def test_pipeline_failure_path_reports_stage_and_saves_outputs(tmp_path):
    # Uniform blank images yield no features/matches -> clean failure at matching.
    images = [np.full((80, 100, 3), 128, dtype=np.uint8) for _ in range(2)]
    names = ["blank1.png", "blank2.png"]
    cfg = load_config(SFM_ROOT / "configs" / "templeRing.yaml")
    cfg["data"]["max_side"] = 100
    K = np.array([[100.0, 0.0, 50.0], [0.0, 100.0, 40.0], [0.0, 0.0, 1.0]])
    out_dir = tmp_path / "failure"
    result = run_reconstruction(
        images, names, K, cfg, output_dir=out_dir, source="blank_failure_test",
        extra_dataset_meta={"motion_type": "none", "lighting": "flat", "texture": "none"},
        gt_par=None, save_outputs=True, ba_mode="full",
    )
    assert result["success"] is False
    metrics = result["metrics"]
    assert metrics["success"] is False
    assert metrics["failure_stage"] == "matching"
    assert "No descriptor matches" in metrics["failure_reason"]
    assert metrics["feature_counts"]["total"] == 0
    assert metrics["registered_images"] == 0
    assert metrics["num_matches_total"] == 0
    assert (out_dir / "metrics.json").exists()
    assert (out_dir / "points.ply").exists()
    assert (out_dir / "cameras.json").exists()


def test_pipeline_verification_failure_metrics_are_present():
    # Two textured but unrelated images: geometric verification should keep no
    # pair; either matching/verification fails with useful stage evidence.
    rng = np.random.default_rng(0)
    images = [
        cv2.GaussianBlur(rng.integers(0, 256, size=(240, 320, 3), dtype=np.uint8),
                         (0, 0), 1.0)
        for _ in range(2)
    ]
    names = ["noise1.png", "noise2.png"]
    cfg = load_config(SFM_ROOT / "configs" / "templeRing.yaml")
    cfg["data"]["max_side"] = 320
    cfg["features"]["max_features"] = 300
    cfg["matching"]["verification_max_iters"] = 100
    K = np.array([[300.0, 0.0, 160.0], [0.0, 300.0, 120.0], [0.0, 0.0, 1.0]])
    result = run_reconstruction(
        images, names, K, cfg, output_dir=None, source="unrelated_noise_test",
        extra_dataset_meta={}, gt_par=None, save_outputs=False, ba_mode="none",
    )
    metrics = result["metrics"]
    if result["success"]:
        # Extremely unlikely, but if random noise somehow initializes, the
        # metrics must still have consistent fields.
        assert metrics["registered_images"] >= 2
    else:
        assert metrics["failure_stage"] in (
            "matching", "match_verification", "tracks", "initial_pair",
            "two_view_triangulation",
        )
        assert "feature_counts" in metrics
        assert "match_verification" in metrics
        assert "timings" in metrics
