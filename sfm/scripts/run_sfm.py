"""Run the incremental SfM pipeline on an image folder, image list or video.

Examples
--------
# Main templeRing reconstruction using its camera file and ground truth:
python sfm/scripts/run_sfm.py \
    --config sfm/configs/templeRing.yaml \
    --source sfm/data/templeRing \
    --calibration sfm/data/templeRing/templeR_par.txt \
    --gt-par sfm/data/templeRing/templeR_par.txt \
    --output-dir sfm/results/templeRing_main

# New images with a chessboard calibration JSON:
python sfm/scripts/run_sfm.py --source path/to/images \
    --calibration sfm/results/calibration.json \
    --output-dir sfm/results/my_scene

# New phone video (frames are sampled/filtered into <video>_frames/):
python sfm/scripts/run_sfm.py --source path/to/video.mp4 \
    --calibration sfm/results/calibration.json \
    --output-dir sfm/results/my_video
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
SRC_DIR = SCRIPT_DIR.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sfm.calibration import load_calibration  # noqa: E402
from sfm.config import load_config, set_seed  # noqa: E402
from sfm.io import (  # noqa: E402
    approximate_intrinsics,
    collect_input_paths,
    load_and_prepare_images,
    load_image,
)
from sfm.metrics import load_middlebury_par  # noqa: E402
from sfm.pipeline import run_reconstruction  # noqa: E402


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Incremental Structure from Motion pipeline."
    )
    parser.add_argument(
        "--source", required=True,
        help="Image directory, single image, or video file.",
    )
    parser.add_argument(
        "--config", default=None,
        help="YAML config path (default: packaged configs/default.yaml).",
    )
    parser.add_argument(
        "--calibration", default=None,
        help="Calibration JSON from calibrate.py or a Middlebury *_par.txt file.",
    )
    parser.add_argument(
        "--gt-par", default=None,
        help="Middlebury *_par.txt ground truth for error evaluation.",
    )
    parser.add_argument(
        "--output-dir", default=None,
        help="Output directory (overrides output.dir from config).",
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed override.")
    parser.add_argument(
        "--detector", choices=["sift", "orb"], default=None,
        help="Feature detector override (default: sift).",
    )
    parser.add_argument("--max-side", type=int, default=None, help="Max image side.")
    parser.add_argument(
        "--max-features", type=int, default=None,
        help="Maximum features per image.",
    )
    parser.add_argument(
        "--ratio", type=float, default=None,
        help="Lowe ratio-test threshold.",
    )
    parser.add_argument(
        "--window", type=int, default=None,
        help="Number of following images to match when not exhaustive.",
    )
    parser.add_argument(
        "--exhaustive", action="store_true", default=None,
        help="Match every image pair.",
    )
    parser.add_argument(
        "--ransac-threshold", type=float, default=None,
        help="Fundamental-matrix RANSAC Sampson threshold in pixels.",
    )
    parser.add_argument(
        "--ba-mode", choices=["full", "final", "none"], default=None,
        help="Bundle-adjustment mode: local+global, final global only, or none.",
    )
    parser.add_argument(
        "--no-undistort", action="store_true", default=False,
        help="Skip lens undistortion even if calibration contains distortion.",
    )
    parser.add_argument(
        "--frame-step", type=int, default=None,
        help="Video frame sampling step.",
    )
    parser.add_argument(
        "--blur-threshold", type=float, default=None,
        help="Minimum variance of Laplacian for video frames.",
    )
    parser.add_argument(
        "--motion-threshold", type=float, default=None,
        help="Minimum motion score to keep a video frame.",
    )
    parser.add_argument(
        "--frame-output-dir", default=None,
        help="Where extracted video frames are saved.",
    )
    parser.add_argument(
        "--motion-type", default="unknown",
        help="Report metadata: camera motion description.",
    )
    parser.add_argument(
        "--lighting", default="unknown",
        help="Report metadata: lighting description.",
    )
    parser.add_argument(
        "--texture", default="unknown",
        help="Report metadata: scene texture description.",
    )
    parser.add_argument(
        "--quiet", action="store_true",
        help="Only log warnings and errors.",
    )
    return parser


def apply_overrides(cfg: Dict[str, Any], args: argparse.Namespace) -> None:
    """Apply non-None command-line options onto a loaded config in place."""
    if args.seed is not None:
        cfg["seed"] = int(args.seed)
    if args.max_side is not None:
        cfg.setdefault("data", {})["max_side"] = int(args.max_side)
    if args.no_undistort:
        cfg.setdefault("data", {})["undistort"] = False
    if args.frame_step is not None:
        cfg.setdefault("data", {})["frame_step"] = int(args.frame_step)
    if args.blur_threshold is not None:
        cfg.setdefault("data", {})["blur_threshold"] = float(args.blur_threshold)
    if args.motion_threshold is not None:
        cfg.setdefault("data", {})["motion_threshold"] = float(args.motion_threshold)
    if args.detector is not None:
        cfg.setdefault("features", {})["detector"] = args.detector
    if args.max_features is not None:
        cfg.setdefault("features", {})["max_features"] = int(args.max_features)
    if args.ratio is not None:
        cfg.setdefault("matching", {})["ratio"] = float(args.ratio)
    if args.window is not None:
        cfg.setdefault("matching", {})["window"] = int(args.window)
    if args.exhaustive is not None:
        cfg.setdefault("matching", {})["exhaustive"] = bool(args.exhaustive)
    if args.ransac_threshold is not None:
        cfg.setdefault("two_view", {})["ransac_threshold_px"] = float(args.ransac_threshold)
    if args.ba_mode is not None:
        cfg.setdefault("bundle_adjustment", {})["mode"] = args.ba_mode
    if args.output_dir is not None:
        cfg.setdefault("output", {})["dir"] = args.output_dir


def resolve_calibration(
    args: argparse.Namespace,
    paths: Sequence[Path],
    cfg: Dict[str, Any],
) -> tuple[Any, Optional[Any]]:
    """Return ``(K, distortion)`` from calibration file, GT par, or approximate."""
    if args.calibration is not None:
        cal = load_calibration(args.calibration)
        return cal["K"], cal["distortion"]
    if args.gt_par is not None:
        # A Middlebury par file also contains K; use it so --gt-par alone is
        # enough for the bundled datasets.
        cal = load_calibration(args.gt_par)
        return cal["K"], cal["distortion"]
    first = load_image(paths[0])
    h, w = first.shape[:2]
    return approximate_intrinsics(w, h, cfg), None


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    cfg = load_config(args.config)
    apply_overrides(cfg, args)
    set_seed(int(cfg.get("seed", 0)))

    source = Path(args.source)
    if not source.exists():
        parser.error(f"Source does not exist: {source}")
    frame_output_dir = (
        Path(args.frame_output_dir) if args.frame_output_dir is not None else None
    )
    if source.is_dir() and args.frame_output_dir is not None:
        # For directories the argument is unused; keep images as-is.
        frame_output_dir = None
    paths = collect_input_paths(source, cfg, frame_output_dir=frame_output_dir)
    K_raw, dist = resolve_calibration(args, paths, cfg)
    images, names, K = load_and_prepare_images(paths, cfg, K_raw, dist)

    gt_par = load_middlebury_par(args.gt_par) if args.gt_par is not None else None
    output_dir = args.output_dir
    if output_dir is None:
        output_dir = cfg.get("output", {}).get("dir", "results")

    extra_meta: Dict[str, Any] = {
        "motion_type": str(args.motion_type),
        "lighting": str(args.lighting),
        "texture": str(args.texture),
        "image_names": list(names),
    }
    logging.getLogger(__name__).info(
        "Loaded %d images, K=[[%.2f, %.4f, %.2f], [%.4f, %.2f, %.2f], [%.4f, %.4f, %.2f]]",
        len(images), K[0, 0], K[0, 1], K[0, 2],
        K[1, 0], K[1, 1], K[1, 2], K[2, 0], K[2, 1], K[2, 2],
    )
    result = run_reconstruction(
        images,
        names,
        K,
        cfg,
        output_dir=output_dir,
        source=str(args.source),
        extra_dataset_meta=extra_meta,
        gt_par=gt_par,
        save_outputs=True,
    )
    metrics = result["metrics"]
    summary_keys = [
        "success", "failure_stage", "failure_reason",
        "registered_images", "num_images", "registered_ratio",
        "num_points", "mean_track_length",
        "reprojection_before_ba", "reprojection_after_ba",
        "ransac_inlier_ratio", "initial_pair", "timings", "outputs",
        "ground_truth",
    ]
    summary = {k: metrics.get(k) for k in summary_keys if k in metrics}
    print(json.dumps(summary, indent=2, default=str))
    if output_dir:
        print(f"Outputs written to {Path(output_dir)}")
        print(f"Metrics file: {Path(output_dir) / 'metrics.json'}")
    return 0 if metrics.get("success") else 1


if __name__ == "__main__":
    raise SystemExit(main())
