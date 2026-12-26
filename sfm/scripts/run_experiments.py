"""Reproduce all SfM experiments and write CSV tables and plots.

Every experiment setting is run with at least three seeds (defined in
``configs/experiments.yaml``). Each run is saved immediately as a self-contained
JSON record under ``results/experiments/runs/<experiment>/``; CSV tables and
plots are aggregated only from those saved records. Existing records are reused
unless ``--force`` is given, so interrupted runs can be resumed safely.

Examples
--------
python sfm/scripts/run_experiments.py --config sfm/configs/experiments.yaml
python sfm/scripts/run_experiments.py --aggregate-only   # rebuild tables/plots
python sfm/scripts/run_experiments.py --only failure_cases --seeds 0 --force
"""

from __future__ import annotations

import os

# Keep each parallel worker single-threaded for native math libraries. This
# must run before NumPy/OpenCV/SciPy are imported to take effect reliably.
for _env_name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_env_name] = "1"

import argparse
import csv
import json
import logging
import math
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
SFM_ROOT = SCRIPT_DIR.parent
SRC_DIR = SFM_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sfm.config import load_config, merge_config, set_seed  # noqa: E402
from sfm.export import numpy_to_builtin  # noqa: E402
from sfm.io import collect_input_paths, load_and_prepare_images, load_image  # noqa: E402
from sfm.matching import match_descriptors  # noqa: E402
from sfm.metrics import load_middlebury_par  # noqa: E402
from sfm.pipeline import run_reconstruction  # noqa: E402

logger = logging.getLogger(__name__)

NUMERIC_ROW_COLUMNS = [
    "feature_median",
    "verified_pairs_kept",
    "tracks_count",
    "registered_images",
    "registered_ratio",
    "num_points",
    "mean_track_length",
    "matches_total",
    "matches_verified",
    "ransac_inlier_ratio",
    "reproj_before_mean",
    "reproj_after_mean",
    "reproj_after_median",
    "reproj_after_rmse",
    "gt_position_rmse",
    "gt_rotation_error_mean_deg",
    "gt_rotation_error_median_deg",
    "gt_translation_direction_error_mean_deg",
    "runtime_total_s",
]

ROW_COLUMNS = [
    "experiment",
    "setting",
    "seed",
    "dataset",
    "success",
    "failure_stage",
    "failure_reason",
    "features_total",
    "feature_median",
    "verified_pairs_input",
    "verified_pairs_kept",
    "tracks_count",
    "registered_images",
    "num_images",
    "registered_ratio",
    "num_points",
    "mean_track_length",
    "matches_total",
    "matches_verified",
    "ransac_inlier_ratio",
    "reproj_before_mean",
    "reproj_after_mean",
    "reproj_after_median",
    "reproj_after_rmse",
    "gt_evaluated",
    "gt_position_rmse",
    "gt_rotation_error_mean_deg",
    "gt_rotation_error_median_deg",
    "gt_translation_direction_error_mean_deg",
    "runtime_total_s",
    "detector",
    "ratio",
    "ransac_threshold_px",
    "ba_mode",
    "notes",
]


def _resolve_path(value: str | Path, base: Path = SFM_ROOT) -> Path:
    p = Path(value)
    if not p.is_absolute():
        p = base / p
    return p.resolve()


def _safe_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return f


def _apply_blur(images: List[np.ndarray], params: Dict[str, Any], seed: int) -> List[np.ndarray]:
    sigma = float(params.get("sigma", 5.0))
    return [cv2.GaussianBlur(im, (0, 0), sigma) for im in images]


def _apply_weak_texture(
    images: List[np.ndarray], params: Dict[str, Any], seed: int
) -> List[np.ndarray]:
    scale = float(params.get("scale", 0.25))
    sigma = float(params.get("blur_sigma", 2.0))
    contrast = float(params.get("contrast", 0.35))
    out: List[np.ndarray] = []
    for im in images:
        h, w = im.shape[:2]
        small = cv2.resize(
            im, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
        up = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        up = cv2.GaussianBlur(up, (0, 0), sigma)
        up = np.clip(up.astype(np.float32) * contrast, 0, 255).astype(np.uint8)
        out.append(up)
    return out


def _apply_poor_light(
    images: List[np.ndarray], params: Dict[str, Any], seed: int
) -> List[np.ndarray]:
    gain = float(params.get("gain", 0.30))
    noise = float(params.get("noise_sigma", 5.0))
    rng = np.random.default_rng(int(seed))
    out: List[np.ndarray] = []
    for im in images:
        x = im.astype(np.float32) * gain + rng.normal(0.0, noise, size=im.shape)
        out.append(np.clip(x, 0, 255).astype(np.uint8))
    return out


def _apply_moving_object(
    images: List[np.ndarray], params: Dict[str, Any], seed: int
) -> List[np.ndarray]:
    size = int(params.get("patch_size", 220))
    contrast = float(params.get("contrast", 1.0))
    rng = np.random.default_rng(int(seed))
    patch = (rng.random((size, size, 3)) * 255.0).astype(np.float32)
    patch = cv2.GaussianBlur(patch, (0, 0), 1.0)
    patch = np.clip((patch - 127.5) * contrast + 127.5, 0, 255).astype(np.uint8)
    out: List[np.ndarray] = []
    n = len(images)
    for i, im in enumerate(images):
        h, w = im.shape[:2]
        s = min(size, h, w)
        p = patch[:s, :s]
        phase = 2.0 * np.pi * i / max(1, n - 1)
        x = int(round((w - s) * (0.5 + 0.38 * np.sin(phase))))
        y = int(round((h - s) * (0.5 + 0.38 * np.cos(phase))))
        cp = im.copy()
        cp[y:y + s, x:x + s] = p
        out.append(cp)
    return out


def _make_planar_views(
    base_image: np.ndarray,
    K_base: np.ndarray,
    params: Dict[str, Any],
    n_views: int,
) -> Tuple[List[np.ndarray], np.ndarray, str]:
    """Render homography-warped views of a planar textured wall.

    Camera i has orientation I and centre C_i relative to the base camera; the
    wall is the plane ``n^T X = d`` with normal ``n=(0,0,1)``. Therefore the
    world-to-camera map on the plane is ``A_i = I - C_i n^T / d`` and the
    homography from the base image (intrinsics K_base) to output view i
    (intrinsics K_eff = zoom * K_base) is ``K_eff A_i K_base^-1``.
    """
    zoom = float(params.get("zoom", 1.4))
    tx = float(params.get("tx", 0.25))
    ty = float(params.get("ty", 0.05))
    d = float(params.get("plane_distance", 5.0))
    K_eff = np.asarray(K_base, dtype=np.float64).copy()
    K_eff[0, 0] *= zoom
    K_eff[1, 1] *= zoom
    K_base_inv = np.linalg.inv(np.asarray(K_base, dtype=np.float64))
    h, w = base_image.shape[:2]
    n = np.array([0.0, 0.0, 1.0])
    views: List[np.ndarray] = []
    for i in range(n_views):
        u = -1.0 + 2.0 * i / max(1, n_views - 1)
        C = np.array([tx * u, ty * math.sin(math.pi * u), 0.0])
        A = np.eye(3) - np.outer(C, n) / d
        H = K_eff @ A @ K_base_inv
        warped = cv2.warpPerspective(
            base_image, H, (w, h), flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        views.append(warped)
    return views, K_eff, "flat_wall"


def _make_rotation_views(
    base_image: np.ndarray,
    K_base: np.ndarray,
    params: Dict[str, Any],
    n_views: int,
) -> Tuple[List[np.ndarray], np.ndarray, str]:
    """Render homography-warped views of pure camera rotation about its centre.

    All cameras share the same centre, so view i is related to the base image
    by the infinite homography ``H_i = K_eff R_i K_base^-1``. No 3D translation
    exists and the essential matrix baseline is zero.
    """
    zoom = float(params.get("zoom", 1.5))
    yaw_deg = float(params.get("yaw_deg", 3.0))
    pitch_deg = float(params.get("pitch_deg", 0.0))
    K_eff = np.asarray(K_base, dtype=np.float64).copy()
    K_eff[0, 0] *= zoom
    K_eff[1, 1] *= zoom
    K_base_inv = np.linalg.inv(np.asarray(K_base, dtype=np.float64))
    h, w = base_image.shape[:2]
    views: List[np.ndarray] = []
    for i in range(n_views):
        u = -1.0 + 2.0 * i / max(1, n_views - 1)
        yaw = math.radians(yaw_deg * u)
        pitch = math.radians(pitch_deg * u)
        cy, sy = math.cos(yaw), math.sin(yaw)
        cx, sx = math.cos(pitch), math.sin(pitch)
        Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
        Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
        R = Ry @ Rx
        H = K_eff @ R @ K_base_inv
        warped = cv2.warpPerspective(
            base_image, H, (w, h), flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        views.append(warped)
    return views, K_eff, "pure_rotation"


def _run_task_impl(task: Dict[str, Any]) -> Dict[str, Any]:
    """Worker entry point: execute one saved experiment run."""
    cv2.setNumThreads(1)
    exp_cfg = task["exp_cfg"]
    experiment = str(task["experiment"])
    setting = str(task["setting"])
    seed = int(task["seed"])
    cfg = merge_config(task["config"], {})
    cfg["seed"] = seed
    set_seed(seed)
    dataset_spec = task["dataset_spec"]
    failure_spec = task.get("failure_spec", {})
    mode = str(dataset_spec.get("mode", "temple"))
    data_root = Path(task["data_root"])

    t0 = time.perf_counter()
    if mode == "temple":
        source_dir = _resolve_path(dataset_spec["source"], data_root)
        par_path = _resolve_path(dataset_spec["par"], data_root)
        par = load_middlebury_par(par_path)
        K_raw = next(iter(par.values()))["K"]
        paths = collect_input_paths(source_dir, cfg)
        images, names, K = load_and_prepare_images(paths, cfg, K_raw, None)
        gt_par: Optional[Dict[str, Any]] = par
        metadata = dict(dataset_spec.get("metadata", {}))
        source_label = str(dataset_spec.get("label", "templeRing"))
        extra_meta = dict(metadata)
    elif mode == "failure_arc":
        par_path = _resolve_path(failure_spec["par"], data_root)
        par = load_middlebury_par(par_path)
        K_raw = next(iter(par.values()))["K"]
        source_dir = _resolve_path(failure_spec["source"], data_root)
        names_list = list(failure_spec["image_names"])
        paths = [source_dir / n for n in names_list]
        images, names, K = load_and_prepare_images(paths, cfg, K_raw, None)
        kind = str(dataset_spec["kind"])
        params = dict(dataset_spec.get("params", {}))
        transform_seed = int(failure_spec.get("transform_seed", 2026))
        if kind == "blur":
            images = _apply_blur(images, params, transform_seed)
        elif kind == "weak_texture":
            images = _apply_weak_texture(images, params, transform_seed)
        elif kind == "poor_light":
            images = _apply_poor_light(images, params, transform_seed)
        elif kind == "moving_object":
            images = _apply_moving_object(images, params, transform_seed)
        else:
            raise ValueError(f"Unknown failure transform kind: {kind}")
        uses_gt = bool(dataset_spec.get("uses_gt", True))
        gt_par = par if uses_gt else None
        extra_meta = dict(failure_spec.get("metadata", {}))
        extra_meta.update(dataset_spec.get("metadata", {}))
        extra_meta["failure_case"] = setting
        extra_meta["transform_kind"] = kind
        extra_meta["transform_params"] = params
        extra_meta["transform_seed"] = transform_seed
        extra_meta["subset_image_names"] = names_list
        source_label = f"derived_proxy:{setting}:templeRing_arc12"
    elif mode in ("synthetic_flat_wall", "synthetic_pure_rotation"):
        par_path = _resolve_path(failure_spec["par"], data_root)
        par = load_middlebury_par(par_path)
        K_raw = next(iter(par.values()))["K"]
        source_dir = _resolve_path(failure_spec["source"], data_root)
        base_name = str(failure_spec.get("base_image", failure_spec["image_names"][0]))
        base_path = source_dir / base_name
        base_list, base_names, K_base = load_and_prepare_images(
            [base_path], cfg, K_raw, None
        )
        base_image = base_list[0]
        params = dict(dataset_spec.get("params", {}))
        n_views = int(params.get("n_views", failure_spec.get("n_synthetic_views", 12)))
        if mode == "synthetic_flat_wall":
            images, K, label = _make_planar_views(base_image, K_base, params, n_views)
        else:
            images, K, label = _make_rotation_views(base_image, K_base, params, n_views)
        names = [f"{setting}_{i:04d}.png" for i in range(len(images))]
        gt_par = None
        extra_meta = dict(failure_spec.get("metadata", {}))
        extra_meta.update(dataset_spec.get("metadata", {}))
        extra_meta["failure_case"] = setting
        extra_meta["transform_kind"] = label
        extra_meta["transform_params"] = params
        extra_meta["base_image"] = base_name
        extra_meta["synthetic_views"] = len(images)
        source_label = f"synthetic_proxy:{setting}:warped_templeR0007"
    else:
        raise ValueError(f"Unknown dataset mode: {mode}")

    metadata_prep_seconds = time.perf_counter() - t0
    result = run_reconstruction(
        images,
        names,
        K,
        cfg,
        output_dir=None,
        source=source_label,
        extra_dataset_meta=extra_meta,
        gt_par=gt_par,
        save_outputs=False,
    )
    metrics = numpy_to_builtin(result["metrics"])
    metrics["dataset"]["preparation_seconds"] = float(metadata_prep_seconds)
    record = {
        "experiment": experiment,
        "setting": setting,
        "seed": seed,
        "config": numpy_to_builtin(cfg),
        "metrics": metrics,
    }
    return record


def run_task(task: Dict[str, Any]) -> Dict[str, Any]:
    """Run one task and return a JSON-serializable record."""
    try:
        return _run_task_impl(task)
    except Exception:
        logger.error(
            "Task failed: %s/%s seed=%d\n%s",
            task.get("experiment"), task.get("setting"), task.get("seed"),
            traceback.format_exc(),
        )
        return {
            "experiment": task["experiment"],
            "setting": task["setting"],
            "seed": int(task["seed"]),
            "error": traceback.format_exc(),
            "metrics": {
                "success": False,
                "failure_stage": "worker_exception",
                "failure_reason": traceback.format_exc(limit=2),
            },
        }


def _build_tasks(
    exp_cfg: Dict[str, Any],
    base_cfg: Dict[str, Any],
    sfm_root: Path,
    selected_groups: Optional[set[str]],
    seed_filter: Optional[set[int]],
) -> List[Dict[str, Any]]:
    seeds = [int(s) for s in exp_cfg.get("seeds", [0, 1, 2])]
    if seed_filter is not None:
        seeds = [s for s in seeds if s in seed_filter]
    data_root = sfm_root
    tasks: List[Dict[str, Any]] = []
    for group, gcfg in exp_cfg.get("experiments", {}).items():
        if selected_groups is not None and group not in selected_groups:
            continue
        dataset_name = str(gcfg.get("dataset", "temple"))
        for setting_spec in gcfg.get("settings", []):
            setting_name = str(setting_spec["name"])
            for seed in seeds:
                overrides: Dict[str, Any] = {}
                overrides = merge_config(overrides, gcfg.get("base_overrides", {}))
                overrides = merge_config(overrides, setting_spec.get("overrides", {}))
                cfg = merge_config(base_cfg, overrides)
                cfg["seed"] = seed
                task: Dict[str, Any] = {
                    "experiment": group,
                    "setting": setting_name,
                    "seed": seed,
                    "config": cfg,
                    "data_root": str(data_root),
                    "exp_cfg": exp_cfg,
                }
                if dataset_name == "temple":
                    ds = dict(exp_cfg.get("dataset", {}))
                    ds["mode"] = "temple"
                    task["dataset_spec"] = ds
                    task["failure_spec"] = {}
                elif dataset_name == "failure":
                    failure_spec = dict(exp_cfg.get("failure_dataset", {}))
                    kind = str(setting_spec.get("kind", ""))
                    ds = {
                        "mode": "failure_arc",
                        "kind": kind,
                        "params": dict(setting_spec.get("params", {})),
                        "metadata": dict(setting_spec.get("metadata", {})),
                        "uses_gt": bool(setting_spec.get("uses_gt", True)),
                    }
                    if kind == "flat_wall":
                        ds["mode"] = "synthetic_flat_wall"
                    elif kind == "pure_rotation":
                        ds["mode"] = "synthetic_pure_rotation"
                    task["dataset_spec"] = ds
                    task["failure_spec"] = failure_spec
                else:
                    raise ValueError(f"Unknown dataset reference: {dataset_name}")
                tasks.append(task)
    return tasks


def _record_path(runs_dir: Path, experiment: str, setting: str, seed: int) -> Path:
    return runs_dir / experiment / f"{setting}_seed{seed}.json"


def _row_from_record(record: Dict[str, Any]) -> Dict[str, Any]:
    metrics = record.get("metrics", {}) or {}
    dataset = metrics.get("dataset", {}) or {}
    config = record.get("config", {}) or {}
    config_summary = metrics.get("config_summary", {}) or {}
    success = bool(metrics.get("success", False))
    gt = metrics.get("ground_truth", {}) or {}
    before = metrics.get("reprojection_before_ba", {}) or {}
    after = metrics.get("reprojection_after_ba", {}) or {}
    match_ver = metrics.get("match_verification", {}) or {}
    feature_counts = metrics.get("feature_counts", {}) or {}
    tracks_stats = metrics.get("tracks", {}) or {}
    timings = metrics.get("timings", {}) or {}

    # Failed early runs carry placeholder zeros from the failure stub; do not
    # report those as real zero-error measurements.
    def _check_val(v: Any) -> Any:
        return _safe_float(v) if success else None

    reproj_before_mean = _check_val(before.get("mean"))
    reproj_after_mean = _check_val(after.get("mean"))
    reproj_after_median = _check_val(after.get("median"))
    reproj_after_rmse = _check_val(after.get("rmse"))
    ransac_ratio = _check_val(metrics.get("ransac_inlier_ratio"))
    num_points = metrics.get("num_points") if success else None
    mean_track = _check_val(metrics.get("mean_track_length"))
    matches_verified = match_ver.get("matches_after", metrics.get("num_matches_verified"))
    if not success and not match_ver:
        matches_verified = None
    notes_parts = []
    if dataset.get("provenance"):
        notes_parts.append(str(dataset["provenance"]))
    if not success and metrics.get("failure_reason"):
        notes_parts.append(str(metrics.get("failure_reason")))
    init_stats = metrics.get("initial_pair_stats")
    if init_stats:
        notes_parts.append("initial_pair_stats=" + json.dumps(init_stats, sort_keys=True))
    return {
        "experiment": record.get("experiment"),
        "setting": record.get("setting"),
        "seed": record.get("seed"),
        "dataset": dataset.get("source", ""),
        "success": success,
        "failure_stage": metrics.get("failure_stage"),
        "failure_reason": metrics.get("failure_reason"),
        "features_total": feature_counts.get("total"),
        "feature_median": feature_counts.get("median"),
        "verified_pairs_input": match_ver.get("pairs_input"),
        "verified_pairs_kept": match_ver.get("pairs_kept"),
        "tracks_count": tracks_stats.get("n_tracks"),
        "registered_images": metrics.get("registered_images"),
        "num_images": metrics.get("num_images"),
        "registered_ratio": _safe_float(metrics.get("registered_ratio")),
        "num_points": num_points,
        "mean_track_length": mean_track,
        "matches_total": metrics.get("num_matches_total"),
        "matches_verified": matches_verified,
        "ransac_inlier_ratio": ransac_ratio,
        "reproj_before_mean": reproj_before_mean,
        "reproj_after_mean": reproj_after_mean,
        "reproj_after_median": reproj_after_median,
        "reproj_after_rmse": reproj_after_rmse,
        "gt_evaluated": gt.get("evaluated_cameras") if success else None,
        "gt_position_rmse": _check_val(gt.get("position_rmse")),
        "gt_rotation_error_mean_deg": _check_val(gt.get("rotation_error_mean_deg")),
        "gt_rotation_error_median_deg": _check_val(gt.get("rotation_error_median_deg")),
        "gt_translation_direction_error_mean_deg": _check_val(
            gt.get("translation_direction_error_mean_deg")
        ),
        "runtime_total_s": _safe_float(timings.get("total")),
        "detector": config_summary.get("detector", config.get("features", {}).get("detector")),
        "ratio": config_summary.get("ratio", config.get("matching", {}).get("ratio")),
        "ransac_threshold_px": config_summary.get(
            "ransac_threshold_px", config.get("two_view", {}).get("ransac_threshold_px")
        ),
        "ba_mode": config_summary.get(
            "ba_mode", config.get("bundle_adjustment", {}).get("mode")
        ),
        "notes": " | ".join(notes_parts),
    }


def _format_csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def _write_csv(path: Path, rows: List[Dict[str, Any]], columns: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _format_csv_value(row.get(k)) for k in columns})


def _mean_std(values: Iterable[Any]) -> Tuple[Optional[float], Optional[float]]:
    nums = [_safe_float(v) for v in values]
    nums = [v for v in nums if v is not None]
    if not nums:
        return None, None
    mean = float(np.mean(nums))
    std = float(np.std(nums, ddof=1)) if len(nums) > 1 else 0.0
    return mean, std


def _summarize_group(rows: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    by_setting: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        by_setting.setdefault(str(row["setting"]), []).append(row)
    return by_setting


def _aggregate_and_plot(
    exp_cfg: Dict[str, Any],
    results_dir: Path,
    runs_dir: Path,
) -> List[Dict[str, Any]]:
    """Read all saved run records, write CSV tables and plots."""
    all_rows: List[Dict[str, Any]] = []
    all_records: List[Dict[str, Any]] = []
    for path in sorted(runs_dir.glob("*/*.json")):
        try:
            with path.open("r", encoding="utf-8") as f:
                record = json.load(f)
        except Exception as exc:
            logger.warning("Could not read run record %s: %s", path, exc)
            continue
        record["_record_path"] = str(path)
        all_records.append(record)
        all_rows.append(_row_from_record(record))

    exp_dir = results_dir
    exp_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(exp_dir / "runs_all.csv", all_rows, ROW_COLUMNS)

    group_order = list(exp_cfg.get("experiments", {}).keys())
    present_groups = sorted(
        {str(r.get("experiment")) for r in all_rows},
        key=lambda g: (group_order.index(g) if g in group_order else len(group_order), g),
    )
    combined_summary: List[Dict[str, Any]] = []
    for group in present_groups:
        gcfg = exp_cfg.get("experiments", {}).get(group, {})
        setting_order = [str(s["name"]) for s in gcfg.get("settings", [])]
        group_rows = [r for r in all_rows if str(r.get("experiment")) == group]
        by_setting = _summarize_group(group_rows)
        summary_rows: List[Dict[str, Any]] = []
        for setting in sorted(
            by_setting.keys(),
            key=lambda s: (setting_order.index(s) if s in setting_order else len(setting_order), s),
        ):
            rows = by_setting[setting]
            if not rows:
                continue
            summary: Dict[str, Any] = {
                "experiment": group,
                "setting": setting,
                "n_runs": len(rows),
                "seeds": ",".join(str(r["seed"]) for r in rows),
                "successful_runs": sum(1 for r in rows if bool(r.get("success"))),
                "failure_stages": ";".join(
                    sorted(
                        {
                            str(r.get("failure_stage"))
                            for r in rows if not bool(r.get("success")) and r.get("failure_stage")
                        }
                    )
                ),
            }
            for col in NUMERIC_ROW_COLUMNS:
                mean, std = _mean_std(r.get(col) for r in rows)
                summary[f"{col}_mean"] = mean
                summary[f"{col}_std"] = std
            summary_rows.append(summary)
            combined_summary.append(summary)
        summary_columns = [
            "experiment", "setting", "n_runs", "seeds", "successful_runs",
            "failure_stages",
        ]
        for col in NUMERIC_ROW_COLUMNS:
            summary_columns.extend([f"{col}_mean", f"{col}_std"])
        _write_csv(exp_dir / f"summary_{group}.csv", summary_rows, summary_columns)
        _plot_group(group, summary_rows, exp_dir / "plots" / f"{group}.png")

    if combined_summary:
        summary_columns = [
            "experiment", "setting", "n_runs", "seeds", "successful_runs",
            "failure_stages",
        ]
        for col in NUMERIC_ROW_COLUMNS:
            summary_columns.extend([f"{col}_mean", f"{col}_std"])
        _write_csv(exp_dir / "summary_all.csv", combined_summary, summary_columns)
    logger.info(
        "Aggregated %d saved runs into %s",
        len(all_rows), exp_dir / "runs_all.csv",
    )
    return all_rows


def _plot_group(
    group: str,
    summary_rows: List[Dict[str, Any]],
    path: Path,
) -> None:
    if not summary_rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    settings = [str(r["setting"]) for r in summary_rows]
    x = np.arange(len(settings))
    fig, axes = plt.subplots(1, 3, figsize=(4.4 * len(settings) + 3.0, 4.2))
    if len(settings) == 1:
        axes = np.asarray(axes)

    def _vals(col: str) -> Tuple[np.ndarray, np.ndarray]:
        means = np.array([
            float(r[f"{col}_mean"]) if r.get(f"{col}_mean") is not None else np.nan
            for r in summary_rows
        ])
        stds = np.array([
            float(r[f"{col}_std"]) if r.get(f"{col}_std") is not None else 0.0
            for r in summary_rows
        ])
        return means, stds

    # Panel 1: registration ratio.
    ax = axes[0]
    means, stds = _vals("registered_ratio")
    ax.bar(x, np.nan_to_num(means), yerr=stds, capsize=3, color="#4C78A8", alpha=0.9)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Registered image ratio")
    ax.set_title(f"{group}: registration")
    ax.set_xticks(x)
    ax.set_xticklabels(settings, rotation=25, ha="right", fontsize=8)
    for i, r in enumerate(summary_rows):
        if means[i] is not None and np.isfinite(means[i]):
            stage = str(r.get("failure_stages") or "")
            label = f"{r.get('successful_runs')}/{r.get('n_runs')}"
            if stage:
                label += f"\nfail:{stage}"
            ax.text(
                x[i], min(1.04, means[i] + stds[i] + 0.03), label,
                ha="center", va="bottom", fontsize=6,
            )
    ax.grid(axis="y", alpha=0.3)

    # Panel 2: reprojection error after BA (and before BA for ba_modes).
    ax = axes[1]
    if group == "ba_modes":
        before_m, before_s = _vals("reproj_before_mean")
        after_m, after_s = _vals("reproj_after_mean")
        width = 0.36
        ax.bar(x - width / 2, np.nan_to_num(before_m), width=width,
               yerr=before_s, capsize=3, label="before BA", color="#F58518")
        ax.bar(x + width / 2, np.nan_to_num(after_m), width=width,
               yerr=after_s, capsize=3, label="after BA", color="#54A24B")
        if any(v is not None for v in before_m) or any(v is not None for v in after_m):
            ax.legend(fontsize=7)
        ax.set_ylabel("Mean reprojection error (px)")
        ax.set_title(f"{group}: reprojection error")
    elif group == "failure_cases":
        feat_m, feat_s = _vals("feature_median")
        ax.bar(x, np.nan_to_num(feat_m), yerr=feat_s, capsize=3, color="#9D755D")
        ax.set_ylabel("Median detected features per image")
        ax.set_title(f"{group}: texture/feature evidence")
    else:
        after_m, after_s = _vals("reproj_after_mean")
        ax.bar(x, np.nan_to_num(after_m), yerr=after_s, capsize=3, color="#54A24B")
        ax.set_ylabel("Mean reprojection error (px)")
        ax.set_title(f"{group}: reprojection error")
    ax.set_xticks(x)
    ax.set_xticklabels(settings, rotation=25, ha="right", fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # Panel 3: runtime.
    ax = axes[2]
    runtime_m, runtime_s = _vals("runtime_total_s")
    ax.bar(x, np.nan_to_num(runtime_m), yerr=runtime_s, capsize=3, color="#72B7B2")
    ax.set_ylabel("Total runtime (s)")
    ax.set_title(f"{group}: runtime")
    ax.set_xticks(x)
    ax.set_xticklabels(settings, rotation=25, ha="right", fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    fig.suptitle(f"Experiment {group} (mean ± std over seeds)")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(path, dpi=150)
    plt.close(fig)


def load_experiments_config(path: str | Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Experiments config {path} is not a mapping")
    return cfg


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run all SfM experiments with >=3 seeds and aggregate results."
    )
    parser.add_argument(
        "--config", default=str(SFM_ROOT / "configs" / "experiments.yaml"),
        help="Experiments YAML file (default: configs/experiments.yaml).",
    )
    parser.add_argument(
        "--results-dir", default=None,
        help="Directory for experiment runs/CSVs/plots (default: sfm/results).",
    )
    parser.add_argument(
        "--workers", type=int, default=None,
        help="Number of parallel worker processes.",
    )
    parser.add_argument(
        "--only", default=None,
        help="Comma-separated experiment names to run (for debugging).",
    )
    parser.add_argument(
        "--seeds", default=None,
        help="Comma-separated seed subset override (for debugging).",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Re-run and overwrite existing saved records.",
    )
    parser.add_argument(
        "--aggregate-only", action="store_true",
        help="Do not run anything; only rebuild CSV tables/plots from saved records.",
    )
    parser.add_argument(
        "--quiet", action="store_true",
        help="Only log warnings and errors.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    exp_cfg_path = Path(args.config).resolve()
    exp_cfg = load_experiments_config(exp_cfg_path)
    sfm_root = SFM_ROOT
    results_root = (
        Path(args.results_dir).resolve() if args.results_dir is not None
        else (sfm_root / "results").resolve()
    )
    exp_dir = results_root / "experiments"
    runs_dir = exp_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    if args.aggregate_only:
        _aggregate_and_plot(exp_cfg, exp_dir, runs_dir)
        return 0

    base_cfg_path = _resolve_path(exp_cfg.get("base_config", "configs/templeRing.yaml"))
    base_cfg = load_config(base_cfg_path)
    selected_groups = (
        {s.strip() for s in args.only.split(",") if s.strip()}
        if args.only is not None else None
    )
    seed_filter = (
        {int(s.strip()) for s in args.seeds.split(",") if s.strip()}
        if args.seeds is not None else None
    )
    tasks = _build_tasks(exp_cfg, base_cfg, sfm_root, selected_groups, seed_filter)
    if not tasks:
        logger.error("No experiment tasks selected")
        return 1

    pending: List[Dict[str, Any]] = []
    skipped = 0
    for task in tasks:
        p = _record_path(runs_dir, task["experiment"], task["setting"], task["seed"])
        task["_record_path"] = str(p)
        if p.exists() and not args.force:
            skipped += 1
        else:
            pending.append(task)
    logger.info(
        "Experiment tasks: total=%d, pending=%d, reused=%d, results=%s",
        len(tasks), len(pending), skipped, exp_dir,
    )

    workers = (
        int(args.workers) if args.workers is not None
        else int(exp_cfg.get("workers", min(8, os.cpu_count() or 1)))
    )
    workers = max(1, workers)
    failed = 0
    if pending:
        if workers == 1:
            for idx, task in enumerate(pending, 1):
                rec = run_task(task)
                _save_record(Path(task["_record_path"]), rec)
                if rec.get("error"):
                    failed += 1
                logger.info(
                    "[%d/%d] %s/%s seed=%d done (success=%s)",
                    idx, len(pending), task["experiment"], task["setting"],
                    task["seed"], rec.get("metrics", {}).get("success"),
                )
        else:
            with ProcessPoolExecutor(max_workers=workers) as executor:
                futures = {
                    executor.submit(run_task, task): task for task in pending
                }
                done = 0
                for future in as_completed(futures):
                    task = futures[future]
                    done += 1
                    try:
                        rec = future.result()
                    except Exception:
                        logger.error(
                            "Worker crashed for %s/%s seed=%d\n%s",
                            task["experiment"], task["setting"], task["seed"],
                            traceback.format_exc(),
                        )
                        failed += 1
                        continue
                    _save_record(Path(task["_record_path"]), rec)
                    if rec.get("error"):
                        failed += 1
                    logger.info(
                        "[%d/%d] %s/%s seed=%d done (success=%s)",
                        done, len(pending), task["experiment"], task["setting"],
                        task["seed"], rec.get("metrics", {}).get("success"),
                    )

    _aggregate_and_plot(exp_cfg, exp_dir, runs_dir)
    if failed:
        logger.error("%d experiment task(s) failed in worker", failed)
        return 1
    return 0


def _save_record(path: Path, record: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(numpy_to_builtin(record), f, indent=2)
    tmp.replace(path)


if __name__ == "__main__":
    raise SystemExit(main())
