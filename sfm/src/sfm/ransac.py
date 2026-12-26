"""Generic RANSAC estimator with adaptive iteration count and inlier refit."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class RansacResult:
    """Result of a generic RANSAC run.

    ``model`` is the fitted model (or None when no hypothesis could be fit),
    ``inliers`` is a boolean mask over all data points, and ``inlier_ratio`` is
    the fraction of inliers.
    """

    model: Any
    inliers: np.ndarray
    n_inliers: int
    inlier_ratio: float
    n_iterations: int
    success: bool


def ransac(
    data: Any,
    n_data: int,
    sample_size: int,
    fit_model: Callable[[Any, np.ndarray], Any],
    residual_fn: Callable[[Any, Any], np.ndarray],
    threshold: float,
    max_iters: int = 1000,
    confidence: float = 0.999,
    seed: int = 0,
    min_inliers: int | None = None,
    refit: bool = True,
) -> RansacResult:
    """Generic RANSAC.

    Parameters
    ----------
    data : opaque data passed to ``fit_model`` and ``residual_fn``.
    n_data : number of correspondences (>= sample_size required).
    sample_size : minimal number of items needed to fit a model.
    fit_model(data, indices) -> model or raises an exception for degenerate
        samples. It must work for both minimal samples (len=sample_size) and
        larger inlier sets when refitting.
    residual_fn(model, data) -> 1D array of non-negative residuals for *all*
        data items. Residuals are compared to ``threshold`` (inclusive).
    threshold : acceptance threshold in the same units as ``residual_fn``.
    max_iters : hard upper bound on iterations.
    confidence : desired probability of sampling an all-inlier set.
    seed : RNG seed for reproducible sampling.
    min_inliers : optional early-failure threshold.
    refit : if True, refit the model on all inliers after selecting the best.

    Adaptive stopping: if the current best inlier ratio is ``w``, the number of
    iterations needed to see an all-inlier sample with probability
    ``confidence`` is ``log(1-confidence) / log(1 - w^sample_size)``.
    """
    if n_data < sample_size:
        return RansacResult(
            model=None,
            inliers=np.zeros(n_data, dtype=bool),
            n_inliers=0,
            inlier_ratio=0.0,
            n_iterations=0,
            success=False,
        )
    rng = np.random.default_rng(int(seed))
    best_model = None
    best_inliers = np.zeros(n_data, dtype=bool)
    best_count = 0
    required_iters = int(max_iters)
    iterations_run = 0
    log_one_minus_conf = np.log(max(1e-15, 1.0 - float(confidence)))

    for it in range(int(max_iters)):
        if it >= required_iters:
            break
        iterations_run += 1
        sample = rng.choice(n_data, size=sample_size, replace=False)
        try:
            model = fit_model(data, sample)
        except Exception:
            # Degenerate minimal sample (collinear points, planar PnP, etc.).
            continue
        if model is None:
            continue
        try:
            residuals = np.asarray(residual_fn(model, data))
        except Exception:
            continue
        if residuals.shape[0] != n_data:
            continue
        inliers = np.isfinite(residuals) & (residuals <= threshold)
        count = int(np.count_nonzero(inliers))
        if count > best_count:
            best_count = count
            best_model = model
            best_inliers = inliers
            ratio = count / float(n_data)
            if ratio > 0.0 and ratio < 1.0:
                p_good = ratio ** sample_size
                if p_good >= 1.0 - 1e-12:
                    required_iters = 1
                elif p_good > 0.0:
                    denom = np.log(max(1e-15, 1.0 - p_good))
                    if denom < 0.0 and np.isfinite(denom):
                        needed = int(np.ceil(log_one_minus_conf / denom))
                        required_iters = min(int(max_iters), max(1, needed))
            elif ratio >= 1.0:
                required_iters = 1

    success = best_model is not None and best_count >= sample_size
    if success and min_inliers is not None:
        success = best_count >= int(min_inliers)
    if not success or best_model is None:
        return RansacResult(
            model=best_model,
            inliers=best_inliers,
            n_inliers=best_count,
            inlier_ratio=(best_count / float(n_data)) if n_data else 0.0,
            n_iterations=iterations_run,
            success=False,
        )

    if refit and best_count > sample_size:
        try:
            refined = fit_model(data, np.nonzero(best_inliers)[0])
            if refined is not None:
                resid = np.asarray(residual_fn(refined, data))
                inliers = np.isfinite(resid) & (resid <= threshold)
                count = int(np.count_nonzero(inliers))
                if count >= best_count:
                    best_model = refined
                    best_inliers = inliers
                    best_count = count
        except Exception:
            # Keep the pre-refit model if the refit degenerates.
            pass

    return RansacResult(
        model=best_model,
        inliers=best_inliers,
        n_inliers=best_count,
        inlier_ratio=best_count / float(n_data) if n_data else 0.0,
        n_iterations=iterations_run,
        success=best_count >= (int(min_inliers) if min_inliers is not None else sample_size),
    )
