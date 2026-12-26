"""Visualization helpers: matches, 3D reconstruction, error histograms."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .triangulation import camera_center  # noqa: E402


def save_match_visualization(
    image1: np.ndarray,
    image2: np.ndarray,
    pts1: np.ndarray,
    pts2: np.ndarray,
    matches: np.ndarray,
    path: str | Path,
    max_matches: int = 80,
    seed: int = 0,
) -> None:
    """Draw two images side by side with matched keypoints connected."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    h1, w1 = image1.shape[:2]
    h2, w2 = image2.shape[:2]
    h = max(h1, h2)
    canvas = np.zeros((h, w1 + w2, 3), dtype=np.uint8)
    canvas[:h1, :w1] = cv2.cvtColor(image1, cv2.COLOR_RGB2BGR)
    canvas[:h2, w1:w1 + w2] = cv2.cvtColor(image2, cv2.COLOR_RGB2BGR)
    m = np.asarray(matches)
    if len(m) > 0:
        rng = np.random.default_rng(int(seed))
        if len(m) > max_matches:
            chosen = rng.choice(len(m), size=max_matches, replace=False)
            m = m[chosen]
        for row in m:
            i1, i2 = int(row[0]), int(row[1])
            if i1 >= len(pts1) or i2 >= len(pts2):
                continue
            p1 = pts1[i1]
            p2 = pts2[i2] + np.array([w1, 0.0])
            color = tuple(int(c) for c in rng.integers(60, 255, size=3))
            cv2.line(canvas, (int(round(p1[0])), int(round(p1[1]))),
                     (int(round(p2[0])), int(round(p2[1]))), color, 1, cv2.LINE_AA)
            cv2.circle(canvas, (int(round(p1[0])), int(round(p1[1]))), 3, color, -1, cv2.LINE_AA)
            cv2.circle(canvas, (int(round(p2[0])), int(round(p2[1]))), 3, color, -1, cv2.LINE_AA)
    cv2.putText(canvas, f"{len(matches)} matches (showing up to {max_matches})",
                (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(path), canvas)


def save_reprojection_histogram(
    before_errors: Optional[np.ndarray],
    after_errors: Optional[np.ndarray],
    path: str | Path,
    max_error: float = 12.0,
) -> None:
    """Histogram of pixel reprojection errors before and after BA."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bins = np.linspace(0.0, max_error, 60)
    if before_errors is not None and len(before_errors) > 0:
        b = np.asarray(before_errors)
        b = b[np.isfinite(b)]
        ax.hist(np.clip(b, 0, max_error), bins=bins, alpha=0.55, label=
                f"before BA (mean={b.mean():.3f}, median={np.median(b):.3f} px)")
    if after_errors is not None and len(after_errors) > 0:
        a = np.asarray(after_errors)
        a = a[np.isfinite(a)]
        ax.hist(np.clip(a, 0, max_error), bins=bins, alpha=0.55, label=
                f"after BA (mean={a.mean():.3f}, median={np.median(a):.3f} px)")
    ax.set_xlabel("Reprojection error (px, clipped at max)")
    ax.set_ylabel("Number of observations")
    ax.set_title("Reprojection error before and after bundle adjustment")
    handles, _ = ax.get_legend_handles_labels()
    if handles:
        ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_3d_plot(
    points: np.ndarray,
    colors: Optional[np.ndarray],
    cameras: Dict[int, Tuple[np.ndarray, np.ndarray]],
    path: str | Path,
    max_points: int = 8000,
    camera_scale: Optional[float] = None,
) -> None:
    """Scatter plot of the 3D points and camera centres/orientations."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pts = np.asarray(points, dtype=np.float64)
    cam_arr = np.asarray(colors) if colors is not None and len(colors) == len(pts) else None
    if len(pts) > max_points:
        idx = np.linspace(0, len(pts) - 1, max_points).astype(int)
        pts_plot = pts[idx]
        c_plot = cam_arr[idx] if cam_arr is not None else None
    else:
        pts_plot = pts
        c_plot = cam_arr
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    if len(pts_plot) > 0:
        if c_plot is not None:
            ax.scatter(pts_plot[:, 0], pts_plot[:, 1], pts_plot[:, 2],
                       c=np.asarray(c_plot, dtype=np.float64) / 255.0, s=4, alpha=0.8)
        else:
            ax.scatter(pts_plot[:, 0], pts_plot[:, 1], pts_plot[:, 2],
                       c="steelblue", s=4, alpha=0.8)

    centers = []
    for idx, (R, t) in cameras.items():
        C = camera_center(R, t)
        centers.append(C)
        ax.scatter([C[0]], [C[1]], [C[2]], c="red", s=30, marker="o")
        ax.text(C[0], C[1], C[2], str(idx), fontsize=6, color="darkred")
    if centers and camera_scale is None:
        all_xyz = np.vstack([pts if len(pts) else np.zeros((1, 3)), np.asarray(centers)])
        extent = np.max(np.ptp(all_xyz, axis=0))
        camera_scale = 0.04 * (extent if extent > 0 else 1.0)
    if camera_scale is not None:
        for (R, t) in cameras.values():
            C = camera_center(R, t)
            # Camera axes in world coordinates are rows of R (x right, y down, z forward).
            for axis_idx, color in [(0, "red"), (1, "green"), (2, "blue")]:
                direction = R[axis_idx] * camera_scale
                ax.plot([C[0], C[0] + direction[0]],
                        [C[1], C[1] + direction[1]],
                        [C[2], C[2] + direction[2]], color=color, linewidth=0.7)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title(f"Reconstruction: {len(pts)} points, {len(cameras)} cameras")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
