# SfM Project: Build Plan for the Coding Agent

## 0. Your role and rules

You are implementing an incremental Structure from Motion (SfM) system for a university computer vision course. Follow this plan in order.

- Scope is SfM only. Do not add unrelated features, a GUI, deep-learning matchers, or dense reconstruction.
- Write organized code with docstrings and short comments that explain the math. The course requires explanatory comments.
- Every team member must be able to explain the code in a technical interview. Prefer readable code over clever code.
- Never invent results. Every number in a table or figure must come from a run saved on disk.
- Finish each milestone and pass its acceptance check before starting the next. Report what passed and what failed.
- If something in this plan is impossible or wrong, stop and explain instead of silently replacing it.

## 1. Problem statement

Given an ordered set of images, or a video, of a static scene taken by one calibrated camera, estimate the camera pose of each image and a sparse 3D point cloud of the scene.

Targets on Middlebury templeRing (goals to measure against, not guaranteed results):

| Metric | Target |
| --- | --- |
| Registered images | at least 90% |
| Mean reprojection error after bundle adjustment | below 1.0 px |
| Median rotation error against ground truth | below 2 degrees |

## 2. Stack

Python 3.10+, NumPy, SciPy, OpenCV (`opencv-python`), Matplotlib, PyYAML, pytest. Must run on Ubuntu and Windows.

## 3. What to implement yourself

The course rejects a project that only calls ready-made functions.

| Allowed from libraries | Implement in this project |
| --- | --- |
| Image and video I/O, resizing | Descriptor matching with ratio test and cross-check |
| SIFT and ORB detection and description | Normalized 8-point algorithm |
| Chessboard calibration | RANSAC (one generic implementation) |
| `numpy.linalg` (SVD, solve) | Essential matrix, its decomposition, cheirality check |
| `scipy.optimize.least_squares` as the BA solver | Linear (DLT) triangulation and point filtering |
| `scipy.spatial.transform.Rotation` | PnP by DLT inside RANSAC, then pose refinement |
|  | BA residuals, parameterization, sparsity pattern |
|  | Incremental reconstruction, tracks, all metrics |

Do not call `cv2.findEssentialMat`, `cv2.findFundamentalMat`, `cv2.recoverPose`, `cv2.triangulatePoints`, `cv2.solvePnP*`, or OpenCV matchers in the main pipeline. They may appear in tests as a reference.

## 4. Conventions

- World to camera: `x_cam = R @ X + t`. Projection: `x = K @ x_cam`, then divide by depth.
- Camera center: `C = -R.T @ t`.
- Pixel arrays have shape `(N, 2)` in `(u, v)` order. 3D points have shape `(N, 3)`.
- K is fixed during reconstruction.
- The first camera is `R = I, t = 0`. The initial baseline has length 1 (scale is unobservable).
- Fix all random seeds through the config.

## 5. Project layout

```
sfm/
  configs/default.yaml
  src/sfm/
    io.py            images, video frame extraction, blur filtering
    calibration.py   chessboard calibration, save/load K and distortion
    features.py      SIFT / ORB
    matching.py      ratio test, cross-check
    ransac.py        generic RANSAC
    epipolar.py      normalized 8-point, E, decomposition
    triangulation.py DLT, cheirality, angle and error filters
    pnp.py           DLT PnP, refinement
    tracks.py        feature tracks across images
    bundle.py        bundle adjustment
    pipeline.py      incremental reconstruction
    metrics.py
    visualize.py
    export.py        PLY point cloud, camera poses JSON
  scripts/
    calibrate.py
    run_sfm.py
    run_experiments.py
  tests/
  data/              (not committed)
  results/
  requirements.txt
  README.md
```

## 6. Algorithm specification

### 6.1 Data preparation

- Video: sample frames, drop blurry ones (variance of Laplacian), drop frames with very little motion from the last kept frame.
- Resize to a configurable maximum side and scale K by the same factor.
- Undistort using the calibration. If no calibration exists, allow an approximate K from a given focal length and log a clear warning.

### 6.2 Features and matching

- SIFT by default, ORB as an option. L2 distance for SIFT, Hamming for ORB.
- Ratio test (default 0.75) and mutual cross-check.
- Match each image with the next `w` images (default 3). Exhaustive matching as an option.

### 6.3 Two-view geometry

- Normalize points (centroid at origin, mean distance sqrt(2)), solve the 8-point system by SVD, enforce rank 2, denormalize: `x2^T F x1 = 0`.
- `E = K^T F K`, then force singular values to `(1, 1, 0)`.
- RANSAC with the Sampson error (default threshold 1.0 px, compared with the squared value) and an adaptive iteration count. Refit on all inliers.
- Decompose E into four `(R, t)` candidates with `det(R) = +1`. Keep the one with the most points in front of both cameras.

### 6.4 Initial pair

Choose the pair with many inliers and a median triangulation angle of at least 5 degrees. Reject pairs where a homography explains most matches (planar scene or pure rotation). Implement the homography by DLT with the same RANSAC.

### 6.5 Triangulation

DLT by SVD. Keep a point only if depth is positive in all its views, reprojection error is below 4 px, and the ray angle is above 2 degrees.

### 6.6 Registering new images

- Pick the unregistered image with the most 2D-3D correspondences.
- RANSAC with 6-point DLT PnP on normalized coordinates. Project the 3x3 block onto a rotation by SVD and fix scale and sign.
- Refine the pose on inliers by minimizing reprojection error.
- Reject the image if inliers are below a configurable minimum (default 30). Log the reason.
- DLT PnP degenerates on nearly planar points. Detect this and report it.

### 6.7 Bundle adjustment

Minimize `sum rho(|| x_ij - project(K, R_i, t_i, X_j) ||^2)` with Huber loss.

- Parameters: rotation vector and translation per camera, XYZ per point.
- Fix the first camera. Handle the remaining scale freedom consistently.
- Pass `jac_sparsity` to `least_squares`; use `method="trf"` and `x_scale="jac"`.
- Run local BA on recent cameras after each registration, global BA every `n` images and at the end.
- Remove outlier points after each BA.

### 6.8 Outputs per run

`points.ply` with colors, `cameras.json`, `metrics.json`, the config used, a match visualization, a 3D plot of points and cameras, and a reprojection error histogram before and after BA.

## 7. Data

| Dataset | Purpose |
| --- | --- |
| Synthetic scene (known points and poses, added noise and outliers) | Unit tests and exact error checks |
| Middlebury templeRing (https://vision.middlebury.edu/mview/data/) | Main evaluation, has K and ground truth poses |
| Middlebury dinoRing | Low-texture hard case |
| Own phone video, textured object, calibrated camera | New data demonstration |
| Own videos: blur, weak texture, flat wall, pure rotation, poor light, moving object | Failure analysis |

The team records its own videos. Ask for them when needed. Record for every dataset: source, image count, resolution, motion type, lighting, texture.

## 8. Metrics

- Reprojection error: mean, median, RMSE, before and after BA.
- Registered image ratio, number of 3D points, mean track length.
- RANSAC inlier ratio.
- Processing time per stage.
- With ground truth: align camera centers with a similarity transform (Umeyama), then report camera position RMSE, rotation error, and translation direction error.

Do not report depth error unless a reliable depth reference exists.

## 9. Experiments

`run_experiments.py` must reproduce all of these from config and write CSV tables and plots to `results/`:

1. SIFT vs ORB.
2. Without BA vs final BA only vs local plus global BA.
3. Ratio test 0.6, 0.75, 0.9.
4. RANSAC threshold 0.5, 1, 2, 4 px.
5. Failure cases from section 7.

Run each setting with at least 3 seeds and report mean and standard deviation.

For each failure case write: what happened, the measured evidence, the cause, and a proposed fix.

## 10. Milestones

| # | Deliverable | Acceptance check |
| --- | --- | --- |
| 1 | Skeleton, config, synthetic data generator, I/O | Tests run; synthetic projection is correct |
| 2 | Features, matching, calibration | Match images saved and visually sensible |
| 3 | 8-point, RANSAC, E, decomposition | Noise-free synthetic pose error near zero; succeeds with 30% outliers |
| 4 | Triangulation and two-view reconstruction | Point cloud from two real images |
| 5 | PnP and incremental pipeline | At least 90% of templeRing registered |
| 6 | Bundle adjustment | Reprojection error decreases; section 1 targets measured |
| 7 | Metrics, export, visualization | All section 6.8 outputs produced |
| 8 | Experiments and failure analysis | One command regenerates all tables |
| 9 | README and documentation | A fresh clone runs on new images by following the README |

## 11. Handover documents

- `README.md`: setup, calibration, running on new images or video, reproducing experiments.
- `docs/EXPLAIN.md`: each stage with its math, the function that implements it, assumptions, failure cases, and likely interview questions with answers.
- `docs/REPORT_DATA.md`: the measured tables, figure paths, limitations, and future work, ready for the team to use in the report sections Methodology, Dataset, Implementation, Experimental Results, Evaluation, Discussion, and Limitations. Do not fabricate references for the Literature Review.

## 12. Assumptions to state in the docs

Static scene, single camera with fixed known intrinsics, enough texture, enough overlap between images, and camera translation (not pure rotation).
