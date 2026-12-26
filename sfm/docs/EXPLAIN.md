# SfM implementation explained (stage by stage)

This document explains the math implemented in `src/sfm`, maps each stage to
code, states assumptions and failure modes, and gives likely interview
questions with short answers. Conventions from the specification are used
throughout:

* World-to-camera pose `(R, t)`: `x_cam = R X + t`, with `det(R) = +1`.
* Projection: `x = K x_cam`, then divide by depth `z` to get pixels `(u, v)`.
* Camera centre: `C = -R^T t`.
* First camera is `R = I, t = 0`; the initial baseline has length 1 because
  overall scale is unobservable from images alone.
* `K` is fixed and known (or approximated with a logged warning).
* All random generators are seeded from `config.seed` (and deterministic
  per-pair offsets).

---

## 0. Pre-processing and I/O — `src/sfm/io.py`, `config.py`

**Functions:** `load_image`, `list_image_paths`, `natural_sort_key`,
`resize_max_side`, `scale_intrinsics`, `variance_of_laplacian`,
`frame_motion_score`, `extract_video_frames`, `collect_input_paths`,
`undistort_image`, `approximate_intrinsics`, `load_and_prepare_images`,
`dataset_metadata`; config helpers `load_config`, `merge_config`,
`save_config`, `set_seed`.

**Pipeline:**

1. Images are read with OpenCV (`BGR`) and converted to `RGB`. Pixel keypoints
   are `(u, v)` in the original resolution; arrays are `(N, 2)`.
2. For video, frames are sampled every `frame_step`. A frame is dropped if the
   variance of its Laplacian (a cheap sharpness measure) is below
   `blur_threshold`, or if the mean absolute difference from the last kept
   frame (motion score) is below `motion_threshold`. Frames are filtered in
   original resolution and saved to the frame directory.
3. Images whose longest side exceeds `data.max_side` are resized and `K` is
   scaled by the same factor `s`: focal lengths and principal point multiply
   by `s`. For a scale `s` after resizing, `K_s = diag(s, s, 1) K`.
4. If `data.undistort` is true and the calibration distortion vector is
   non-zero, `cv2.undistort` is applied. `dist` for a Middlebury par file is
   zero, so undistortion is a pass-through.
5. If no calibration is given, `approximate_intrinsics` uses
   `f = focal_length` (if set) or `focal_length_factor * max(w, h)` (default
   1.2), principal point at image centre, zero skew. A warning is logged.

**Assumptions / failure modes:** fixed intrinsics for all frames; no rolling
shutter or zoom; video frames need enough texture and motion to pass filters.
Approximate intrinsics can bias reconstruction and make ground-truth rotation
error larger.

---

## 1. Chessboard calibration — `src/sfm/calibration.py`

**Functions:** `calibrate_chessboard`, `save_calibration`, `load_calibration`;
CLI `scripts/calibrate.py`.

`calibrate_chessboard` detects inner chessboard corners with
`cv2.findChessboardCorners`, refines them with `cornerSubPix`, and solves for
`K` and the 5-parameter distortion `(k1, k2, p1, p2, k3)` with
`cv2.calibrateCamera` on planar target views. `save_calibration` writes JSON
with `K`, `distortion`, `image_size`, RMS reprojection error and metadata.
`load_calibration` also accepts a Middlebury `*_par.txt` file by delegating to
`metrics.load_middlebury_par` and taking the first line's `K` with zero
distortion.

**Failure modes:** too few valid detections raises `RuntimeError`; wrong pattern
size or too-small board produces poor calibration; debug previews are written
when `--debug-dir` is provided.

---

## 2. Features — `src/sfm/features.py`

**Functions:** `detect_features`, `detect_all_features`.

* Converts RGB to grayscale, creates `cv2.SIFT_create(...)` (default) or
  `cv2.ORB_create(...)` with the parameters in `configs/default.yaml`.
* SIFT returns float32 `(N, 128)` descriptors compared with L2 distance; ORB
  returns uint8 `(N, 32)` packed bit strings compared with Hamming distance.
* Keypoints are returned as `(N, 2)` pixel `(u, v)`; `max_features` caps the
  number retained by the detector.
* `detect_all_features` runs this per image and logs the total, median, min and
  max feature count (also saved as `metrics.feature_counts`).

**Assumptions / failure modes:** detectable texture, reasonable contrast and
focus. Blur, darkness, noise or low texture reduce detections heavily (shown in
the failure-case experiments).

---

## 3. Descriptor matching — `src/sfm/matching.py`

**Functions:** `l2_distance_matrix`, `hamming_distance_matrix`,
`match_descriptors`, `match_image_pairs`.

* **L2 matrix:** `||a-b||^2 = ||a||^2 + ||b||^2 - 2 a.b`, clamped at 0 and
  square-rooted, computed in chunks of rows.
* **Hamming matrix:** XORs bytes column-wise and sums a precomputed 256-entry
  popcount lookup table.
* **Ratio test:** for each descriptor in image 1, finds its two nearest
  neighbours in image 2 (`argpartition` with `kth=1`). Keep the best only if
  `d_best <= ratio * d_second` and `d_second > 0` (guards duplicate 0/0
  descriptors).
* **Mutual cross-check:** keep `(i, j)` only if `j = argmin_k D[i,k]` and
  `i = argmin_l D[l,j]`. This is implemented with NumPy — no OpenCV matcher.
* **Pair schedule** (`match_image_pairs`): default matches image `i` with the
  next `window` images (`i+1 ... i+window`); `matching.exhaustive: true`
  matches every pair. It returns `{(i, j): matches (M, 2)}` with `(feature
  index in i, feature index in j)`.

**Why exhaustive on templeRing:** templeRing filenames are not ordered by
camera angle. `configs/templeRing.yaml` enables exhaustive matching because
otherwise filename-neighbours are often far apart in viewpoint. Sequential
window matching is the sensible default for ordered photos or video frames.

---

## 4. Generic RANSAC — `src/sfm/ransac.py`

**Function:** `ransac(...) -> RansacResult`; dataclass `RansacResult(model,
inliers, n_inliers, inlier_ratio, n_iterations, success)`.

The same implementation is reused for F (8-point, sample size 8), homography
(DLT, sample size 4) and PnP (6-point DLT, sample size 6). Contract:

* `fit_model(data, indices)` fits from a minimal sample or an arbitrary index
  set (used for refit). Exceptions (e.g. planar minimal PnP sample) are caught
  and the sample is skipped.
* `residual_fn(model, data)` returns non-negative residuals for all `n_data`
  items; inliers satisfy `residual <= threshold` (inclusive), finite required.
* Each iteration samples `sample_size` distinct indices without replacement
  using `np.random.default_rng(seed)`.
* **Adaptive stopping:** when the best inlier ratio is `w`, the probability a
  minimal sample has all inliers is `w^sample_size`, so the number of extra
  iterations needed for confidence `c` is
  `ceil(log(1-c) / log(1 - w^sample_size))`, capped by `max_iters`.
* After the loop, if `refit=True` and there are more inliers than the sample
  size, the model is refit on all inliers and kept only if it does not reduce
  the inlier count.
* Degenerate 0/0 or empty data are handled without division by zero; the
  caller passes squared thresholds where residuals are squared (e.g. Sampson
  error is compared against `threshold_px**2`).

**Failure modes:** low inlier ratio with too small `max_iters`; degenerate
minimal samples; a model that fits a wrong dominant structure. Deterministic
seeds make repeated runs reproducible.

---

## 5. Two-view geometry — `src/sfm/epipolar.py`

### 5.1 Normalized 8-point algorithm

`normalize_points` implements Hartley normalization: translate centroid to
origin and scale so mean distance to origin is `sqrt(2)`. This yields a 3x3
transform `T` with `[x_norm; 1] ~ T [x; 1]`.

`fundamental_8point(pts1, pts2)` builds the design matrix `A` with one row per
correspondence:

```
[u2*u1, u2*v1, u2, v2*u1, v2*v1, v2, u1, v1, 1]
```

corresponding to `x2^T F x1 = 0` (using normalized points). The solution is the
right singular vector of the smallest singular value of `A` (SVD with
`full_matrices=True`, necessary for the minimal 8-point case). We enforce
rank 2 by zeroing the smallest singular value of `F_norm`, then denormalize
`F = T2^T F_norm T1` and normalize `||F|| = 1`.

### 5.2 Sampson error

`sampson_error_squared(F, pts1, pts2)` computes the first-order geometric
distance:

```
e_s^2 = (x2^T F x1)^2 /
        ((F x1)_1^2 + (F x1)_2^2 + (F^T x2)_1^2 + (F^T x2)_2^2)
```

in pixels squared; entries with zero denominator become `inf`. RANSAC compares
`e_s^2 <= threshold_px^2`.

### 5.3 Essential matrix and decomposition

* `essential_from_fundamental(F, K)`: `E = K^T F K`, then
  `enforce_essential` takes the SVD `U S V^T` and replaces singular values by
  `(s, s, 0)` where `s = (S0 + S1)/2`, giving `E = U diag(s, s, 0) V^T`.
* `decompose_essential(E)` returns four `(R, t)` candidates:
  `R1 = U W V^T`, `R2 = U W^T V^T` with
  `W = [[0,-1,0],[1,0,0],[0,0,1]]`, and `t = ±u3` (third column of `U`,
  unit length). Signs are adjusted so `det(R) = +1`.
* `recover_pose_from_essential(E, pts1, pts2, K)`: converts pixels to
  normalized rays via `K^-1`, triangulates all correspondences for each of the
  4 candidates using linear two-view triangulation, and counts points with
  positive depth in **both** cameras (`z1 > 0` and `z2 > 0`). The candidate
  with the most points in front wins; triangulated points and the in-front mask
  are returned.

`estimate_fundamental_ransac(...)` wraps generic RANSAC around the 8-point
fit, residual = squared Sampson error, threshold = `threshold_px**2`, refits on
all inliers, and optionally returns `E = essential_from_fundamental(F, K)`.
`initial_pair` uses `K` so `E` is meaningful; match verification uses
`K=None` only for pixel-level F inlier filtering.

### 5.4 Homography

`homography_dlt(src, dst)` solves `dst ~ H src` by DLT using Hartley
normalization of both point sets (2 rows per correspondence, SVD smallest
right singular vector, 3x3 up to scale, normalized and sign-canonicalized).
`homography_transfer_error_squared(H, src, dst)` is the squared sphere/transfer
distance; `estimate_homography_ransac` wraps generic RANSAC with threshold
`threshold_px**2`. For each correspondence, forward error uses `H` from source
to destination and backward error uses `H^-1` if invertible; the implementation
uses symmetric transfer error.

**Assumptions / failure modes:** calibrated camera required for E; planar or
pure-rotation scenes make F/E ambiguous (rejected by the homography test);
8-point needs >= 8 correspondences; no rolling shutter.

---

## 6. Initial pair — `src/sfm/pipeline.py`

**Functions:** `verify_pair_matches`, `select_initial_pair`,
`InitialPairError`.

1. **Geometric verification before track building** (`verify_pair_matches`):
   for each matched pair with at least `verification_min_matches` raw matches
   (default 15), run F RANSAC on pixels (`threshold_px` default 1.0,
   `verification_max_iters` 500). Keep only RANSAC inliers and drop the pair if
   fewer than 15 remain. A single false match can merge two unrelated tracks in
   the union-find builder, so this filter prevents corrupted tracks.
2. For every verified pair with at least `min_matches` (30), estimate `F`
   with RANSAC + `K`, decompose to recover the relative pose with cheirality.
   Criteria to accept a candidate:
   * at least `initial_pair.min_inliers` (50) F inliers,
   * at least 50 cheirality-consistent points,
   * median triangulation angle of those points >= 5 degrees (baseline and
     depth must yield a well-conditioned angle),
   * homography RANSAC inlier ratio over the F inliers <= 0.75 (rejects planar
     scene / pure rotation).
3. Among accepted candidates choose the one with most inliers, ties broken by
   median triangulation angle. The chosen pair defines camera 0 = `(I, 0)` and
   camera 1 = `(R, t)` with `||t|| = 1`. All in-front F inliers are
   triangulated to seed the 3D point cloud.

**Failure modes:** too few verified pairs, no pair passing angle/homography
checks, or all points failing triangulation. The pipeline saves
`failure_stage = "initial_pair"` and the per-reason counters
(`too_few_matches`, `too_few_inliers`, `cheirality_failed`,
`homography_rejected`, `small_angle_rejected`, `accepted_candidates`) in
`metrics.json`; these counters are the key evidence in failure-case analysis.

---

## 7. DLT triangulation and point filters — `src/sfm/triangulation.py`

**Functions:** `projection_matrix`, `camera_center`, `project_point`,
`triangulate_dlt`, `max_ray_angle_deg`, `triangulate_and_filter`.

For each view with `P = K [R | t]` and pixel `(u, v)`, the cross-product
constraint `x × P X = 0` gives two independent linear equations:
`u P3 - P1` and `v P3 - P2`. Stacking `2M` rows (for `M >= 2` views) into `A`,
`X` is the homogeneous right singular vector of the smallest singular value;
dehomogenize by `Xh[3]`. `triangulate_dlt` returns `None` for non-finite or
near-zero homogeneous scale.

`triangulate_and_filter(observations, cameras, K, max_reproj_error_px=4,
min_angle_deg=2)` accepts a point only if:

* at least 2 registered views observe it,
* depth `z > 0` in **every** registered observing view (cheirality),
* mean pixel reprojection error over views <= `max_reproj_error_px`,
* maximum angle between any two rays from camera centres to `X` is >=
  `min_angle_deg` (poorly conditioned, nearly parallel rays are rejected).

The returned `info["reason"]` is one of `ok`, `fewer_than_two_views`,
`dlt_failed`, `nonfinite_projection`, `cheirality_failed`,
`reprojection_error_too_high`, `ray_angle_too_small`.

**Note on `max_ray_angle_deg`:** small baseline/depth ratio yields tiny ray
angles; such points are noise-sensitive and excluded.

---

## 8. PnP — `src/sfm/pnp.py`

**Functions:** `planar_ratio`, `solve_pnp_dlt`, `pnp_residuals`, `refine_pose`,
`pnp_ransac`; exception `PlanarDegeneracyError`.

### 8.1 DLT PnP in normalized coordinates

Pixels are converted to normalized camera coordinates
`x_n = (K^-1 [u, v, 1])[:2] / z`, so the unknown projection matrix is
`[R | t]` up to scale. The 3D points are conditioned by a similarity `T3`
(centroid to origin, RMS distance `sqrt(3)`). Each correspondence supplies two
rows to the 12-column DLT system:

```
[X'^T  0      -x X'^T]
[0     X'^T   -y X'^T]
```

Solved by SVD; denormalize `P = P' T3`. Split `P = [M | p4]`; enforce
`det(M) > 0` by sign, take SVD `M = U S V^T`, set `R = U V^T` (proper
rotation, fixing det if needed), and recover `t = p4 / mean(S)` (this fixes
the projective scale of `P`). `solve_pnp_dlt` requires at least 6
correspondences.

### 8.2 Planar degeneracy detection

`planar_ratio(X)` computes singular values of centred 3D points and returns
`S_min / S_max`. If below `pnp.planar_singular_ratio` (default 0.01), the
linear 12-parameter DLT system is rank deficient because a planar point set
cannot determine the full camera matrix linearly. `solve_pnp_dlt` then raises
`PlanarDegeneracyError`, and RANSAC counts the skipped sample
(`planar_rejections`, `planar_input`). That is why planar failure proxies fail
at PnP/initialization instead of producing a bogus pose.

### 8.3 PnP RANSAC and pose refinement

`pnp_ransac` runs generic RANSAC with minimal sample size 6 using pixel
reprojection error as residual (`pnp_residuals`; points behind the camera get
`inf`). Threshold default 4 px, `min_inliers` default 30 in the pipeline.
`refine_pose` minimizes pixel reprojection residuals over a rotation vector
(`scipy.spatial.transform.Rotation`) and translation via
`scipy.optimize.least_squares(method="trf", x_scale="jac", loss="linear")`.

Inside `pnp_ransac`, after the linear RANSAC result, up to 3 iterations of
nonlinear refinement are run on the current inlier set, residuals are
re-evaluated against the threshold, and the inlier set is expanded if it grew.
This improves conditioning of 6-point DLT poses computed from noisy
triangulated points. If 3D points are entirely planar and no non-planar
minimal sample exists, `success` is false with `planar_input=True`.

The pipeline calls PnP only for images with at least `pnp.min_inliers`
available 2D-3D correspondences, refines the accepted pose once more, and
re-checks the inlier count after refinement.

---

## 9. Tracks — `src/sfm/tracks.py`

**Functions:** `_ConsistentDSU`, `build_tracks`, `tracks_by_image`.

Pairwise matches are unioned into feature tracks with a union-find. A plain
union-find can merge conflicting matches that put two distinct keypoints of
the same image into one component; `_ConsistentDSU.union_if_consistent` only
unions two components if their image sets are disjoint, guaranteeing every
track has at most one feature index per image. Components of length >= 2
become tracks, sorted deterministically. `tracks_by_image` inverts tracks into
`{image: [track_id, ...]}` so candidate registration can count available
2D-3D correspondences.

---

## 10. Bundle adjustment — `src/sfm/bundle.py`

**Functions:** `observation_errors`, `error_stats`, `build_sparsity_pattern`,
`bundle_adjust`, `remove_outlier_points_with_pixels`;
orchestration in `pipeline.py`: `run_local_ba`, `run_global_ba`,
`clean_outlier_points`, `_gauge_fix_local_ba`.

### 10.1 Cost and parameterization

Minimized cost:

```
sum_(i,j) rho( || uv_obs_ij - project(K, R_i, t_i, X_j) ||^2 )
```

with Huber loss (`loss="huber"`, `f_scale=1.0` px) passed to
`scipy.optimize.least_squares(method="trf", x_scale="jac")`.

* Camera parameters: 3-vector axis-angle rotation (`Rotation.from_rotvec`)
  plus 3-vector translation, 6 numbers per optimised camera. Rotation avoids
  gimbal lock and keeps 3 DOF; matrices are reconstructed before projection.
* Point parameters: 3 numbers `(X, Y, Z)` per observed 3D point.
* Fixed cameras (the first camera, and older cameras in local BA) are not
  parameters. All points observed by at least one active camera in local BA,
  and all points/cameras in global BA, are optimized.
* Residuals are stacked pixel coordinate differences `(u_hat - u, v_hat - v)`,
  two rows per observation.

### 10.2 Sparsity pattern

`build_sparsity_pattern(observations, cam_col0, pt_col0, n_params)` creates a
`scipy.sparse.coo_matrix` of shape `2*n_observations x n_params`. Rows for an
observation only mark the 6 parameter columns of its camera (if the camera is
free) and the 3 columns of its point. Passing `jac_sparsity` to
`least_squares` lets finite-difference Jacobians reuse evaluations across
independent columns, which is essential for tractability with thousands of
points. It is tested independently in `tests/test_tracks_bundle_metrics_export.py`.

### 10.3 Scale and gauge handling

* `bundle_adjust` fixes `fixed_cameras` (default smallest id = first camera).
* Optional `anchor_cameras=(first, second)` divides all translations and points
  by the baseline length between those two camera centres after optimization,
  restoring initial baseline length 1 without changing projections.
* **Local BA gauge:** if a local BA subproblem observes only one fixed camera,
  scaling all free cameras and points about that fixed camera centre leaves
  residuals unchanged. `_gauge_fix_local_ba` restores the pre-BA distance from
  the fixed camera centre to a reference free camera by applying that scale
  about the centre, returning `gauge_scale`. If two or more fixed cameras are
  observed, the gauge is fully determined.
* **Scheduling:** in `mode: full`, after each new registration local BA runs on
  the most recent `local_window` (5) cameras; global BA runs every
  `global_every` (5) registrations and once at the end. `mode: final` runs only
  the final global BA. `mode: none` skips BA. `max_nfev` is 60 in the default
  config, so BA often stops at the evaluation cap; summaries record `success`,
  `nfev` and the solver message in `ba.history` / `ba.final_bundle_stats`.

### 10.4 Outlier point removal

`remove_outlier_points_with_pixels` removes any 3D point that has fewer than
`min_observations` (2) valid observations in registered cameras, has a
non-positive depth in some registered view, or whose mean reprojection error
over its registered observations exceeds `outlier_reproj_px` (4 px). It is run
after local BA, periodic global BA, and final BA; total removals are reported
in `ba.outliers_removed_total`.

**Assumptions / failure modes:** fixed K; near-planar scene can have weak depth
observability but BA still optimizes; very large tracks propagate outliers,
mitigated by filtering; dense BA on many points is expensive, mitigated by
sparsity and local windows.

---

## 11. Incremental reconstruction — `src/sfm/pipeline.py`

**Function:** `run_reconstruction(images, image_names, K, cfg, output_dir,
source, extra_dataset_meta, gt_par, save_outputs, ba_mode)`.

Stages and timings (all stored in `metrics.json`):

1. `features`: detect SIFT/ORB for all images.
2. `matching`: pairwise ratio-test + cross-check matching (window or
   exhaustive).
3. `match_verification`: per-pair fundamental RANSAC filtering
   (`verify_pair_matches`).
4. `tracks`: union-find consistent track builder.
5. `initial_pair`: choose pair, recover pose, triangulate seed points.
6. **Incremental loop** until all images registered or no candidate passes:
   * rank unregistered images by number of tracks whose point already exists
     (`2D-3D` correspondences),
   * skip images below `pnp.min_inliers`,
   * run `pnp_ransac` on the candidate with most correspondences, refine pose,
     verify inlier count; on failure log record/reason and try next candidate,
   * on success register pose, triangulate all previously unregistered points
     with the new camera using `triangulate_and_filter` (multi-view DLT),
   * if `ba_mode == "full"`: local BA on newest cameras + outlier removal;
     every `global_every` new images: global BA + outlier removal.
7. **Final BA** if mode is `full` or `final`, plus outlier removal.
8. Compute reprojection errors before and after final BA (per observation),
   PnP/track/verification statistics, GT metrics if `gt_par` was supplied.
9. Save outputs: PLY cloud, cameras JSON, metrics JSON, config used, match
   visualization, 3D plot, reprojection histogram.

`ReconstructionState` holds names, images, `K`, keypoints/descriptors,
verified matches, tracks, registered `{image_idx: (R, t)}` (ordered dict-like
Python dict preserves registration order), registration order, 3D points
`{track_id: X}`, known-bad track IDs and the first/second initial pair. The
first camera is `R = I, t = 0` and the second camera is at baseline 1.

**Early-failure handling:** every stage checks for empty inputs and returns
via `_finish_failure` / `_empty_failure_result`, saving consistent
`metrics.json` and empty artifacts with `success: false`, `failure_stage` and
`failure_reason`. `feature_counts`, `match_verification`, `tracks` and
`initial_pair_stats` are still populated for diagnosis.

**Assumptions / failure modes:** static scene, one fixed calibrated camera,
adequate texture and overlap, non-planar/degenerate motion. Pure rotation,
planar scenes, blur, weak texture, poor light and moving foreground objects
degrade or break specific stages (see `REPORT_DATA.md`). The incremental loop
currently stops when all remaining candidates fail PnP or have too few
correspondences; it does not retry after relaxing thresholds.

---

## 12. Metrics — `src/sfm/metrics.py`

**Functions:** `load_middlebury_par`, `umeyama_similarity`, `rotation_error_deg`,
`evaluate_against_ground_truth`, `reprojection_summary`,
`track_length_stats`, and error stats imported from `bundle.py`.

* **`load_middlebury_par`** parses each line as `name` + 12 floats (row-major
  `K` 9, `R` 9, `t` 3); supports basename matching of image names.
* **Reprojection error:** Euclidean pixel distance between observed keypoint
  and projected 3D point using `observation_errors`; reports mean, median,
  RMSE, p95, max, count before and after BA.
* **Registered ratio:** `registered_images / num_images`; target 0.90.
  `num_points` = final 3D points, `mean_track_length` computed over final
  points' tracks.
* **RANSAC inlier ratio:** mean PnP inlier ratio over accepted PnP attempts
  (`initial_pair_ransac_inlier_ratio` also recorded separately).
* **Umeyama alignment:** `umeyama_similarity(src=est_centres,
  dst=gt_centres, with_scale=True)` computes cross-covariance
  `cov = (dst_c^T src_c)/n`, SVD `U D V^T`, sign correction
  `S = diag(1, 1, det(U)det(V))`, `R = U S V^T`, `scale = sum(D S)/var(src)`,
  `t = mu_dst - s R mu_src`.
* **GT errors:** position RMSE/mean/max after alignment; rotation geodesic
  error `arccos((trace(R_gt^T R_corr)-1)/2)` with `R_corr = R_est R_sim^T`;
  translation direction error is the angle between each camera centre's
  direction from the centroid of aligned cameras and from GT centroid. Needs
  at least 3 registered cameras with GT; otherwise returns an `error` field.
* **Scale:** similarity scale is reported (`similarity_scale`) because SfM has
  no absolute scale; GT positions are in Middlebury units.

---

## 13. Export and visualization — `src/sfm/export.py`, `visualize.py`

`export_ply` writes an ASCII PLY with `x y z red green blue` vertices; colors
are sampled from images at keypoints (`estimate_point_colors`) or default gray.
`export_cameras_json` stores per-image `R`, `t`, `camera_center`, `K`, camera
name and registration flag. `export_metrics_json` converts NumPy types to plain
JSON via `numpy_to_builtin`. `visualize.py` draws match correspondences,
reprojection error histograms before/after BA, and a matplotlib 3D scatter of
points with camera centres/orientation frusta.

---

## 14. Experiment harness — `scripts/run_experiments.py`

Reads `configs/experiments.yaml`, builds a task per setting × seed (>=3 seeds),
merges overrides into base config, derives data loaders for templeRing,
failure-proxy transforms (`blur`, `weak_texture`, `poor_light`,
`moving_object` on a 12-view angular templeRing arc; `flat_wall` and
`pure_rotation` via rendered homography warps of one templeRing view), calls
`run_reconstruction`, saves each run as JSON atomically, then aggregates CSVs
and plots. Existing records are reused unless `--force`. Derived/synthetic
provenance is recorded in metrics and appears in CSV `notes`.

---

## 15. Likely interview questions and answers

**Q: Why normalize points before the 8-point algorithm?**
A: Pixel coordinates are large (~hundreds) and skewed; Hartley normalization
centres and scales points so the design matrix is well conditioned, reducing
sensitivity to noise. We denormalize with `F = T2^T F_norm T1`.

**Q: Why enforce rank 2 on F and singular values (1,1,0) on E?**
A: A true fundamental matrix has rank 2 (det F = 0); the 8-point linear
solution is full rank under noise, so we zero the smallest singular value. For
a calibrated camera, `E = K^T F K` must have two equal non-zero singular values
and one zero; projecting to (1,1,0) removes noise in those singular values.

**Q: Why four solutions for E, and how do we choose?**
A: Decoupling `E = t^ × R` gives two rotations from `U W V^T` / `U W^T V^T`
and translation `±u3`. Only one combination puts the reconstructed points in
front of both cameras; cheirality triangulates and counts `z > 0` in both.

**Q: Why Sampson error instead of algebraic error?**
A: The algebraic residual `x2^T F x1` is not geometric and is scale/position
dependent. Sampson error is a first-order approximation to the distance from
the point to the epipolar line in both images, in pixels, so the threshold has
geometric meaning.

**Q: How does RANSAC pick the iteration count?**
A: With inlier fraction `w` and minimal sample size `s`, all-inlier probability
is `w^s`, so `log(1-confidence)/log(1-w^s)` iterations are needed. We update
this adaptively as the best inlier ratio improves, capped by `max_iters`.

**Q: Why does DLT PnP fail on planar points, and what do we do?**
A: A planar 3D point set has centred rank 2, making the homogeneous DLT system
rank deficient; the linear solution is ambiguous. `planar_ratio` detects it and
raises; RANSAC skips those minimal samples and reports planar rejections. In
practice a planar scene is also rejected at initial-pair selection via the
homography test.

**Q: Why refine the PnP pose nonlinearly after linear DLT?**
A: 6-point DLT minimizes algebraic error and is ill-conditioned on noisy
triangulated points. Minimizing pixel reprojection error with
`least_squares` on inliers moves the pose into the correct basin and expands
the inlier set; we repeat inlier re-evaluation up to 3 times.

**Q: Why fix the first camera in BA, and how is scale handled?**
A: Fixing the first camera removes the 6-DOF rigid gauge (global rotation +
translation). Overall scale is also unobservable in SfM; the initial pair
baseline is fixed to 1 and `anchor_cameras` renormalizes the baseline after
global BA. Local BA with only one observed fixed camera has a residual scale
gauge, which `_gauge_fix_local_ba` removes relative to pre-BA geometry.

**Q: Why pass `jac_sparsity` to `least_squares`?**
A: Each residual depends on 6 camera parameters and 3 point parameters. With a
sparse pattern, finite-difference Jacobian columns can be evaluated in groups
using graph coloring instead of perturbing each parameter individually, which
is much faster for thousands of points.

**Q: Why use Huber loss?**
A: Squared loss lets a few mismatched observations dominate. Huber is quadratic
near zero and linear for large residuals (threshold `f_scale`), reducing the
influence of residual outliers.

**Q: How are tracks built and why the "consistent" union-find?**
A: Matches between pairs are edges between `(image, feature)` nodes. A naive
union-find can merge two nodes from the same image (conflicting matches),
creating an impossible track. We only union components whose image sets are
disjoint, so each track has at most one keypoint per image.

**Q: Why exhaustively match templeRing?**
A: Its image filenames are not ordered by camera azimuth; sequential window
matching misses most true overlapping pairs. Exhaustive matching (1081 pairs)
plus geometric verification finds enough verified pairs for 47/47
registration.

**Q: How do we evaluate without absolute scale?**
A: Align estimated camera centres to ground truth with Umeyama's similarity
transform (rotation, translation, scale) and report residual position RMSE,
rotation error after aligning rotations, and translation direction error. We
do not report depth error (no reliable depth reference).

**Q: What are the pipeline's main assumptions and limitations?**
A: Static rigid scene, fixed known intrinsics, single camera, enough texture
and overlap, non-pure-rotation motion, and no rolling shutter. The pipeline is
sparse (no dense reconstruction), computes PnP for each new image, and does
not retry failed images after changing thresholds. BA uses a finite evaluation
budget (`max_nfev`), so in some runs it stops at the cap before full
convergence.
