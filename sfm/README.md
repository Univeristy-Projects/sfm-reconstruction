# Incremental Structure-from-Motion (SfM) project

A self-contained, CPU-only incremental SfM pipeline for a static scene observed
by one calibrated camera. Feature descriptors are detected with SIFT (default)
or ORB, matched by our own ratio-test + mutual-nearest-neighbour code, verified
with our own normalized 8-point / RANSAC, triangulated by DLT, registered by
6-point DLT PnP inside RANSAC, and refined by our own sparse Huber bundle
adjustment using `scipy.optimize.least_squares`.

Everything in the "implement yourself" column of `SFM_AGENT_PLAN.md` is written
in `src/sfm`. OpenCV is used only for image/video I/O, resizing, SIFT/ORB
detection/description, chessboard calibration, undistortion, Gaussian blur /
warping for experiment proxies, and visualization drawing. The main pipeline
never calls `cv2.findEssentialMat`, `cv2.findFundamentalMat`,
`cv2.recoverPose`, `cv2.triangulatePoints`, `cv2.solvePnP*`, `BFMatcher` or
`FlannBasedMatcher` (a test greps for these calls).

Scope: sparse SfM only — no GUI, no learned matchers, no dense reconstruction.

---

## 1. Environment actually used for the reported runs

* OS: Ubuntu Linux (`x86_64`)
* Python: **3.14.4** from the existing repository virtual environment
  `.venv/bin/python` (no additional venv was created)
* Packages:

| Package | Version |
| --- | --- |
| numpy | 2.5.5 |
| scipy | 1.18.1 |
| opencv-python (`cv2`) | 5.1.0.95 (reports `5.1.0`) |
| matplotlib | 3.11.2 |
| PyYAML | 6.0.5 |
| pytest | 9.2.0 |

The code is plain Python 3.10+ / NumPy / SciPy / OpenCV and has no
Linux-specific calls. On Windows, use
`.venv\Scripts\python.exe` instead of `.venv/bin/python`.

### Fresh setup (Linux/macOS/Windows)

```bash
python3 -m venv .venv
# Linux/macOS:
.venv/bin/python -m pip install -r sfm/requirements.txt
# Windows:
# .venv\Scripts\python.exe -m pip install -r sfm\requirements.txt
```

All commands below are written from the **repository root** (the folder that
contains `sfm/`). Replace `.venv/bin/python` with
`.venv\Scripts\python.exe` on Windows.

---

## 2. Dataset files used

Datasets are **not committed** to git (see `.gitignore`). The bundled/reported
runs used the Middlebury multi-view datasets placed at:

```
sfm/data/templeRing/   # 47 PNG images, 640x480 + templeR_par.txt (K, R, t ground truth)
sfm/data/dinoRing/     # 48 PNG images, 640x480 + dinoR_par.txt (secondary low-texture case)
```

Source: Middlebury Multi-View Stereo dataset,
<https://vision.middlebury.edu/mview/data/> (`templeRing`, `dinoRing`).
Each `*_par.txt` line gives `image_name` followed by row-major `K` (3x3),
`R` (3x3) and `t` (3,1) in the convention `x_cam = R X + t`, so the same file
serves both as calibration (K) and ground-truth poses.

**No team-recorded phone videos were available in this workspace.** The
failure-case experiments therefore use clearly labelled derived/synthetic
proxies generated from the templeRing data (transforms are applied in code and
recorded in each run's `metrics.json`/CSV provenance field). The pipeline does
accept user images and phone videos — see Sections 5 and 6.

---

## 3. Quick start: main templeRing reconstruction

`configs/templeRing.yaml` is `configs/default.yaml` with
`matching.exhaustive: true` (templeRing filenames are **not** in angular camera
order, so neighbours-in-filename are not neighbours in viewpoint) and
`output.dir: results/templeRing_main`.

```bash
.venv/bin/python sfm/scripts/run_sfm.py \
  --config sfm/configs/templeRing.yaml \
  --source sfm/data/templeRing \
  --calibration sfm/data/templeRing/templeR_par.txt \
  --gt-par sfm/data/templeRing/templeR_par.txt \
  --output-dir sfm/results/templeRing_main \
  --motion-type "ring orbit around object" \
  --lighting "studio static" \
  --texture "rich plaster texture"
```

Saved results from this exact command are in
`sfm/results/templeRing_main/` (see `docs/REPORT_DATA.md` for the full table):

* registered images: **47 / 47 (100%)** (target >= 90%)
* mean reprojection error after BA: **0.3049 px** (target < 1.0 px)
* median camera rotation error vs GT: **0.4969 deg** (target < 2 deg)
* total runtime: **126.69 s** on this machine
* outputs: `points.ply`, `cameras.json`, `metrics.json`, `config_used.yaml`,
  `match_visualization.png`, `reconstruction_3d.png`,
  `reprojection_histogram.png`

For a different folder of images with default `window: 3` sequential matching
(use this when filenames are in capture order):

```bash
.venv/bin/python sfm/scripts/run_sfm.py \
  --source path/to/images \
  --calibration sfm/results/calibration.json \
  --output-dir sfm/results/my_scene
```

Without `--calibration` and `--gt-par`, the pipeline falls back to approximate
intrinsics (`focal = focal_length_factor * max_inner_dim`, default 1.2) and logs
a warning. That is only a convenience for debugging; calibrate the same camera
before trusting reconstructions.

Useful CLI overrides (`run_sfm.py --help`): `--seed`, `--detector sift|orb`,
`--max-side`, `--max-features`, `--ratio`, `--window`, `--exhaustive`,
`--ransac-threshold`, `--ba-mode full|final|none`, `--no-undistort`,
`--frame-step`, `--blur-threshold`, `--motion-threshold`,
`--frame-output-dir`.

---

## 4. Camera calibration

```bash
.venv/bin/python sfm/scripts/calibrate.py \
  --images path/to/chessboard_images \
  --pattern 9 6 \
  --square-size 25 \
  --output sfm/results/calibration.json \
  --debug-dir sfm/results/calibration_debug
```

`--pattern COLS ROWS` is the number of **inner corners** per row and column.
`--debug-dir` writes detected-corner previews. The saved JSON contains `K`,
`distortion` (k1, k2, p1, p2, k3), image size, RMS reprojection error and
metadata. A Middlebury `*_par.txt` file is also accepted by `--calibration` and
`--gt-par` directly.

---

## 5. Running on a video

```bash
.venv/bin/python sfm/scripts/run_sfm.py \
  --source path/to/video.mp4 \
  --calibration sfm/results/calibration.json \
  --frame-step 5 \
  --blur-threshold 30 \
  --motion-threshold 0.8 \
  --frame-output-dir sfm/results/my_video_frames \
  --output-dir sfm/results/my_video
```

Frames are sampled every `frame_step`, rejected when variance of Laplacian is
below `blur_threshold` (too blurry) or mean absolute difference from the last
kept frame is below `motion_threshold` (too little motion), resized to
`data.max_side`, and written to the frame directory for reuse.

---

## 6. Reproducing all experiments and tests

One command regenerates every experiment table/plot from saved per-run records:

```bash
.venv/bin/python sfm/scripts/run_experiments.py \
  --config sfm/configs/experiments.yaml \
  --results-dir sfm/results \
  --workers 8
```

* Every setting in `configs/experiments.yaml` is run with seeds `0, 1, 2`.
* Each run is saved atomically to
  `results/experiments/runs/<experiment>/<setting>_seed<seed>.json`
  (full config + metrics). Existing records are reused; pass `--force` to
  overwrite, `--only name1,name2` to restrict experiments, `--seeds 0` to
  restrict seeds, and `--aggregate-only` to rebuild CSVs/plots without running.
* Aggregate outputs: `results/experiments/runs_all.csv`,
  `summary_<experiment>.csv`, `summary_all.csv`, and
  `results/experiments/plots/<experiment>.png`.
* The experiment runner sets per-worker BLAS/OpenCV threads to 1 and runs
  `workers` processes in parallel; each run's own `timings` are wall-clock for
  that run. Timings depend on machine load, so prefer comparing algorithms on
  accuracy metrics and treat runtimes as approximate.

The saved suite has **54 run records** (18 settings x 3 seeds). In summary
(full tables in `docs/REPORT_DATA.md`):

* SIFT registers 47/47 images on all 3 seeds; ORB registers only 2, 14 and 12
  of 47 (mean 19.9%, missing the >=90% target despite reaching
  `max_features=2000`).
* Local + global BA registers 47/47 on every seed; no BA and final-BA-only
  register 38/47 on seed 0 (mean 44/47 = 93.6%). Final BA alone lowers the
  mean error of the registered reconstruction from 1.723 to 0.459 px, while
  local + global BA reaches 0.289 px and 100% registration.
* All ratio-test (0.60/0.75/0.90) and RANSAC-threshold (0.5/1/2/4 px) settings
  register 47/47; default 0.75 and 1.0 px give the best balance of accuracy
  and point count.
* All six failure proxies (blur, weak texture, poor light, moving object,
  flat wall, pure rotation) stop at `initial_pair` with 0/12 registered; the
  measured evidence and causes are in `docs/REPORT_DATA.md`.

Tests:

```bash
.venv/bin/python -m pytest sfm/tests -q
```

The suite covers config/I/O, synthetic projection, calibration, SIFT/ORB and
matching, generic RANSAC, normalized 8-point, E decomposition/cheirality,
homography, triangulation/filtering, PnP and planar degeneracy, tracks, BA and
sparsity, metrics/Umeyama, exports/visualization, failure reporting, a
forbidden-API guard, and a small 5-view templeRing end-to-end smoke test.

---

## 7. Configuration

`configs/default.yaml` documents every option. Key sections:

* `data`: max side, video sampling/filters, undistort flag, approximate focal.
* `features`: `detector: sift|orb`, `max_features`, SIFT/ORB parameters.
* `matching`: `ratio` (Lowe, default 0.75), `cross_check`, `window` (default 3),
  `exhaustive`, `geometric_verification`,
  `verification_min_matches` (15), `verification_max_iters` (500).
* `two_view`: Sampson RANSAC threshold (1.0 px), confidence/iters, homography
  test thresholds.
* `initial_pair`: min inliers (50), min median triangulation angle (5 deg),
  max homography inlier ratio (0.75).
* `triangulation`: max reprojection error 4 px, min ray angle 2 deg.
* `pnp`: min inliers 30, reprojection threshold 4 px, RANSAC settings,
  planar singular-value ratio threshold 0.01.
* `bundle_adjustment`: `mode: full|final|none`, local window 5, global every 5,
  max function evaluations 60, Huber loss, outlier reprojection threshold 4 px.
* `seed`: all per-pair RANSAC and video-filter seeds are derived from this.

---

## 8. Outputs

Every run with `save_outputs=True` writes to its output directory:

| File | Content |
| --- | --- |
| `points.ply` | ASCII PLY point cloud with RGB colors sampled from images |
| `cameras.json` | per-image `R`, `t`, camera center, `K`, registered flag and names |
| `metrics.json` | all metrics, timings, verification/track/BA/PnP details, dataset metadata, GT errors |
| `config_used.yaml` | exact merged config (including CLI overrides) |
| `match_visualization.png` | sample verified keypoint matches between an image pair |
| `reconstruction_3d.png` | 3D point cloud + camera centers/orientations |
| `reprojection_histogram.png` | reprojection error histograms before and after BA |

Failed runs still save consistent `metrics.json`, empty cloud/cameras, and
`failure_stage` / `failure_reason` explaining where and why registration
stopped.

---

## 9. Datasets and failure-case proxies

| Dataset | Purpose | Source / provenance |
| --- | --- | --- |
| Synthetic scenes (`src/sfm/synthetic.py`) | unit tests and exact error checks | generated |
| `templeRing` (47 images, 640x480) | main evaluation | Middlebury MVS dataset, downloaded |
| `dinoRing` (48 images, 640x480) | low-texture secondary case | Middlebury MVS dataset, downloaded |
| Failure cases | failure analysis | **derived/synthetic proxies** from templeRing because no team-recorded videos exist; see `docs/REPORT_DATA.md` for exact transforms |

`dinoRing` is an honest hard-case failure with the current SIFT/default
thresholds: only 2 of 48 images register (the initial pair), 905 of 1,128 image
pairs have fewer than 15 raw matches, and triangulation yields 1 point, so no
further image reaches the 30 2D-3D correspondence minimum for PnP. The full
measurements are in `docs/REPORT_DATA.md` Section 3. The main `templeRing`
acceptance targets are all met.

---

## 10. Documents

* `docs/EXPLAIN.md` — stage-by-stage math, code map, assumptions, failure
  modes, and interview questions with answers.
* `docs/REPORT_DATA.md` — measured tables, figure paths, failure-case
  analysis, limitations and future work, all sourced from saved runs.

The authoritative assignment specification is `../SFM_AGENT_PLAN.md`.
