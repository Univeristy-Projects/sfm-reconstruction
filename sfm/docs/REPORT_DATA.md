# Measured results and report data

This document contains **only numbers read from saved run artifacts** under
`sfm/results/`. Every table/figure path is given so the team can cite it in the
report. No numbers or references in this document were invented. Literature
citations must be added by the team; none are fabricated here.

All runs below used the repository environment described in `README.md`:
Ubuntu Linux, Python 3.14.4 (`.venv/bin/python`), NumPy 2.5.5, SciPy 1.18.1,
OpenCV 5.1.0.95, Matplotlib 3.11.2, PyYAML 6.0.5, pytest 9.2.0.

---

## 1. Datasets

| Dataset | Source | Images | Resolution | Motion type | Lighting | Texture | Provenance |
| --- | --- | --- | --- | --- | --- | --- | --- |
| templeRing | Middlebury MVS (`vision.middlebury.edu/mview/data/`) | 47 | 640 x 480 | ring orbit around object (translation + rotation, ~4.7 deg/view from GT azimuths) | static studio | rich plaster-temple texture | downloaded dataset, calibration + GT from `templeR_par.txt` |
| dinoRing | Middlebury MVS (`vision.middlebury.edu/mview/data/`) | 48 | 640 x 480 | ring orbit around object | static studio | low-texture dinosaur model | downloaded dataset, calibration + GT from `dinoR_par.txt` |
| Failure cases (6) | derived/synthetic proxies from templeRing | 12 per case | 640 x 480 | see Section 5 | see Section 5 | see Section 5 | **no team-recorded videos exist in workspace**; transforms generated in `scripts/run_experiments.py` and recorded in each run's `metrics.json` / CSV `notes` |

The six failure cases are: Gaussian blur; weak texture; poor light; moving
textured foreground patch; flat planar wall; pure camera rotation. The first
four perturb a 12-view arcing subset of templeRing
(`templeR0041, 0040, 0006, 0007, 0008, 0009, 0010, 0011, 0012, 0039, 0038,
0037`, ordered by GT azimuth 68.3 to 147.7 deg). The last two use homography
warps of a single templeRing image (`templeR0007.png`) to guarantee a planar
scene / zero-baseline rotation, so they have no valid GT camera poses
(`gt_par=None`).

---

## 2. Canonical main run: templeRing (47 images)

**Command**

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

**Saved artifacts:** `sfm/results/templeRing_main/` containing `metrics.json`,
`points.ply`, `cameras.json`, `config_used.yaml`, `match_visualization.png`,
`reconstruction_3d.png`, `reprojection_histogram.png`.

### 2.1 Acceptance targets

| Metric | Target | Measured | Pass? |
| --- | --- | --- | --- |
| Registered images | >= 90% (>= 42.3 of 47) | **47 / 47 = 100.0%** | yes |
| Mean reprojection error after BA | < 1.0 px | **0.3049 px** | yes |
| Median camera rotation error vs GT | < 2.0 deg | **0.4969 deg** | yes |

### 2.2 Reconstruction and matching statistics

| Metric | Value |
| --- | --- |
| Input images | 47 |
| Registered images | 47 (100.0%), 0 unregistered |
| 3D points | 6646 |
| Mean / median / max track length (final points) | 4.4586 / 4.0 / 19 |
| Tracks built before point filtering | 6888 (mean length 4.4505) |
| Features detected (total / median / min / max) | 40849 / 875 / 597 / 1000 |
| Raw ratio+cross-check matches | 67242 |
| Pairwise geometric verification (pairs in / kept) | 1081 / 270 (413 dropped too few matches, 398 RANSAC failed) |
| Matches after verification | 50856 |
| Initial pair | images 43 & 44 (`templeR0044.png`, `templeR0045.png`), 562/562 inliers (100%), median triangulation angle 8.22 deg, homography ratio 0.735 |
| Initial-pair candidate counters | 235 tested, 176 accepted, 36 too few inliers, 35 too few matches, 23 homography rejected |
| Incremental PnP accepted / rejected | 45 / 0; mean PnP inlier ratio 0.9807; 254 near-planar minimal samples skipped |
| Outlier 3D points removed (all BA steps) | 92 |
| BA mode | `full` (local window 5 + global every 5 + final global) |
| BA calls | 45 local, 9 periodic global + 1 final global (55 total); all reached the `max_nfev=60` cap |

### 2.3 Reprojection error and GT accuracy

| Metric (pixels) | Before final BA | After final BA |
| --- | --- | --- |
| Mean | 0.305219 | **0.304916** |
| Median | 0.176732 | 0.176221 |
| RMSE | 0.621169 | 0.620543 |
| 95th percentile | 0.901991 | 0.901753 |
| Max | 32.215409 | 32.212310 |
| Observations | 29632 | 29632 |

BA history shows local BA making the larger reductions at each new
registration (first local BA: mean 0.8500 -> 0.2429 px; mean local-BA
post-error across 45 calls = 0.3189 px). The final global BA changes the mean
only slightly (0.3052 -> 0.3049 px) because it stops at the
`max_nfev=60` budget (solver status 0, "maximum number of function
evaluations is exceeded"). The surviving max-error observation is an
observation of a point whose mean track error is below the 4 px outlier
threshold; outliers are removed by mean reprojection error, not per-observation.

Ground truth comparison after Umeyama similarity alignment (47 cameras):

| GT metric | Value |
| --- | --- |
| Evaluated cameras | 47 |
| Position RMSE | 0.005837 (GT units) |
| Position mean / max | 0.004485 / 0.015305 |
| Rotation error mean / median / max | 0.5626 / **0.4969** / 1.7683 deg |
| Translation direction error mean / median / max | 0.4455 / 0.3087 / 1.5762 deg |
| Similarity scale recovered | 0.079802 |

### 2.4 Stage timings (single run, wall-clock seconds)

| Stage | Seconds |
| --- | --- |
| features (SIFT) | 1.03 |
| matching (exhaustive, NumPy ratio+cross-check) | 12.23 |
| match verification (F RANSAC per pair) | 22.21 |
| tracks (consistent DSU) | 0.10 |
| initial pair selection + two-view init | 6.73 |
| triangulation during incremental loop | 0.56 |
| PnP registration | 5.16 |
| local BA | 36.60 |
| outlier removal | 4.85 |
| global BA | 37.14 |
| **total** | **126.69** |

### 2.5 Output figures and files (canonical run)

| Path | Content |
| --- | --- |
| `sfm/results/templeRing_main/points.ply` | 6646-vertex colored sparse cloud |
| `sfm/results/templeRing_main/cameras.json` | 47 registered camera poses + K |
| `sfm/results/templeRing_main/metrics.json` | all metrics, timings, per-stage details, GT errors |
| `sfm/results/templeRing_main/config_used.yaml` | exact config used |
| `sfm/results/templeRing_main/match_visualization.png` | verified matches between an image pair |
| `sfm/results/templeRing_main/reconstruction_3d.png` | 3D point cloud + camera poses plot |
| `sfm/results/templeRing_main/reprojection_histogram.png` | reprojection error before/after BA |

---

## 3. Secondary hard case: dinoRing (low texture)

**Command** (same config except source/output; exhaustive matching on):

```bash
.venv/bin/python sfm/scripts/run_sfm.py \
  --config sfm/configs/templeRing.yaml \
  --source sfm/data/dinoRing \
  --calibration sfm/data/dinoRing/dinoR_par.txt \
  --gt-par sfm/data/dinoRing/dinoR_par.txt \
  --output-dir sfm/results/dinoRing_main \
  --motion-type "ring orbit around object" \
  --lighting "studio static" \
  --texture "low-texture dinosaur model"
```

**Saved artifacts:** `sfm/results/dinoRing_main/metrics.json`, `points.ply`,
`cameras.json`, `config_used.yaml`, `match_visualization.png`,
`reconstruction_3d.png`, `reprojection_histogram.png` (run log:
`sfm/results/dinoRing_main_run.log`).

| Metric | Measured |
| --- | --- |
| Input / registered images | 48 / **2** (4.17%; only initial pair `dinoR0027.png`, `dinoR0029.png`) |
| Pipeline success flag | `true` (defined as >=2 initial cameras registered), but acceptance targets are NOT met |
| Incremental stop reason | `remaining images have too few 2D-3D correspondences (max=1, min_inliers=30)` |
| Detected features total / median / min / max | 7252 / 148.5 / 74 / 221 |
| Raw matches / after verification | 16778 / 8416 |
| Verified pairs input / kept | 1128 / 172 (905 dropped too few matches, 51 RANSAC failed) |
| Tracks built | 1083 (mean length 4.79) |
| Initial pair | 105 inliers (94.6% of 111 matches), median angle 11.92 deg, homography ratio 0.686; 27/103 tested pairs accepted |
| Final 3D points | 1 (seen in 12 views), mean track length 12.0 |
| PnP attempts accepted / rejected | 0 / 0 (no image reached the 30-correspondence minimum) |
| Final BA | global final only; single surviving observation pair mean error 2.6517 -> 1.5738 px (`n=2`) |
| Total runtime | 25.87 s |

**Interpretation (measured evidence):** dinoRing is a low-texture hard case:
the SIFT detector finds a median of only 148.5 features per image (vs 875 on
templeRing) despite the same `max_features=2000`; 905 of 1128 pairs have fewer
than 15 raw matches and are dropped before verification. Triangulation leaves
only 1 3D point, so no unregistered image can collect 30 2D-3D correspondences
for PnP and the incremental stage stops after the initial pair. GT evaluation
is unavailable because fewer than 3 cameras registered. This is an honest
hard-case failure and motivates the weak-texture limitation/future work: more
sensitive local features, relaxed PnP initialization/track seeding, or
multi-scale/contrast enhancement would be needed; none was added here because
the project scope keeps SIFT/ORB and specified thresholds.

---

## 4. Experiments (3 seeds: 0, 1, 2)

**Regenerate everything from config:**

```bash
.venv/bin/python sfm/scripts/run_experiments.py \
  --config sfm/configs/experiments.yaml \
  --results-dir sfm/results --workers 8
```

**Saved artifacts:**

* Per-run records: `sfm/results/experiments/runs/<experiment>/<setting>_seed<seed>.json`
* All runs table: `sfm/results/experiments/runs_all.csv`
* Per-experiment summaries (mean and sample std across seeds unless fewer
  than 2 valid numeric values): `sfm/results/experiments/summary_<experiment>.csv`
* Combined summary: `sfm/results/experiments/summary_all.csv`
* Plots: `sfm/results/experiments/plots/<experiment>.png`

Each setting in each experiment is run for seeds 0, 1, 2 with the same
`configs/templeRing.yaml` base unless the setting overrides a parameter. A run
is one complete SfM reconstruction; reported std is across seeds. For
settings where some seeds fail, accuracy cells aggregate only numeric values
from successful runs and the table reports `successful_runs` out of `n_runs`
and the failure stage(s). Runtime numbers are wall-clock under 8 parallel
workers with 1 BLAS/OpenCV thread per worker, so they are approximate and
machine-load dependent.

### 4.1 SIFT vs ORB (`summary_sift_vs_orb.csv`, `plots/sift_vs_orb.png`)

| Setting | Completed runs | Registered images | Registration | 3D points | Median features/image | Verified pairs kept (of 1081) | Mean reproj. after BA (px) | GT rotation median (deg) | Runtime (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SIFT | 3/3 | 47.0 ± 0.0 | 100.0% | 6651.0 ± 4.6 | 875.0 ± 0.0 | 268.0 ± 2.0 | 0.289 ± 0.014 | 0.473 ± 0.047 | 160.7 ± 45.3 |
| ORB | 3/3 | 9.33 ± 6.43 | 19.9% | 2259 ± 1691 | 2000.0 ± 0.0 | 213.7 ± 0.6 | 0.568 ± 0.230 | 26.662 ± 13.537* | 515.7 ± 31.3 |

\*ORB GT rotation is averaged only over the 2 seeds (1 and 2) that
registered at least 3 images for GT evaluation; ORB seed 0 registered only 2
images. ORB has `successful_runs = 3/3` because the pipeline's success flag
means a reconstruction with at least 2 cameras was started, **not** that the
>=90% target was met: ORB registered 2, 14 and 12 of 47 images
(mean 19.9%), far below target. Its reprojection and rotation numbers are
therefore only for partial reconstructions. ORB hit the
`max_features=2000` detector cap on every image yet produced fewer verified
pairs (`213.7` vs `268.0`) and shorter tracks (`mean 3.64 ± 0.46` vs
`4.46 ± 0.00`), and took ~3.2x longer because exhaustive matching runs on 2000
descriptors per image. SIFT is the clear default on templeRing: 47/47
registered on every seed, lowest rotation error (<0.5 deg median), and 0.289
px mean reprojection error.

### 4.2 Bundle-adjustment modes (`summary_ba_modes.csv`, `plots/ba_modes.png`)

| Setting | Completed runs | Registered images | Registration | 3D points | Mean reproj. before BA (px) | Mean reproj. after BA (px) | GT rotation median (deg) | Runtime (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `no_ba` | 3/3 | 44.0 ± 5.2 | 93.6% | 6356 ± 663 | 1.723 ± 0.177 | 1.723 ± 0.177 | 0.651 ± 0.208 | 58.1 ± 0.7 |
| `final_ba_only` | 3/3 | 44.0 ± 5.2 | 93.6% | 6257 ± 654 | 1.723 ± 0.177 | 0.459 ± 0.117 | 0.652 ± 0.208 | 68.6 ± 8.9 |
| `local_plus_global_ba` | 3/3 | 47.0 ± 0.0 | 100.0% | 6651 ± 5 | 0.290 ± 0.014 | 0.289 ± 0.014 | 0.473 ± 0.047 | 137.8 ± 3.6 |

* `no_ba` skips BA, so before/after are identical. `final_ba_only` runs only
  the final global BA and reduces the mean error of the *already
  registered* reconstruction from 1.723 to 0.459 px, but does not recover
  images that failed incremental registration.
* For both `no_ba` and `final_ba_only`, seed 0 registered only 38/47 images
  (80.9%, below the 90% target); seeds 1 and 2 registered 47/47, giving the
  44.0 ± 5.2 mean (93.6%). With local + global BA, all three seeds registered
  47/47, and local BA keeps points accurate during incremental registration,
  which is why its pre-final error is already 0.290 px and registration is
  100%.
* All three settings have GT rotation median below 2 deg, but `no_ba` misses
  the <1 px reprojection target (1.723 px) and both `no_ba` and
  `final_ba_only` miss the 90% registration target on seed 0 (38/47 = 80.9%).
  Only `local_plus_global_ba` meets all three targets on every seed. This is
  direct evidence that local BA is important not just for final accuracy but
  for maintaining the incremental reconstruction.

### 4.3 Ratio test threshold (`summary_ratio_test.csv`, `plots/ratio_test.png`)

| Setting | Completed runs | Registered | 3D points | Raw matches | Verified matches | Verified pairs kept | Mean reproj. after BA (px) | GT rotation median (deg) | Runtime (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `ratio_0.60` | 3/3 | 47/47 | 6526 ± 12 | 40364 ± 0 | 37003 ± 38 | 215.0 ± 1.7 | 0.229 ± 0.030 | 0.841 ± 0.377 | 100.2 ± 9.1 |
| `ratio_0.75` | 3/3 | 47/47 | 6651 ± 5 | 67242 ± 0 | 50846 ± 18 | 268.0 ± 2.0 | 0.289 ± 0.014 | 0.473 ± 0.047 | 129.2 ± 7.1 |
| `ratio_0.90` | 3/3 | 47/47 | 5855 ± 13 | 159439 ± 0 | 62039 ± 45 | 310.3 ± 0.6 | 0.358 ± 0.010 | 0.724 ± 0.423 | 187.9 ± 7.6 |

All three thresholds still register all 47 images on all seeds. The stricter
0.60 test discards ~40% of raw matches (40,364 vs 67,242) and gives the lowest
mean reprojection error (0.229 px) on fewer points (6526), but its GT rotation
median is higher (0.841 deg) than 0.75's 0.473 deg. The looser 0.90 test
accepts ~2.4x more raw matches (159,439) and more verified pairs (310 vs 268),
but has slightly higher reprojection error (0.358 px), fewer final 3D points
(5855) and is ~1.45x slower. The default 0.75 gives the best GT rotation
median and the most 3D points in these runs; 0.60 has the lowest reprojection
error but a rotation-error spread that overlaps 0.75's upper tail
(0.841 - 0.377 = 0.464 vs 0.473). Across seeds, 0.75 remains the balanced
choice.

### 4.4 RANSAC threshold (`summary_ransac_threshold.csv`, `plots/ransac_threshold.png`)

| Setting | Completed runs | Registered | 3D points | Verified matches | Verified pairs kept | Mean reproj. after BA (px) | GT rotation median (deg) | Runtime (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `threshold_0.5px` | 3/3 | 47/47 | 6515 ± 14 | 48142 ± 62 | 258.7 ± 0.6 | 0.243 ± 0.014 | 0.467 ± 0.199 | 137.3 ± 3.3 |
| `threshold_1.0px` | 3/3 | 47/47 | 6651 ± 5 | 50846 ± 18 | 268.0 ± 2.0 | 0.289 ± 0.014 | 0.473 ± 0.047 | 152.7 ± 19.2 |
| `threshold_2.0px` | 3/3 | 47/47 | 6609 ± 7 | 52157 ± 17 | 275.0 ± 1.0 | 0.335 ± 0.029 | 0.938 ± 0.438 | 154.9 ± 14.7 |
| `threshold_4.0px` | 3/3 | 47/47 | 6460 ± 20 | 53097 ± 77 | 288.3 ± 4.9 | 0.361 ± 0.019 | 0.786 ± 0.416 | 129.5 ± 13.2 |

All thresholds register 47/47, but tighter thresholds give cleaner two-view
geometry: 0.5 px keeps fewer verified matches/pairs (48,142 matches, 258.7
pairs) and achieves the lowest mean reprojection error (0.243 px) and a
rotation median of 0.467 deg (though with larger across-seed std 0.199 deg);
1.0 px gives 0.289 px and 0.473 deg with the smallest rotation std 0.047 deg;
looser 2.0/4.0 px retain more matches/pairs but admit geometrically looser
correspondences, raising reprojection error (0.335/0.361 px) and GT rotation
error (0.938/0.786 deg). The default 1.0 px is a good bias/variance balance,
and all settings remain within the <1 px and <2 deg acceptance thresholds on
average. Runtimes are wall-clock under 8 parallel workers and vary with
RANSAC iteration counts and machine load; do not compare them as isolated
single-thread timings.

---

## 5. Failure-case analysis

Seed variation here changes the algorithm RANSAC seeds (feature detection,
matching verification, PnP) while the proxy image transform itself is
deterministic from `failure_dataset.transform_seed` (2026). Full per-run records
are in `sfm/results/experiments/runs/failure_cases/`.

| Case (proxy) | Stop stage / registered | Median features/image | Raw matches / verified matches | Verified pairs kept (of 66) | Tracks | Initial-pair outcome (seeds 0 / 1 / 2) | Runtime (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Blur | `initial_pair`, 0/12 | 55.0 ± 0.0 | 725 / 215 ± 25 | 10.3 ± 1.5 | 115.3 ± 8.5 | Verified pairs 12 / 10 / 9; pairs tested 0 / 1 / 0; remaining 12 / 9 / 9 fall below 30 matches; seed 1's tested pair has too few inliers; 0 accepted | 0.99 ± 0.05 |
| Weak texture | `initial_pair`, 0/12 | 16.5 ± 0.0 | 300 / 34 ± 1 | 2.0 ± 0.0 | 24.3 ± 0.6 | Only 2 verified pairs per seed, both below 30 matches; 0 tested, 0 accepted | 0.48 ± 0.00 |
| Poor light | `initial_pair`, 0/12 | 50.0 ± 0.0 | 473 / 171 ± 10 | 6.7 ± 0.6 | 87.0 ± 2.6 | 2 pairs tested per seed, both fail `too_few_inliers`; another 4 / 5 / 5 fall below 30 matches; 0 accepted | 0.68 ± 0.21 |
| Moving object | `initial_pair`, 0/12 | 1863.5 ± 0.0 | 80485 / 77570 ± 34 | 66.0 ± 0.0 | 1825.3 ± 11.5 | 66 tested, `homography_rejected = 66 / 66 / 66`; 0 accepted | 15.3 ± 3.1 |
| Flat wall | `initial_pair`, 0/12 | 573.0 ± 0.0 | 27953 / 27851 ± 3 | 66.0 ± 0.0 | 831.7 ± 1.5 | 66 tested, `homography_rejected = 66 / 66 / 66`; 0 accepted | 2.09 ± 0.01 |
| Pure rotation | `initial_pair`, 0/12 | 551.5 ± 0.0 | 27138 / 27005 ± 7 | 66.0 ± 0.0 | 776.0 ± 0.0 | 66 tested, `homography_rejected = 66 / 66 / 66`; 0 accepted | 2.21 ± 0.35 |

Entries are mean ± sample std over seeds 0, 1, 2 from
`summary_failure_cases.csv`; seed-level counters come from the corresponding
run JSON files. All six cases stop before any camera is registered, so
reprojection error, point count and GT errors are undefined and recorded as
`null`/blank in the CSV; they are not reported as zero.

### 5.1 Blur

* **What happened:** reconstruction stops at `initial_pair`; no pair passes
  the minimum-match threshold.
* **Measured evidence:** median features are 55/image vs 875 on the clean
  templeRing run; 725 raw matches shrink to 215 ± 25 verified matches, and
  only 10.3 ± 1.5 of 66 pairs survive geometric verification. Across seeds
  0/1/2, 12/9/9 verified pairs fall below the 30-match initial-pair test and
  the one seed-1 pair that reaches the test has too few inliers; no initial
  pair is accepted (runtime 0.99 ± 0.05 s).
* **Cause:** Gaussian blur with `sigma=5` removes the high-frequency corners
  SIFT relies on, so few keypoints are detected and descriptors are less
  distinctive; verified matches mostly fall below the 15-match pair minimum
  and the surviving pairs cannot satisfy the 30-match / 50-inlier initial-pair
  requirements. The cause is the image formation (blur), not a bug in F/E
  estimation.
* **Proposed fix:** capture sharper frames (shorter exposure / faster shutter /
  stable camera), improve focus/lighting, or apply deblurring before feature
  detection. For video, tighten the blur rejection threshold in pre-processing
  so blurry frames are discarded rather than reconstructed.

### 5.2 Weak texture

* **What happened:** reconstruction stops at `initial_pair`; almost no pairs
  have enough matches.
* **Measured evidence:** median features are the lowest of all cases at
  16.5/image; 300 raw matches yield 34 ± 1 verified matches, and only 2 of 66
  pairs survive geometric verification. Both kept pairs have fewer than 30
  matches, so 0 pairs reach initial-pair testing and 0 are accepted
  (runtime 0.48 ± 0.00 s).
* **Cause:** downsampling by 4x, Gaussian blur and contrast scaling to 0.35
  erase local image structure; SIFT finds very few repeatable keypoints, so
  even repetitive nearby views share too few correspondences to estimate F or
  choose an initial pair.
* **Proposed fix:** acquire closer/more textured views with oblique lighting,
  apply local contrast enhancement (e.g. CLAHE) before detection, or use
  multi-scale/learned features (out of current scope). Lowering minimum
  matches alone would risk accepting false pairs and was not done.

### 5.3 Poor light

* **What happened:** reconstruction stops at `initial_pair`.
* **Measured evidence:** median features are 50/image; 473 raw matches yield
  171 ± 10 verified matches and 6.7 ± 0.6 of 66 verified pairs (6, 7, 7 across
  seeds). Only 2 pairs per seed reach the initial-pair test and both fail
  `too_few_inliers`; the remaining 4, 5 and 5 verified pairs have fewer than
  30 matches. No initial pair is accepted (runtime 0.68 ± 0.21 s).
* **Cause:** gain 0.30 compresses intensities and Gaussian sensor noise
  (`sigma=5`) swamps gradients; detected keypoints are few and their
  descriptors are noisy, so almost no pair reaches 15 verified matches or 50
  initial-pair inliers.
* **Proposed fix:** increase exposure/lighting or use a longer integration time
  at lower ISO, denoise before detection, and/or apply contrast normalization.
  Video pre-processing could raise `blur_threshold` to reject noisy/dark frames.

### 5.4 Moving object

* **What happened:** reconstruction stops at `initial_pair`; every tested pair
  is rejected by the homography test, despite abundant matches.
* **Measured evidence:** median features jump to 1863.5/image (total 22,089;
  max 2000, so the detector cap is reached on many images), producing 80,485
  raw matches and 77,570 ± 34 verified matches. All 66/66 pairs are
  homography-rejected and none is accepted; 1825 ± 12 tracks are built, with
  median and maximum track length 12 (tracks span all 12 views, consistent
  with the moving-patch appearance dominating correspondences). Runtime is
  15.3 ± 3.1 s.
* **Cause:** a synthetic high-texture random patch is overlaid on each view and
  translates across the frame. Its planar appearance dominates SIFT detection
  and matching; pair matches are explained by a homography, so the
  planar/pure-rotation rejection (`max_homography_inlier_ratio=0.75`) rejects
  all pairs. The static background is outnumbered by the moving foreground.
* **Proposed fix:** reject moving objects before/during reconstruction:
  segment tracks using multi-view consistency (triangulation residual across
  >=3 views), mask out dominant planar regions, or capture a static scene.
  A robust multi-model RANSAC could separate background F from the moving
  homography, but that is beyond the current single-model pipeline.

### 5.5 Flat wall (planar scene)

* **What happened:** reconstruction stops at `initial_pair`; all 66 pairs are
  rejected by the homography test.
* **Measured evidence:** median features are 573/image, with 27,953 raw and
  27,851 ± 3 verified matches and 831.7 ± 1.5 tracks. All 66/66 pairs are
  tested and rejected by the homography check (`homography_rejected = 66` on
  every seed); runtime 2.09 ± 0.01 s.
* **Cause:** the entire scene is a plane. Any two views are related by a
  homography, so the fundamental matrix is non-unique/degenerate (and E
  decomposition is ill-posed); the homography ratio exceeds 0.75 and the pair
  is correctly rejected as planar.
* **Proposed fix:** use a planar-homography-based pose/reconstruction method
  (compute H, decompose with calibrated K, and treat the plane as the model)
  or change the scene/capture to include non-planar structure. This is a
  different reconstruction model and is outside the current non-planar SfM
  scope.

### 5.6 Pure rotation

* **What happened:** reconstruction stops at `initial_pair`; all 66 pairs are
  rejected by the homography test.
* **Measured evidence:** median features are 551.5/image, with 27,138 raw and
  27,005 ± 7 verified matches and 776 tracks. All 66/66 pairs are tested and
  rejected by the homography check (`homography_rejected = 66` on every seed);
  runtime 2.21 ± 0.35 s.
* **Cause:** all synthetic views share the same optical centre (zero
  translation); there is no baseline and therefore no parallax. Epipolar
  geometry has zero translation, all points at infinity are consistent with a
  homography, and triangulation depth is unobservable. The homography test
  rejects the pairs as pure rotation.
* **Proposed fix:** require camera translation during capture (move sideways,
  not just pan/tilt). If only rotation exists, use rotational panorama
  stitching via the infinite homography instead of SfM; this is outside the
  project's SfM scope.

---

## 6. Limitations and future work

* **No team-recorded videos.** The video/chessboard pipeline is implemented
  and unit-tested (synthetic video encoding/filtering and synthetic chessboard
  calibration), but no real phone video was available. Failure analysis relies
  on clearly labelled derived/synthetic proxies of templeRing.
* **BA evaluation budget.** Every BA call in the canonical run stopped at the
  configured `max_nfev=60` (recorded as solver status 0, not convergence).
  Increasing `max_nfev` (e.g. 150-300) or using analytic Jacobians would
  reduce final residuals and could lower GT rotation error further, at extra
  runtime. Final mean error already meets the < 1 px target.
* **Single-threaded performance.** Matching/verification are NumPy loops in
  Python; exhaustive matching is needed for templeRing because filenames are
  not angularly ordered. Pair verification and RANSAC dominate runtime for
  large sets; parallel pair verification or vectorized matching would help.
* **Failure stops incremental loop.** The pipeline stops when all remaining
  candidate images have too few correspondences or fail PnP; it does not retry
  with relaxed thresholds or re-seed after a failed registration. This is
  honest failure reporting, but limits recovery on harder sequences.
* **Outlier filtering uses point mean error.** Individual observations with
  large error can survive if the point's mean is below threshold (max observed
  error ~32 px in the canonical run). Per-observation robust reweighting is
  done by Huber BA; explicit per-observation filtering would remove the tail.
* **Scale is unobservable.** GT comparison reports Umeyama similarity scale
  and position error in GT units; no depth error is reported (no reliable
  depth reference).
* **Assumptions.** Static rigid scene, fixed known intrinsics, adequate
  texture and overlap, and camera translation (not pure rotation / not planar).
  All are violated deliberately in the failure proxies to show where the
  pipeline stops and why.
* **Planar PnP and initial pair.** DLT PnP is linear and degenerates on nearly
  planar 3D point sets (`planar_ratio < 0.01`); planar scenes are also rejected
  by the homography test. A planar-scene solver (homography-based pose / SfM)
  would be a future extension outside this project's scope.
