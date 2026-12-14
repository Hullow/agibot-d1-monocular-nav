# agibot-d1-monocular-nav

## Human-written intro
Having access to a robust [Agibot-d1-ultra-w](https://store.agibot.com/products/d1-ultra-w), a wheeled quadruped, I set out to test out the autonomous navigation skills of the latest large AI models (at the time of testing, GPT-6.2 Astra, Fable 5.2, Gemini 4 Neon and Carbon). Lacking access to the LiDAR, I set out to create a scene mapping tool that only uses the robot's monocular wide-angle RGB camera, leveraging its ability to move to enable 3d scene reconstruction. This repo is the result of this work.

What was tested:
- Camera calibration (Charuco)
- In-place posture sweep
- 3d reconstruction with accuracy check  (distances were physically verified with a meter on the floor)
- Obstacle mapping

What remains to be tested:
- Safety-first motion planner

## Machine-written description

**Camera-only (monocular) 3D photogrammetry and conservative autonomous navigation for the AgiBot D1 Ultra-W wheeled quadruped.**

This project builds and validates an **images-only** geometry and planning pipeline — using **zero lidar, zero IMU, and zero wheel odometry** for 3D reconstruction or pose estimation. It calibrates the onboard wide-FOV RGB camera, captures stationary multi-view sequences via smooth vertical posture sweeps, reconstructs metric 3D geometry with COLMAP/PyCOLMAP and OpenMVS, validates absolute metric scale on independent objects, and generates top-down 2D clearance maps and conservative swept-volume motion plans.

---

### Pipeline Architecture

| Stage | Script | What It Does |
|---|---|---|
| **Stage 1: Capture & Calibration** | `scripts/d1_capture.py`, `scripts/d1_charuco_board.py`, `scripts/d1_calibrate.py` | Lossless `1920×1080` RTSP/FFmpeg capture; rigid A4 ChArUco calibration (`OPENCV` / `FULL_OPENCV` / `FISHEYE` model selection via holdout CV & bijectivity check). |
| **Stage 1b: Supervised Posture Sweep** | `scripts/d1_posture_sweep.py` | Gated (`--execute-live`) wheeled-SDK (`mc_sdk_zsl_1w_py`) vertical height sweep with smooth held `attitudeControl` offsets, `0.50 s` stationary confirmation, multi-tier stop/passive escalation, and offline `--simulate-worker` fault testing. |
| **Stage 2: Sparse SfM & Metric Check** | `scripts/d1_reconstruct.py`, `scripts/d1_measure_span.py`, `scripts/d1_metric_check.py` | PyCOLMAP sparse reconstruction with locked calibrated intrinsics and **unrelaxed stock COLMAP thresholds**, ChArUco `Sim3` metric scale anchoring, and strict disjoint independent-distance verification. |
| **Stage 3: Dense MVS** | `scripts/d1_dense_reconstruct.py` | COLMAP `FULL_OPENCV -> PINHOLE` undistortion + OpenMVS (`InterfaceCOLMAP`, `DensifyPointCloud`, `ReconstructMesh`) with `<5 mm` near-duplicate view filtering and coverage diagnostics. |
| **Stage 4: Clearance Map & Planner** | `scripts/d1_clearance_map.py`, `scripts/d1_camera_planner.py` | RANSAC floor-plane fitting, 4 cm voxel speckle filtering, 2 cm 5-state top-down grid (`OCCUPIED`, `INFLATED_KEEP_OUT`, `OBSERVED_FLOOR`, `RAY_CLEARED`, `UNKNOWN`), and conservative swept-volume planning (`PLAN_READY` / `HOLD`). |
| **Offline Verification** | `scripts/test_photogrammetry_offline.py` | End-to-end synthetic Stage 1, Stage 2, and Stage 4 worker fault-escalation test suite (zero robot/network access). |

---

### Verified Milestone 1 & Stage 3/4 Benchmarks

Validated on live AgiBot D1 Ultra-W `1920×1080` RTSP captures (Apple M1 Pro, CPU + OpenMP):

- **Camera calibration (`FULL_OPENCV`, `1920×1080`, `112°` HFOV):** `0.547 px` RMS (`0.572 px` holdout CV, `16/16` views, 0 views `> 1 px`).
- **Stage 2 sparse SfM (`sweep-20261212-160543`):** `9/9` views registered, `1,392` sparse points, `0.466 px` mean reprojection error, `7.07°` median foreground triangulation angle, `5.2 mm` analytical foreground depth 1σ (`3×σ_p90 = 0.100 m < 0.120 m` clearance margin), **`8.18 s`** runtime.
- **Independent metric validation (object NOT used for scale fitting):** `0.3050 m` measured box width vs. **`0.2969 m`** reconstructed — **`8.10 mm` (`2.65%`)** absolute error.
- **Stage 3 dense MVS (`sweep-20261212-165320`):** **`124,230` dense points** (`53.2×` sparse), **`183,841` mesh faces** in **`34.1 s`**; reconstructed obstacle distances matched physical tape measurements within ~3–6%.

---

### Quickstart

#### 1. Offline verification (no robot required)
```bash
.venv/bin/python scripts/test_photogrammetry_offline.py
.venv/bin/python scripts/d1_camera_planner.py --self-test
```

#### 2. Live calibration & supervised posture sweep (AgiBot D1 Ultra-W)
```bash
# Calibrate camera with rigid ChArUco board (SDK stays CLOSED)
.venv/bin/python scripts/d1_calibrate.py --gui --fresh

# Run supervised vertical posture sweep (handheld RC ready)
.venv/bin/python scripts/d1_posture_sweep.py --execute-live
```

#### 3. Reconstruct, validate metric scale, and plan
```bash
SWEEP=d1-observations/sweep-YYYYMMDD-HHMMSS

# Stage 2: Sparse reconstruction + ChArUco scale fit
.venv/bin/python scripts/d1_reconstruct.py "$SWEEP"

# Independent metric check on a measured object NOT used for scale fitting
.venv/bin/python scripts/d1_measure_span.py "$SWEEP" --name box_width --measured-m 0.305
.venv/bin/python scripts/d1_metric_check.py "$SWEEP" --check-span "$SWEEP/check_box_width.json"

# Stage 3: OpenMVS dense reconstruction (requires locally built openMVS/build/bin)
.venv/bin/python scripts/d1_dense_reconstruct.py "$SWEEP"

# Stage 4: Top-down 2D clearance map & conservative camera-only motion planner
.venv/bin/python scripts/d1_clearance_map.py "$SWEEP"
.venv/bin/python scripts/d1_camera_planner.py "$SWEEP" --mode max-forward --max-step-m 0.50
```

---

### Safety Design Principles

- **Images-only geometry:** Lidar, IMU, and wheel odometry are never fed into reconstruction or camera poses.
- **No threshold relaxation:** COLMAP geometric thresholds remain at stock values; degenerate/low-parallax sweeps are rejected rather than forced.
- **Explicit unknown space:** Regions outside the forward camera FOV, behind the robot, or occluded behind obstacles are marked `UNKNOWN` and never traversed (no blind reversing or 180° turnarounds from forward scans).
- **Separated execution:** Photogrammetry and Stage 4 planning scripts are strictly decoupled from robot drive scripts and never connect to the SDK without explicit `--execute-live` authorization.
