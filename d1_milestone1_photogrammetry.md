# Milestone 1 Runbook: D1 Camera-Only Photogrammetry & Calibration

Updated 11 December 2026. All existing controllers (`scripts/d1_agent.py`, `scripts/d1_slow_demo_no_check.py`, `scripts/d1_supervised.py`, `scripts/d1_photo.py`) remain untouched. Stage 3 (OpenMVS dense reconstruction) is deferred until Stage 1 (Acquisition & Calibration) and Stage 2 (PyCOLMAP Sparse Reconstruction + Independent Metric Validation) pass on physical captures.

## Verified Environment (Mac ARM64 + Ubuntu VM)

- **Mac Homebrew (`/opt/homebrew/bin`)**: `ffmpeg 9.1`, `ffprobe 9.1`, `colmap 4.2.1` (CPU)
- **Workspace Virtualenv (`.venv/bin/python`, Python 3.14.7)**: `opencv-contrib-python 5.1.0.95` (`cv2 5.1.0` with `cv2.aruco`), `pycolmap 4.2.1`, `numpy 2.5.5`, `scipy 1.18.1`, `pillow 13.0.0`
- **Ubuntu 22.04 VM (`francis@192.168.64.18`)**: Python 3.10 + `mc_sdk_zsl_1w_py.HighLevel` (`lib/zsl-1w/aarch64`), direct robot Wi-Fi route to `192.168.234.1:43988`
- **Native Camera Stream**: `rtsp://192.168.234.1:8554/test` (`1920x1080`, wide-angle `122 deg` HFOV / `70 deg` VFOV)

## Critical Wheeled SDK (`zsl-1w`) Findings (Verified Read-Only)

1. **Header vs. Python binding `attitudeControl` signature**:
   - `include/zsl-1w/highlevel.h` declares `attitudeControl(roll_vel, pitch_vel, yaw_vel, height_vel)`.
   - `mc_sdk_zsl_1w_py.HighLevel.attitudeControl` exposes `(yaw_vel, roll_vel, pitch_vel, height_vel)` (matching the parameter comments in `demo/zsl-1w/cpp/highlevel_demo.cpp` where arg 1 turns the head left/right, arg 2 rolls the body, arg 3 pitches the body, and arg 4 adjusts body height).
   - Never copy `demo/zsl-1w/python/examples/highlevel_demo_ultra-w.py` (it imports the legged `mc_sdk_zsl_1_py` module and runs unrelated motions).
   - In both signatures, **`height_vel` is the 4th positional argument**. `scripts/d1_posture_sweep.py` passes positional `(0.0, 0.0, 0.0, float(height_vel))` so all three rotational rates remain strictly `0.0`.
2. **Control modes, watchdog & stop escalation**:
   - `attitudeControl` enters action/attitude mode (`21` in SDK Guide §4.1.22, alongside upright modes `1, 3, 18`).
   - SDK Guide §6.9 specifies a 3-second communication monitor; `d1_posture_sweep.py` streams commands at `20 Hz` (`PERIOD = 0.05 s`), sends an explicit zero-command burst `attitudeControl(0.0, 0.0, 0.0, 0.0)` after every micro-step, and maintains zero-rate keepalives while holding intermediate heights during PNG exposure.
   - Stationary confirmation requires `horiz_speed <= 0.02 m/s` and `|yaw_rate| <= 0.04 rad/s` continuously for `>= 0.50 s` (plus vertical velocity, 3-axis gyro, wheel, and leg joint stillness).
   - On completion, `standUp()` restores the nominal travel posture (`mode = 1`). On any guard violation or unconfirmed zero-velocity stop, the worker escalates to `passive()` damping (`0`) and alerts the onsite operator to trigger the handheld stop if communication is lost.

## Offline Verification (No Robot Connection)

Run the end-to-end synthetic calibration, sparse reconstruction, metric check, and worker fault-escalation suite at any time:

```bash
.venv/bin/python scripts/test_photogrammetry_offline.py
```

## Step-by-Step Milestone 1 Physical Procedure

### 1. Standalone Native Frame Capture Check (SDK Closed)
With the Mac on the D1 Wi-Fi (`192.168.234.1`), capture two fresh unscaled `1920x1080` PNGs and `capture_metadata.json`:

```bash
.venv/bin/python scripts/d1_capture.py --count 2
```

### 2. Calibration Board Setup & Intrinsics Calibration (SDK Closed)
- **Option A — Use your own rigid measured ChArUco board**:
  Pass its exact measured parameters directly to `scripts/d1_calibrate.py`:
  ```bash
  .venv/bin/python scripts/d1_calibrate.py \
      --dictionary DICT_5X5_100 --squares-x 7 --squares-y 5 \
      --square-length-m 0.0360 --marker-length-m 0.0280
  ```
- **Option B — Print the pre-generated A4 sheet**:
  Print `d1-observations/calibration/charuco_board_a4.pdf` on **A4 Landscape at 100% / Actual Size** (disable "Fit to Page"), mount it flat on a rigid backing, measure the `100.0 mm CHECK BAR`, and pass `--measured-bar-mm <MEASURED_MM>`:
  ```bash
  .venv/bin/python scripts/d1_calibrate.py --measured-bar-mm 100.0
  ```
- To run offline on an already-saved directory of board images without opening RTSP:
  ```bash
  .venv/bin/python scripts/d1_calibrate.py --calibrate-only --images-dir <PATH_TO_IMAGES>
  ```

### 3. Supervised Posture Sweep (Requires Verified Physical Gates & `--execute-live`)
1. Place the rigid measured ChArUco board in view at `0.55–0.85 m` ahead of the camera (or prepare a separate measured `--scale-span` reference object).
2. Tape-measure **at least one independent distance** in the scene NOT on the board and NOT used for scale fitting (e.g., outer width of the equipment case or front chair leg spacing).
3. Review the pre-run physical gates (prints checklist without touching the SDK):
   ```bash
   .venv/bin/python scripts/d1_posture_sweep.py
   ```
4. With physical vertical/body clearance verified and the onsite operator holding the handheld RC ready, execute one supervised sweep:
   ```bash
   .venv/bin/python scripts/d1_posture_sweep.py --execute-live
   ```

### 4. Mark Independent Check Span & Run Stage 2 Sparse Reconstruction
Pick the endpoints of your independent tape-measured object across `>= 2` sweep frames:

```bash
.venv/bin/python scripts/d1_measure_span.py d1-observations/sweep-YYYYMMDD-HHMMSS \
    --name case_width --measured-m <MEASURED_METERS>
```

Run PyCOLMAP sparse reconstruction with locked calibrated intrinsics, metric scale fitting, independent distance error checks, and quality report generation:

```bash
.venv/bin/python scripts/d1_reconstruct.py d1-observations/sweep-YYYYMMDD-HHMMSS \
    --check-span d1-observations/sweep-YYYYMMDD-HHMMSS/check_case_width.json
```

To re-run metric scale fitting or test additional independent check spans on an existing sparse model without re-running SIFT/matching/BA:

```bash
.venv/bin/python scripts/d1_metric_check.py d1-observations/sweep-YYYYMMDD-HHMMSS \
    --check-span d1-observations/sweep-YYYYMMDD-HHMMSS/check_case_width.json
```
