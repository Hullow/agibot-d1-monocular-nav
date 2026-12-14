#!/Users/francis/Robotics/Mobile-robotics/Agibot-d1-ultra-w/.venv/bin/python
"""End-to-end offline synthetic & unit verification for D1 Milestone 1 tooling (Stages 1, 2, 4).

Runs entirely offline in a temporary scratch directory without touching the robot, VM, or SDK.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import cv2
import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

import d1_calibrate as calib_mod
import d1_capture as capture_mod
import d1_charuco_board as board_mod
import d1_metric_check as metric_mod


def render_distorted_planar_board(
    board_img_gray: np.ndarray,
    board_w_m: float,
    board_h_m: float,
    rvec: np.ndarray,
    tvec: np.ndarray,
    K: np.ndarray,
    D: np.ndarray,
    out_w: int,
    out_h: int,
    canvas_bgr: np.ndarray | None = None,
) -> np.ndarray:
    """Render a crisp perspective + radially/tangentially distorted planar image into a camera frame
    by exact ray-plane intersection on undistorted pixel rays.
    """
    if canvas_bgr is None:
        bg = np.full((out_h, out_w, 3), 175, dtype=np.uint8)
    else:
        bg = canvas_bgr.copy()

    # Build dense pixel grid and undistort to normalized camera rays [x/z, y/z, 1]
    us, vs = np.meshgrid(np.arange(out_w, dtype=np.float32), np.arange(out_h, dtype=np.float32))
    pix = np.stack([us, vs], axis=-1).reshape(-1, 1, 2)
    undist = cv2.undistortPoints(pix, K.astype(np.float64), D.astype(np.float64)).reshape(-1, 2)
    rays_cam = np.concatenate([undist, np.ones((len(undist), 1), dtype=np.float64)], axis=1)

    # Board pose: X_cam = R_cb @ X_board + t_cb, where board plane is Z_board == 0
    R_cb, _ = cv2.Rodrigues(rvec.reshape(3, 1).astype(np.float64))
    t_cb = tvec.reshape(3).astype(np.float64)
    R_bc = R_cb.T
    cam_origin_in_board = -R_bc @ t_cb  # (3,)
    rays_in_board = rays_cam @ R_bc.T   # (N, 3)

    denom = rays_in_board[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        lam = -cam_origin_in_board[2] / denom
    valid = np.isfinite(lam) & (lam > 0.05)

    xb = cam_origin_in_board[0] + lam * rays_in_board[:, 0]
    yb = cam_origin_in_board[1] + lam * rays_in_board[:, 1]

    margin_m = 0.012
    on_sheet = (
        valid
        & (xb >= -margin_m)
        & (xb <= board_w_m + margin_m)
        & (yb >= -margin_m)
        & (yb <= board_h_m + margin_m)
    )
    if not np.any(on_sheet):
        return bg

    bh_px, bw_px = board_img_gray.shape[:2]
    map_x = np.full((out_h * out_w,), -1.0, dtype=np.float32)
    map_y = np.full((out_h * out_w,), -1.0, dtype=np.float32)

    inside_grid = (
        on_sheet
        & (xb >= 0.0)
        & (xb <= board_w_m)
        & (yb >= 0.0)
        & (yb <= board_h_m)
    )
    # Show white quiet-zone border around board
    sheet_flat = bg.reshape(-1, 3)
    sheet_flat[on_sheet] = (250, 250, 250)

    map_x[inside_grid] = (xb[inside_grid] / board_w_m * (bw_px - 1)).astype(np.float32)
    map_y[inside_grid] = (yb[inside_grid] / board_h_m * (bh_px - 1)).astype(np.float32)

    warped_gray = cv2.remap(
        board_img_gray,
        map_x.reshape(out_h, out_w),
        map_y.reshape(out_h, out_w),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=250,
    )
    mask_2d = inside_grid.reshape(out_h, out_w)
    bg[mask_2d] = np.repeat(warped_gray[:, :, None], 3, axis=2)[mask_2d]
    return bg


def test_stage1_capture(work_dir: Path) -> None:
    print("\n[1/4] Testing Stage 1a: d1_capture.py native unscaled capture & metadata...")
    vid_path = work_dir / "synthetic_1080p.mp4"
    frames_src = work_dir / "vid_src"
    frames_src.mkdir(parents=True)
    for i in range(6):
        im = np.full((1080, 1920, 3), 40 + i * 25, dtype=np.uint8)
        cv2.putText(im, f"NATIVE 1920x1080 FRAME {i}", (120, 540), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (255, 220, 80), 4)
        cv2.imwrite(str(frames_src / f"f_{i:02d}.png"), im)

    ffmpeg = capture_mod.find_bin("ffmpeg")
    subprocess.run(
        [
            ffmpeg, "-nostdin", "-loglevel", "error", "-y",
            "-framerate", "4", "-i", str(frames_src / "f_%02d.png"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(vid_path),
        ],
        check=True,
    )

    cap_out = work_dir / "capture_out"
    manifest = capture_mod.capture_sequence(
        source=str(vid_path),
        out_dir=cap_out,
        count=2,
        interval_s=0.5,
        fmt="png",
        require_distinct=True,
    )
    assert manifest["stream"]["width"] == 1920 and manifest["stream"]["height"] == 1080
    assert manifest["freshness_verified"] is True
    assert len(manifest["frames"]) == 2
    assert (cap_out / "capture_metadata.json").is_file()
    print("  PASS: Native 1920x1080 capture, ffprobe stream probe, SHA-256 freshness, and metadata verified.")


def test_stage1_calibration(work_dir: Path) -> tuple[Path, np.ndarray, np.ndarray]:
    print("\n[2/4] Testing Stage 1b: d1_calibrate.py offline wide-angle ChArUco calibration...")
    calib_dir = work_dir / "calibration"
    images_dir = calib_dir / "images"
    images_dir.mkdir(parents=True)

    spec = board_mod.generate_a4_sheet(calib_dir)
    _, board = board_mod.build_board(
        dict_name=spec["dictionary"],
        squares_x=spec["squares_x"],
        squares_y=spec["squares_y"],
        square_length_m=spec["square_length_m"],
        marker_length_m=spec["marker_length_m"],
    )
    board_w_m = spec["squares_x"] * spec["square_length_m"]  # 0.252 m
    board_h_m = spec["squares_y"] * spec["square_length_m"]  # 0.180 m
    board_tex = board.generateImage((2520, 1800), marginSize=0, borderBits=1)

    W, H = 1920, 1080
    K_gt = np.array([
        [740.0, 0.0, 958.0],
        [0.0, 742.0, 543.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    D_gt = np.array([-0.21, 0.042, 0.0006, -0.0004], dtype=np.float64)

    # 14 varied board poses spanning center, outer periphery, and 18-36 deg tilts
    poses = [
        ([0.05, -0.04, 0.02], [-0.12, -0.09, 0.42]),
        ([0.38, 0.15, -0.08], [-0.36, -0.18, 0.48]),
        ([-0.35, -0.22, 0.10], [0.14, -0.19, 0.48]),
        ([0.30, -0.32, -0.14], [-0.38, 0.04, 0.50]),
        ([-0.32, 0.30, 0.16], [0.16, 0.05, 0.50]),
        ([0.46, 0.05, 0.25], [-0.14, -0.22, 0.46]),
        ([-0.44, -0.08, -0.22], [-0.10, 0.06, 0.46]),
        ([0.12, 0.48, -0.12], [-0.34, -0.07, 0.47]),
        ([-0.14, -0.46, 0.18], [0.14, -0.08, 0.47]),
        ([0.34, 0.36, 0.35], [-0.28, -0.16, 0.54]),
        ([-0.36, 0.34, -0.30], [0.08, -0.15, 0.54]),
        ([0.28, -0.36, 0.40], [-0.26, 0.03, 0.52]),
        ([-0.26, -0.34, -0.38], [0.06, 0.03, 0.52]),
        ([0.52, -0.20, 0.05], [-0.15, -0.10, 0.38]),
    ]

    for idx, (rv, tv) in enumerate(poses):
        im = render_distorted_planar_board(
            board_img_gray=board_tex,
            board_w_m=board_w_m,
            board_h_m=board_h_m,
            rvec=np.array(rv, dtype=np.float64),
            tvec=np.array(tv, dtype=np.float64),
            K=K_gt,
            D=D_gt,
            out_w=W,
            out_h=H,
        )
        # Regression check for OpenCV 5.1 (N, 2) / (N,) GUI overlay drawing
        if idx == 0:
            _, _, det_chk = calib_mod.load_board_config(calib_dir)
            cc, ci, mc, mi = det_chk.detectBoard(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
            calib_mod.draw_charuco_overlay(im.copy(), cc, ci, mc, mi)
            calib_mod.draw_charuco_overlay(im.copy(), cc[:1], ci[:1], mc[:1], mi[:1])
            calib_mod.draw_charuco_overlay(im.copy(), np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.int32), mc[:1], mi[:1])
        cv2.imwrite(str(images_dir / f"calib_{idx:03d}.png"), im)

    summary = calib_mod.calibrate_from_directory(calib_dir=calib_dir)
    assert summary["num_valid_views"] == len(poses)
    assert summary["undistort_check"]["valid"] is True
    assert summary["rms_reprojection_px"] < 0.35, f"Unexpected RMS: {summary['rms_reprojection_px']}"
    assert summary["holdout_cv_rms_px"] < 0.50, f"Unexpected CV RMS: {summary['holdout_cv_rms_px']}"
    assert len(summary["per_view_diagnostics"]) == len(poses)

    # Verify the fixed-k3 OPENCV candidate recovers K_gt and D_gt accurately
    opencv_res = summary["candidate_models"]["OPENCV"]
    K_est = np.array(opencv_res["camera_matrix"], dtype=np.float64)
    D_est = np.array(opencv_res["dist_coeffs"], dtype=np.float64)
    fx_err_pct = abs(K_est[0, 0] - K_gt[0, 0]) / K_gt[0, 0] * 100.0
    fy_err_pct = abs(K_est[1, 1] - K_gt[1, 1]) / K_gt[1, 1] * 100.0
    k1_err = abs(D_est[0] - D_gt[0])
    assert fx_err_pct < 0.4 and fy_err_pct < 0.4, f"Focal error too high: {fx_err_pct:.3f}%, {fy_err_pct:.3f}%"
    assert k1_err < 0.008, f"k1 distortion error too high: {k1_err:.5f}"
    print(
        f"  PASS: Selected {summary['selected_model']} (RMS={summary['rms_reprojection_px']:.4f} px, "
        f"CV={summary['holdout_cv_rms_px']:.4f} px, fx err={fx_err_pct:.3f}%, k1 err={k1_err:.5f})."
    )
    return calib_dir / "calibration.json", K_gt, D_gt


def test_stage2_reconstruction_and_metric(work_dir: Path, calib_json: Path, K_gt: np.ndarray, D_gt: np.ndarray) -> None:
    print("\n[3/4] Testing Stage 2: PyCOLMAP sparse reconstruction, locked intrinsics & independent metric error...")
    sweep_dir = work_dir / "sweep_sim"
    images_dir = sweep_dir / "images"
    images_dir.mkdir(parents=True)

    W, H = 1920, 1080
    rng = np.random.default_rng(123)

    # Prepare ChArUco board in scene at Z = 0.62 m (propped slightly tilted on floor ahead of robot)
    calib_data = json.loads(calib_json.read_text())
    bspec = calib_data["board_spec"]
    _, board = board_mod.build_board(
        dict_name=bspec["dictionary"],
        squares_x=bspec["squares_x"],
        squares_y=bspec["squares_y"],
        square_length_m=bspec["square_length_m"],
        marker_length_m=bspec["marker_length_m"],
    )
    board_w_m = bspec["squares_x"] * bspec["square_length_m"]
    board_h_m = bspec["squares_y"] * bspec["square_length_m"]
    board_tex = board.generateImage((2520, 1800), marginSize=0, borderBits=1)
    rvec_board_w = np.array([-0.18, 0.06, 0.02], dtype=np.float64)
    R_wb, _ = cv2.Rodrigues(rvec_board_w)
    t_wb = np.array([-0.14, 0.08, 0.62], dtype=np.float64)

    # Independent physical targets NOT used for scale fitting:
    # 1) Chair front legs at Z=0.88 m, exact span = 0.4600 m
    chair_leg_a = np.array([-0.420, 0.340, 0.880], dtype=np.float64)
    chair_leg_b = np.array([+0.040, 0.340, 0.880], dtype=np.float64)
    chair_true_m = float(np.linalg.norm(chair_leg_b - chair_leg_a))  # 0.4600 m

    # 2) Equipment flight case outer corners at Z=1.04 m, exact width = 0.6200 m
    case_corner_a = np.array([0.140, 0.160, 1.040], dtype=np.float64)
    case_corner_b = np.array([0.760, 0.160, 1.040], dtype=np.float64)
    case_true_m = float(np.linalg.norm(case_corner_b - case_corner_a))  # 0.6200 m

    # Dense foreground & mid-ground textured features (carpet, chair, case, walls)
    pts_3d = []
    colors = []
    sizes = []
    # Foreground carpet & objects (Z = 0.50 .. 1.35 m) so stock COLMAP init_min_tri_angle=16.0 (floor 4.0 deg) passes!
    for _ in range(1800):
        z = rng.uniform(0.50, 1.35)
        x = rng.uniform(-0.95 * z, 0.95 * z)
        y = rng.uniform(-0.35, 0.38)
        # Keep clear of the ChArUco board region so board markers stay crisp
        if 0.55 <= z <= 0.72 and -0.22 <= x <= 0.20 and 0.0 <= y <= 0.32:
            continue
        pts_3d.append([x, y, z])
        c = int(rng.integers(35, 225))
        colors.append((c, int(np.clip(c + rng.integers(-35, 35), 0, 255)), int(np.clip(255 - c, 30, 240))))
        sizes.append(int(rng.integers(3, 7)))

    # Background room structure (Z = 1.6 .. 2.4 m)
    for _ in range(450):
        z = rng.uniform(1.60, 2.40)
        x = rng.uniform(-1.3, 1.3)
        y = rng.uniform(-0.8, 0.38)
        pts_3d.append([x, y, z])
        c = int(rng.integers(50, 210))
        colors.append((c, c, min(255, c + 25)))
        sizes.append(int(rng.integers(4, 8)))

    pts_3d_arr = np.asarray(pts_3d, dtype=np.float64)

    # 8-step vertical posture sweep (Y_cam optical: +down, -up; total baseline = 0.1400 m)
    sweep_steps = [
        ("pose_00_nominal_start.png", 0.0000),
        ("pose_01_down_01.png", +0.0200),
        ("pose_02_down_02.png", +0.0400),
        ("pose_03_down_03.png", +0.0600),
        ("pose_04_down_04.png", +0.0800),
        ("pose_05_up_01.png", -0.0200),
        ("pose_06_up_02.png", -0.0600),
        ("pose_07_nominal_end.png", +0.0005),  # 0.5 mm repeatability offset
    ]

    chair_obs_a: dict[str, list[float]] = {}
    chair_obs_b: dict[str, list[float]] = {}
    case_obs_a: dict[str, list[float]] = {}
    case_obs_b: dict[str, list[float]] = {}

    order = np.argsort(-pts_3d_arr[:, 2])
    for fname, cam_y in sweep_steps:
        canvas = np.full((H, W, 3), 132, dtype=np.uint8)
        rvec_cw = np.zeros((3, 1), dtype=np.float64)
        tvec_cw = np.array([[0.0], [-cam_y], [0.0]], dtype=np.float64)

        proj, _ = cv2.projectPoints(pts_3d_arr[order], rvec_cw, tvec_cw, K_gt, D_gt)
        for (u, v), orig_i in zip(proj.reshape(-1, 2), order):
            iu, iv = int(round(u)), int(round(v))
            if 8 <= iu < W - 8 and 8 <= iv < H - 8:
                s = sizes[orig_i]
                col = colors[orig_i]
                cv2.circle(canvas, (iu, iv), s, col, -1, cv2.LINE_AA)
                cv2.rectangle(canvas, (iu - s, iv - 1), (iu + 1, iv + s), (col[2], col[0], col[1]), 1)

        # Overlay the foreground ChArUco board in world coordinates
        tvec_cb = t_wb.reshape(3, 1) + tvec_cw
        frame = render_distorted_planar_board(
            board_img_gray=board_tex,
            board_w_m=board_w_m,
            board_h_m=board_h_m,
            rvec=rvec_board_w,
            tvec=tvec_cb,
            K=K_gt,
            D=D_gt,
            out_w=W,
            out_h=H,
            canvas_bgr=canvas,
        )
        cv2.imwrite(str(images_dir / fname), frame)

        # Record distorted pixel observations of the independent chair legs & flight case corners
        chk_pts = np.vstack([chair_leg_a, chair_leg_b, case_corner_a, case_corner_b])
        chk_uv, _ = cv2.projectPoints(chk_pts, rvec_cw, tvec_cw, K_gt, D_gt)
        chk_uv = chk_uv.reshape(-1, 2)
        if fname in ("pose_00_nominal_start.png", "pose_04_down_04.png", "pose_06_up_02.png"):
            chair_obs_a[fname] = [float(chk_uv[0, 0]), float(chk_uv[0, 1])]
            chair_obs_b[fname] = [float(chk_uv[1, 0]), float(chk_uv[1, 1])]
            case_obs_a[fname] = [float(chk_uv[2, 0]), float(chk_uv[2, 1])]
            case_obs_b[fname] = [float(chk_uv[3, 0]), float(chk_uv[3, 1])]

    chair_span_path = sweep_dir / "check_chair_legs.json"
    case_span_path = sweep_dir / "check_case_width.json"
    chair_span_path.write_text(json.dumps({
        "name": "chair_front_legs",
        "measured_m": chair_true_m,
        "point_a": chair_obs_a,
        "point_b": chair_obs_b,
    }, indent=2))
    case_span_path.write_text(json.dumps({
        "name": "case_width",
        "measured_m": case_true_m,
        "point_a": case_obs_a,
        "point_b": case_obs_b,
    }, indent=2))

    # Run Stage 2 d1_reconstruct.py with stock PyCOLMAP thresholds and calibrated intrinsics!
    subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "d1_reconstruct.py"),
            str(sweep_dir),
            "--calib", str(calib_json),
            "--check-span", str(chair_span_path), str(case_span_path),
        ],
        check=True,
    )

    report = json.loads((sweep_dir / "quality_report.json").read_text())
    assert report["colmap_options"]["stock_thresholds_unmodified"] is True
    assert report["calibration"]["max_post_ba_param_drift"] < 1e-9
    assert report["sparse"]["num_registered_images"] == 8
    assert report["scale_and_metric"]["is_metric_scaled"] is True
    assert report["scale_and_metric"]["scale_method"] == "charuco_board_in_scene"
    assert report["milestone_passed"] is True, f"Gates did not pass: {report['acceptance_gates']}"

    max_b_err_mm = abs(report["sparse"]["max_camera_baseline"] - 0.1400) * 1000.0
    assert max_b_err_mm < 2.5, f"Baseline error too large: {max_b_err_mm:.2f} mm"
    for chk in report["scale_and_metric"]["independent_checks"]:
        assert chk["abs_error_mm"] < 8.0, f"Independent check error too high: {chk}"

    # Verify standalone d1_metric_check.py with --prefer-scale-span AND verify overlap rejection
    subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "d1_metric_check.py"),
            str(sweep_dir),
            "--calib", str(calib_json),
            "--prefer-scale-span",
            "--scale-span", str(chair_span_path),
            "--check-span", str(case_span_path),
        ],
        check=True,
    )
    bad_overlap = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "d1_metric_check.py"),
            str(sweep_dir),
            "--calib", str(calib_json),
            "--prefer-scale-span",
            "--scale-span", str(case_span_path),
            "--check-span", str(case_span_path),
        ],
        capture_output=True,
        text=True,
    )
    assert bad_overlap.returncode != 0, "Expected overlap between --scale-span and --check-span to be rejected!"

    # Verify zero-baseline degenerate sweep is REJECTED rather than forcing a garbage model
    degen_dir = work_dir / "sweep_degenerate"
    (degen_dir / "images").mkdir(parents=True)
    for idx in range(4):
        shutil.copyfile(images_dir / "pose_00_nominal_start.png", degen_dir / "images" / f"degen_{idx:02d}.png")
    degen_run = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "d1_reconstruct.py"),
            str(degen_dir),
            "--calib", str(calib_json),
        ],
        capture_output=True,
        text=True,
    )
    assert degen_run.returncode != 0, "Expected zero-baseline capture to be rejected cleanly!"

    print(
        f"  PASS: 8/8 views registered under stock COLMAP thresholds, baseline err={max_b_err_mm:.2f} mm, "
        f"independent metric errors={[c['abs_error_mm'] for c in report['scale_and_metric']['independent_checks']]} mm, "
        f"overlap & zero-baseline guards verified."
    )


def test_stage4_posture_worker_simulation() -> None:
    print("\n[4/4] Testing Stage 4: d1_posture_sweep.py execution gate, stationary confirmation & fault escalation...")
    # 1. Without --execute-live, prints gates and exits 0 without touching SSH/SDK
    gate_res = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "d1_posture_sweep.py")],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Prepared — NOT Executed" in gate_res.stdout

    # 2. Normal simulated sweep (--simulate-worker)
    sim_ok = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "d1_posture_sweep.py"),
            "--simulate-worker",
            "--down-steps", "2",
            "--up-steps", "1",
            "--height-vel", "0.04",
            "--step-seconds", "0.25",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Stationary confirmed (0.50 s)" in sim_ok.stdout
    assert "Stop confirmed: mode=1" in sim_ok.stdout

    # 3. Fault escalation checks
    for fault, expected_substr in (
        ("horiz_drift", "Horizontal motion guard tripped"),
        ("yaw_rate", "Angular rate guard tripped"),
        ("battery_low", "Battery 18% outside"),
        ("joint_shift_capture", "Posture shifted"),
        ("zero_stop_fail", "Stopped safely in passive damping mode (0)"),
        ("sdk_disconnect", "ALERT OPERATOR: STOP UNCONFIRMED"),
    ):
        res = subprocess.run(
            [
                sys.executable,
                str(SCRIPTS_DIR / "d1_posture_sweep.py"),
                "--simulate-worker",
                "--down-steps", "2",
                "--up-steps", "1",
                "--height-vel", "0.04",
                "--step-seconds", "0.25",
                "--fault", fault,
            ],
            capture_output=True,
            text=True,
        )
        assert res.returncode == 2, f"Expected exit code 2 for fault {fault}, got {res.returncode}"
        assert expected_substr in res.stdout, f"Missing {expected_substr!r} in output for fault {fault}:\n{res.stdout}"
    print("  PASS: Execution gate, 0.50 s stationary confirmation, passive() escalation, and operator alert verified.")


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="d1-photog-test-") as tmp:
        work_dir = Path(tmp)
        test_stage1_capture(work_dir)
        calib_json, K_gt, D_gt = test_stage1_calibration(work_dir)
        test_stage2_reconstruction_and_metric(work_dir, calib_json, K_gt, D_gt)
        test_stage4_posture_worker_simulation()
    print("\nALL OFFLINE STAGE 1, STAGE 2, AND STAGE 4 VERIFICATION TESTS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
