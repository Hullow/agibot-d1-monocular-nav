#!/Users/francis/Robotics/Mobile-robotics/Agibot-d1-ultra-w/.venv/bin/python
"""D1 native RTSP ChArUco acquisition and evidence-based camera calibration.

Preserves full native stream resolution (no 960px scaling), records stream metadata,
supports hands-free steady-pose auto-capture for a single operator or offline calibration
from saved images, matches corner IDs via `board.matchImagePoints`, evaluates candidate
COLMAP camera models (OPENCV with fixed k3=0, FULL_OPENCV rational 8-param, OPENCV_FISHEYE
equidistant 4-param) using held-out view cross-validation and outer-field residuals, and
writes calibration.json with intrinsics, full distortion coefficients, image size, and
per-view reprojection diagnostics.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
import cv2
import numpy as np

import d1_charuco_board as board_mod

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CALIB_DIR = ROOT / "d1-observations" / "calibration"
DEFAULT_RTSP = "rtsp://192.168.234.1:8554/test"


def find_bin(name: str) -> str:
    for prefix in ("/opt/homebrew/bin", "/usr/local/bin"):
        candidate = Path(prefix) / name
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    found = shutil.which(name)
    if not found:
        raise RuntimeError(f"Required binary {name!r} not found on PATH or /opt/homebrew/bin")
    return found


def probe_stream(rtsp_url: str) -> dict:
    ffprobe = find_bin("ffprobe")
    cmd = [
        ffprobe, "-v", "error",
        "-rtsp_transport", "tcp",
        "-timeout", "4000000",
        "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,profile,width,height,pix_fmt,r_frame_rate,avg_frame_rate",
        "-of", "json",
        rtsp_url,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=12)
    if res.returncode != 0:
        err = res.stderr.strip() or "ffprobe failed"
        raise RuntimeError(f"Could not probe RTSP stream {rtsp_url}: {err}")
    payload = json.loads(res.stdout)
    streams = payload.get("streams") or []
    if not streams:
        raise RuntimeError(f"No video stream reported by ffprobe for {rtsp_url}")
    s = streams[0]
    width = int(s["width"])
    height = int(s["height"])
    return {
        "rtsp_url": rtsp_url,
        "probed_at_utc": datetime.now(timezone.utc).isoformat(),
        "codec_name": s.get("codec_name"),
        "profile": s.get("profile"),
        "width": width,
        "height": height,
        "pix_fmt": s.get("pix_fmt"),
        "r_frame_rate": s.get("r_frame_rate"),
        "avg_frame_rate": s.get("avg_frame_rate"),
    }


def resolve_board_spec(
    calib_dir: Path,
    board_overrides: dict | None = None,
) -> dict:
    """Resolve board spec from explicit CLI overrides or <calib_dir>/board_spec.json."""
    spec_path = calib_dir / "board_spec.json"
    overrides = {k: v for k, v in (board_overrides or {}).items() if v is not None}
    if overrides:
        base = json.loads(spec_path.read_text()) if spec_path.is_file() else {
            "dictionary": board_mod.DICT_NAME,
            "squares_x": board_mod.SQUARES_X,
            "squares_y": board_mod.SQUARES_Y,
            "square_length_m": board_mod.SQUARE_LENGTH_MM / 1000.0,
            "marker_length_m": board_mod.MARKER_LENGTH_MM / 1000.0,
        }
        dict_name = str(overrides.get("dictionary", base["dictionary"]))
        sx = int(overrides.get("squares_x", base["squares_x"]))
        sy = int(overrides.get("squares_y", base["squares_y"]))
        sq_m = float(overrides.get("square_length_m", base["square_length_m"]))
        mk_m = float(overrides.get("marker_length_m", base["marker_length_m"]))
        return board_mod.write_custom_board_spec(calib_dir, dict_name, sx, sy, sq_m, mk_m)

    if not spec_path.exists():
        return board_mod.generate_a4_sheet(calib_dir)
    return json.loads(spec_path.read_text())


def load_board_config(
    calib_dir: Path,
    measured_bar_mm: float | None = None,
    board_overrides: dict | None = None,
) -> tuple[dict, cv2.aruco.CharucoBoard, cv2.aruco.CharucoDetector]:
    spec = resolve_board_spec(calib_dir, board_overrides=board_overrides)

    scale_factor = 1.0
    nominal_bar_mm = float(spec.get("nominal_scale_bar_mm", 100.0))
    if measured_bar_mm is not None:
        if not 50.0 <= measured_bar_mm <= 150.0:
            raise ValueError(f"--measured-bar-mm={measured_bar_mm} looks implausible for a {nominal_bar_mm} mm bar")
        scale_factor = float(measured_bar_mm) / nominal_bar_mm

    effective_square_m = float(spec["square_length_m"]) * scale_factor
    effective_marker_m = float(spec["marker_length_m"]) * scale_factor
    spec = dict(spec)
    spec["print_scale_factor"] = scale_factor
    if measured_bar_mm is not None or "nominal_scale_bar_mm" in spec:
        spec["measured_scale_bar_mm"] = measured_bar_mm if measured_bar_mm is not None else nominal_bar_mm
    spec["effective_square_length_m"] = effective_square_m
    spec["effective_marker_length_m"] = effective_marker_m

    _, board = board_mod.build_board(
        dict_name=spec["dictionary"],
        squares_x=int(spec["squares_x"]),
        squares_y=int(spec["squares_y"]),
        square_length_m=effective_square_m,
        marker_length_m=effective_marker_m,
    )
    charuco_params = cv2.aruco.CharucoParameters()
    detector_params = cv2.aruco.DetectorParameters()
    detector_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.CharucoDetector(board, charuco_params, detector_params)
    return spec, board, detector


def pose_descriptor(corners: np.ndarray, width: int, height: int) -> dict:
    pts = corners.reshape(-1, 2)
    centroid = pts.mean(axis=0)
    centered = pts - centroid
    cov = np.cov(centered.T) if len(pts) >= 3 else np.eye(2)
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, 1e-6)
    span_major = 2.0 * math.sqrt(float(eigvals[1]))
    span_minor = 2.0 * math.sqrt(float(eigvals[0]))
    aspect = span_minor / max(span_major, 1e-6)
    angle = math.atan2(float(eigvecs[1, 1]), float(eigvecs[0, 1]))
    diag = math.hypot(width, height)
    return {
        "cx_norm": float(centroid[0] / width),
        "cy_norm": float(centroid[1] / height),
        "scale_norm": float(span_major / diag),
        "aspect": float(aspect),
        "angle_rad": float(angle),
    }


def is_novel_pose(desc: dict, saved_descs: list[dict]) -> bool:
    if not saved_descs:
        return True
    for prev in saved_descs:
        dist = math.hypot(desc["cx_norm"] - prev["cx_norm"], desc["cy_norm"] - prev["cy_norm"])
        rel_scale = abs(desc["scale_norm"] - prev["scale_norm"]) / max(prev["scale_norm"], 1e-4)
        aspect_diff = abs(desc["aspect"] - prev["aspect"])
        ang_diff = abs(math.remainder(desc["angle_rad"] - prev["angle_rad"], math.pi))
        if dist < 0.075 and rel_scale < 0.16 and aspect_diff < 0.10 and ang_diff < math.radians(14):
            return False
    return True


def notify_capture() -> None:
    sys.stdout.write("\a")
    sys.stdout.flush()
    sound = Path("/System/Library/Sounds/Tink.aiff")
    if sound.is_file() and shutil.which("afplay"):
        subprocess.Popen(["afplay", str(sound)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def draw_charuco_overlay(
    vis: np.ndarray,
    c_corners: np.ndarray | None,
    c_ids: np.ndarray | None,
    m_corners: tuple | list | None = None,
    m_ids: np.ndarray | None = None,
) -> None:
    """Safely draw detected ArUco markers and ChArUco corners across OpenCV 4.x and 5.x shapes.

    OpenCV 5.1 CharucoDetector.detectBoard returns c_corners with shape (N, 2) and c_ids with
    shape (N,), whereas drawDetectedCornersCharuco asserts CV_32FC2 (N, 1, 2) and (N, 1).
    """
    if m_corners is not None and len(m_corners) > 0:
        mc_3d = [np.asarray(m, dtype=np.float32).reshape(1, 4, 2) for m in m_corners]
        mi_col = (
            np.asarray(m_ids, dtype=np.int32).reshape(-1, 1)
            if (m_ids is not None and len(m_ids) == len(mc_3d))
            else None
        )
        cv2.aruco.drawDetectedMarkers(vis, mc_3d, mi_col)

    if c_corners is not None and c_ids is not None and len(c_corners) > 0 and len(c_corners) == len(c_ids):
        cc_3d = np.asarray(c_corners, dtype=np.float32).reshape(-1, 1, 2)
        ci_col = np.asarray(c_ids, dtype=np.int32).reshape(-1, 1)
        cv2.aruco.drawDetectedCornersCharuco(vis, cc_3d, ci_col, (0, 255, 0))
        # Draw high-visibility circles so corners are easy to see from 1.5-2 m away
        for px, py in cc_3d.reshape(-1, 2):
            cv2.circle(vis, (int(round(float(px))), int(round(float(py)))), 9, (0, 240, 0), 2, cv2.LINE_AA)


def archive_previous_run(calib_dir: Path) -> Path | None:
    """Move an existing calibration image set & outputs into an archive_<timestamp> subfolder."""
    images_dir = calib_dir / "images"
    existing_imgs = list(images_dir.glob("calib_*.png")) if images_dir.is_dir() else []
    if not existing_imgs and not (calib_dir / "calibration.json").is_file():
        return None
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    arch_dir = calib_dir / f"archive_{stamp}"
    arch_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("images", "overlays", "undistorted_check"):
        p = calib_dir / sub
        if p.is_dir() and any(p.iterdir()):
            shutil.move(str(p), str(arch_dir / sub))
    for fname in ("calibration.json", "capture_metadata.json"):
        p = calib_dir / fname
        if p.is_file():
            shutil.move(str(p), str(arch_dir / fname))
    return arch_dir


def capture_live_frames(
    calib_dir: Path,
    rtsp_url: str,
    target_views: int,
    measured_bar_mm: float | None,
    board_overrides: dict | None,
    gui: bool,
    cooldown_s: float = 4.5,
    startup_delay_s: float = 5.0,
    fresh: bool = False,
) -> list[Path]:
    spec, _, detector = load_board_config(
        calib_dir, measured_bar_mm=measured_bar_mm, board_overrides=board_overrides
    )
    images_dir_check = calib_dir / "images"
    existing_check = sorted(images_dir_check.glob("calib_*.png")) if images_dir_check.is_dir() else []
    if fresh or len(existing_check) >= target_views:
        arch = archive_previous_run(calib_dir)
        if arch is not None:
            print(f"Archived previous calibration set -> {arch}")

    stream_meta = probe_stream(rtsp_url)
    width, height = stream_meta["width"], stream_meta["height"]
    frame_bytes = width * height * 3

    images_dir = calib_dir / "images"
    overlays_dir = calib_dir / "overlays"
    images_dir.mkdir(parents=True, exist_ok=True)
    overlays_dir.mkdir(parents=True, exist_ok=True)

    ffmpeg = find_bin("ffmpeg")
    cmd = [
        ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error",
        "-rtsp_transport", "tcp", "-timeout", "5000000",
        "-fflags", "nobuffer", "-flags", "low_delay",
        "-i", rtsp_url,
        "-map", "0:v:0", "-an", "-sn",
        "-vf", "fps=6",
        "-pix_fmt", "bgr24", "-f", "rawvideo", "pipe:1",
    ]

    print(f"Stream ready: {width}x{height} ({stream_meta['codec_name']}, fps={stream_meta['r_frame_rate']}).")
    print("SDK remains CLOSED. Hold the rigid ChArUco board steady in varied positions and tilts:")
    print("  - Center, left edge, right edge, top, bottom, and corners of the wide field of view")
    print("  - Tilt the board 15-40 deg left/right and up/down (avoid all flat fronto-parallel views)")
    print(
        f"Auto-capturing up to {target_views} distinct steady views "
        f"({startup_delay_s:.1f}s walk-over delay, {cooldown_s:.1f}s between captures; press Ctrl+C or 'q' after >=10 views)..."
    )

    existing = sorted(images_dir.glob("calib_*.png"))
    max_existing_idx = -1
    saved_paths: list[Path] = []
    saved_descs: list[dict] = []
    for p in existing:
        m = re.search(r"calib_(\d+)\.png$", p.name)
        if m:
            max_existing_idx = max(max_existing_idx, int(m.group(1)))
        img_prev = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img_prev is not None and img_prev.shape[:2] == (height, width):
            c_prev, ids_prev, _, _ = detector.detectBoard(cv2.cvtColor(img_prev, cv2.COLOR_BGR2GRAY))
            if c_prev is not None and ids_prev is not None and len(c_prev) >= 6:
                saved_descs.append(pose_descriptor(c_prev, width, height))
        saved_paths.append(p)
    next_idx = max_existing_idx + 1

    meta_file = calib_dir / "capture_metadata.json"
    prior_records: list[dict] = []
    if meta_file.is_file():
        try:
            prior_records = list(json.loads(meta_file.read_text()).get("captured_frames", []))
        except (ValueError, OSError):
            prior_records = []
    frame_records: list[dict] = list(prior_records)

    prev_ids: np.ndarray | None = None
    prev_corners: np.ndarray | None = None
    steady_streak = 0
    stream_started_at = time.monotonic()
    last_save_time = 0.0
    stop_requested = False

    def handle_sigint(_sig, _frame):
        nonlocal stop_requested
        stop_requested = True

    old_handler = signal.signal(signal.SIGINT, handle_sigint)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        while len(saved_paths) < target_views and not stop_requested:
            assert proc.stdout is not None
            raw = proc.stdout.read(frame_bytes)
            if len(raw) != frame_bytes:
                err = proc.stderr.read().decode("utf-8", errors="replace").strip() if proc.stderr else ""
                raise RuntimeError(f"RTSP stream ended unexpectedly. {err}")

            frame = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3)).copy()
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            c_corners, c_ids, m_corners, m_ids = detector.detectBoard(gray)

            n_corners = 0 if c_corners is None else len(c_corners)
            n_markers = 0 if m_corners is None else len(m_corners)
            cur_desc: dict | None = None
            novel = False
            if c_corners is not None and c_ids is not None and n_corners >= 8:
                cur_desc = pose_descriptor(c_corners, width, height)
                novel = is_novel_pose(cur_desc, saved_descs)
                frame_steady = False
                if prev_ids is not None and prev_corners is not None:
                    common, idx_a, idx_b = np.intersect1d(
                        c_ids.flatten(), prev_ids.flatten(), return_indices=True
                    )
                    if len(common) >= 6:
                        diffs = np.linalg.norm(
                            c_corners[idx_a].reshape(-1, 2) - prev_corners[idx_b].reshape(-1, 2),
                            axis=1,
                        )
                        if float(np.mean(diffs)) < 3.0:
                            frame_steady = True
                steady_streak = (steady_streak + 1) if frame_steady else 0
                prev_ids = c_ids.copy()
                prev_corners = c_corners.copy()
            else:
                steady_streak = 0
                prev_ids = None
                prev_corners = None

            # Require ~0.5 s (3 consecutive frames at 6 fps) held still so board isn't snapped mid-adjustment
            steady = steady_streak >= 3
            now = time.monotonic()
            startup_rem = max(0.0, startup_delay_s - (now - stream_started_at))
            cooldown_rem = max(0.0, cooldown_s - (now - last_save_time)) if last_save_time > 0.0 else 0.0
            wait_rem = max(startup_rem, cooldown_rem)

            manual_trigger = False
            if gui:
                disp = frame.copy()
                draw_charuco_overlay(disp, c_corners, c_ids, m_corners, m_ids)

                just_saved = (last_save_time > 0.0) and ((now - last_save_time) < 0.85)
                if just_saved:
                    cv2.rectangle(disp, (6, 6), (width - 7, height - 7), (0, 255, 0), 14)

                if startup_rem > 0.0:
                    hint = f"Get in position -> starting in {startup_rem:.1f} s..."
                    color = (0, 220, 255)
                elif cooldown_rem > 0.0:
                    hint = f"CAPTURED! Reposition board -> next shot armed in {cooldown_rem:.1f} s"
                    color = (0, 255, 0)
                elif n_corners < 8:
                    hint = "Aim board toward camera (need >=8 corners)"
                    color = (0, 165, 255)
                elif not novel:
                    hint = "Already captured here -> MOVE or TILT to a new spot"
                    color = (0, 225, 255)
                elif not steady:
                    hint = f"New pose detected -> HOLD STILL ({steady_streak}/3)..."
                    color = (255, 240, 0)
                else:
                    hint = "Capturing!"
                    color = (0, 255, 0)

                cv2.rectangle(disp, (16, 12), (width - 16, 110), (20, 20, 20), -1)
                cv2.putText(
                    disp,
                    f"Saved {len(saved_paths)}/{target_views} | Corners: {n_corners}/24 (Markers: {n_markers}) | SPACE=save, q=finish",
                    (30, 52),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.95,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    disp,
                    hint,
                    (30, 94),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.95,
                    color,
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow("D1 Calibration Capture", disp)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord(" ") and n_corners >= 8:
                    manual_trigger = True

            should_save = (
                cur_desc is not None
                and ((wait_rem <= 0.0 and steady and novel) or manual_trigger)
            )
            if should_save:
                fname = f"calib_{next_idx:03d}.png"
                fpath = images_dir / fname
                cv2.imwrite(str(fpath), frame)

                vis = frame.copy()
                draw_charuco_overlay(vis, c_corners, c_ids, m_corners, m_ids)
                cv2.imwrite(str(overlays_dir / f"calib_{next_idx:03d}_vis.jpg"), vis)

                saved_paths.append(fpath)
                saved_descs.append(cur_desc)
                last_save_time = now
                steady_streak = 0
                frame_records.append({
                    "file": fname,
                    "captured_at_utc": datetime.now(timezone.utc).isoformat(),
                    "num_charuco_corners": n_corners,
                    "pose_descriptor": cur_desc,
                })
                notify_capture()
                zone_x = "left" if cur_desc["cx_norm"] < 0.36 else ("right" if cur_desc["cx_norm"] > 0.64 else "center")
                zone_y = "top" if cur_desc["cy_norm"] < 0.36 else ("bottom" if cur_desc["cy_norm"] > 0.64 else "mid")
                print(
                    f"  [{len(saved_paths):2d}/{target_views}] Saved {fname}: "
                    f"{n_corners:2d} corners @ {zone_y}-{zone_x} (aspect={cur_desc['aspect']:.2f})"
                )
                next_idx += 1
    finally:
        signal.signal(signal.SIGINT, old_handler)
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
        if gui:
            cv2.destroyAllWindows()

    meta_out = {
        "stream": stream_meta,
        "board_spec": spec,
        "captured_frames": frame_records,
    }
    meta_file.write_text(json.dumps(meta_out, indent=2) + "\n")
    return saved_paths


def project_points_model(
    model_name: str,
    obj_pts: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    K: np.ndarray,
    D: np.ndarray,
) -> np.ndarray:
    if model_name == "OPENCV_FISHEYE":
        proj, _ = cv2.fisheye.projectPoints(
            obj_pts.reshape(-1, 1, 3).astype(np.float64),
            rvec.reshape(3, 1).astype(np.float64),
            tvec.reshape(3, 1).astype(np.float64),
            K.astype(np.float64),
            D.reshape(4, 1).astype(np.float64),
        )
        return proj.reshape(-1, 2)
    proj, _ = cv2.projectPoints(
        obj_pts.reshape(-1, 3).astype(np.float64),
        rvec.reshape(3, 1).astype(np.float64),
        tvec.reshape(3, 1).astype(np.float64),
        K.astype(np.float64),
        D.astype(np.float64),
    )
    return proj.reshape(-1, 2)


def solve_pnp_view(
    model_name: str,
    obj_pts: np.ndarray,
    img_pts: np.ndarray,
    K: np.ndarray,
    D: np.ndarray,
) -> tuple[bool, np.ndarray, np.ndarray]:
    if model_name == "OPENCV_FISHEYE":
        undist = cv2.fisheye.undistortPoints(
            img_pts.reshape(-1, 1, 2).astype(np.float64),
            K.astype(np.float64),
            D.reshape(4, 1).astype(np.float64),
        )
        ok, rvec, tvec = cv2.solvePnP(
            obj_pts.reshape(-1, 3).astype(np.float64),
            undist.reshape(-1, 1, 2),
            np.eye(3, dtype=np.float64),
            np.zeros(4, dtype=np.float64),
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        return bool(ok), rvec, tvec
    ok, rvec, tvec = cv2.solvePnP(
        obj_pts.reshape(-1, 3).astype(np.float64),
        img_pts.reshape(-1, 1, 2).astype(np.float64),
        K.astype(np.float64),
        D.astype(np.float64),
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    return bool(ok), rvec, tvec


def check_undistort_bijectivity(
    model_name: str,
    K: np.ndarray,
    D: np.ndarray,
    width: int,
    height: int,
) -> dict:
    """Check that undistortion across the sensor does not fold back (positive Jacobian)."""
    new_K = K.copy()
    new_K[0, 0] *= 0.80
    new_K[1, 1] *= 0.80
    if model_name == "OPENCV_FISHEYE":
        map1, map2 = cv2.fisheye.initUndistortRectifyMap(
            K.astype(np.float64),
            D.reshape(4, 1).astype(np.float64),
            np.eye(3, dtype=np.float64),
            new_K.astype(np.float64),
            (width, height),
            cv2.CV_32FC1,
        )
    else:
        map1, map2 = cv2.initUndistortRectifyMap(
            K.astype(np.float64),
            D.astype(np.float64),
            np.eye(3, dtype=np.float64),
            new_K.astype(np.float64),
            (width, height),
            cv2.CV_32FC1,
        )
    finite_ok = bool(np.all(np.isfinite(map1)) and np.all(np.isfinite(map2)))
    in_src = (map1 >= 0) & (map1 <= width - 1) & (map2 >= 0) & (map2 <= height - 1)
    in_bounds = float(np.mean(in_src))

    dx = np.diff(map1, axis=1)
    dy = np.diff(map2, axis=0)
    valid_dx = dx[in_src[:, :-1] & in_src[:, 1:]]
    valid_dy = dy[in_src[:-1, :] & in_src[1:, :]]
    dx_min = float(np.min(valid_dx)) if len(valid_dx) else -1.0
    dy_min = float(np.min(valid_dy)) if len(valid_dy) else -1.0

    valid = finite_ok and dx_min > 0.02 and dy_min > 0.02 and in_bounds > 0.45
    return {
        "valid": valid,
        "dx_min_px": round(dx_min, 5),
        "dy_min_px": round(dy_min, 5),
        "valid_source_fraction": round(in_bounds, 4),
    }


def fit_single_model(
    model_name: str,
    obj_list: list[np.ndarray],
    img_list: list[np.ndarray],
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], list[np.ndarray]]:
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-7)
    if model_name == "OPENCV_FISHEYE":
        obj_fe = [o.reshape(1, -1, 3).astype(np.float64) for o in obj_list]
        img_fe = [p.reshape(1, -1, 2).astype(np.float64) for p in img_list]
        K = np.eye(3, dtype=np.float64)
        D = np.zeros((4, 1), dtype=np.float64)
        flags = cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW
        _, K, D, rvecs, tvecs = cv2.fisheye.calibrate(
            obj_fe, img_fe, (width, height), K, D, None, None, flags=flags, criteria=criteria
        )
        return K, D.flatten()[:4], list(rvecs), list(tvecs)

    obj_std = [o.reshape(-1, 3).astype(np.float32) for o in obj_list]
    img_std = [p.reshape(-1, 1, 2).astype(np.float32) for p in img_list]
    if model_name == "OPENCV":
        # COLMAP's OPENCV model uses 4 distortion params [k1, k2, p1, p2] with k3 == 0;
        # fix k3=0 during optimization rather than fitting 5 params and truncating k3!
        flags = cv2.CALIB_FIX_K3
    elif model_name == "FULL_OPENCV":
        flags = cv2.CALIB_RATIONAL_MODEL
    else:
        raise ValueError(f"Unsupported camera model {model_name!r}")

    _, K, D, rvecs, tvecs = cv2.calibrateCamera(
        obj_std, img_std, (width, height), None, None, flags=flags, criteria=criteria
    )
    d_flat = D.flatten()
    d_out = d_flat[:4] if model_name == "OPENCV" else d_flat[:8]
    return K, d_out, list(rvecs), list(tvecs)


def evaluate_model(
    model_name: str,
    obj_list: list[np.ndarray],
    img_list: list[np.ndarray],
    id_list: list[list[int]],
    view_names: list[str],
    width: int,
    height: int,
) -> dict:
    K, D, rvecs, tvecs = fit_single_model(model_name, obj_list, img_list, width, height)

    cx0, cy0 = width / 2.0, height / 2.0
    r_max = math.hypot(cx0, cy0)

    sq_errors_all: list[float] = []
    sq_errors_outer: list[float] = []
    per_view_rms: dict[str, float] = {}
    per_view_diagnostics: list[dict] = []

    for name, o, p, cids, rv, tv in zip(view_names, obj_list, img_list, id_list, rvecs, tvecs):
        proj = project_points_model(model_name, o, rv, tv, K, D)
        pts = p.reshape(-1, 2)
        err = np.linalg.norm(proj - pts, axis=1)
        v_rms = float(np.sqrt(np.mean(err ** 2)))
        v_p95 = float(np.percentile(err, 95))
        v_max = float(np.max(err))
        per_view_rms[name] = round(v_rms, 4)

        # Board center distance and tilt angle relative to optical axis (+Z_cam)
        R_cb, _ = cv2.Rodrigues(rv.reshape(3, 1).astype(np.float64))
        board_center_cam = (R_cb @ o.mean(axis=0).reshape(3, 1) + tv.reshape(3, 1)).reshape(3)
        board_dist_m = float(np.linalg.norm(board_center_cam))
        normal_z = abs(float(R_cb[2, 2]))
        tilt_deg = math.degrees(math.acos(max(0.0, min(1.0, normal_z))))

        per_view_diagnostics.append({
            "file": name,
            "num_corners": int(len(pts)),
            "corner_ids": cids,
            "rms_reprojection_px": round(v_rms, 4),
            "p95_reprojection_px": round(v_p95, 4),
            "max_reprojection_px": round(v_max, 4),
            "board_distance_m": round(board_dist_m, 4),
            "board_tilt_deg": round(tilt_deg, 2),
        })

        sq_errors_all.extend((err ** 2).tolist())
        radii = np.hypot(pts[:, 0] - cx0, pts[:, 1] - cy0)
        outer_mask = radii >= 0.60 * r_max
        if np.any(outer_mask):
            sq_errors_outer.extend((err[outer_mask] ** 2).tolist())

    rms_all = float(np.sqrt(np.mean(sq_errors_all)))
    p95_all = float(np.percentile(np.sqrt(sq_errors_all), 95))
    max_all = float(np.max(np.sqrt(sq_errors_all)))
    rms_outer = float(np.sqrt(np.mean(sq_errors_outer))) if sq_errors_outer else rms_all

    # Leave-one-view-out cross-validation (up to 12 folds for speed)
    n_views = len(obj_list)
    step = max(1, n_views // 12)
    cv_sq_errors: list[float] = []
    cv_folds = 0
    for hold_idx in range(0, n_views, step):
        if n_views < 6:
            break
        train_obj = [o for i, o in enumerate(obj_list) if i != hold_idx]
        train_img = [p for i, p in enumerate(img_list) if i != hold_idx]
        try:
            K_cv, D_cv, _, _ = fit_single_model(model_name, train_obj, train_img, width, height)
            ok, rv_ho, tv_ho = solve_pnp_view(
                model_name, obj_list[hold_idx], img_list[hold_idx], K_cv, D_cv
            )
            if ok:
                proj_ho = project_points_model(model_name, obj_list[hold_idx], rv_ho, tv_ho, K_cv, D_cv)
                err_ho = np.linalg.norm(proj_ho - img_list[hold_idx].reshape(-1, 2), axis=1)
                cv_sq_errors.extend((err_ho ** 2).tolist())
                cv_folds += 1
        except cv2.error:
            cv_sq_errors.append(100.0)

    cv_rms = float(np.sqrt(np.mean(cv_sq_errors))) if cv_sq_errors else float("inf")
    bijectivity = check_undistort_bijectivity(model_name, K, D, width, height)

    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    colmap_params = [fx, fy, cx, cy, *[float(x) for x in D.tolist()]]

    # Estimate effective horizontal FOV from calibrated model
    if model_name == "OPENCV_FISHEYE":
        left_ray = cv2.fisheye.undistortPoints(
            np.array([[[0.0, cy]]], dtype=np.float64), K.astype(np.float64), D.reshape(4, 1).astype(np.float64)
        )[0, 0, 0]
        right_ray = cv2.fisheye.undistortPoints(
            np.array([[[float(width - 1), cy]]], dtype=np.float64), K.astype(np.float64), D.reshape(4, 1).astype(np.float64)
        )[0, 0, 0]
    else:
        left_ray = cv2.undistortPoints(
            np.array([[[0.0, cy]]], dtype=np.float64), K.astype(np.float64), D.astype(np.float64)
        )[0, 0, 0]
        right_ray = cv2.undistortPoints(
            np.array([[[float(width - 1), cy]]], dtype=np.float64), K.astype(np.float64), D.astype(np.float64)
        )[0, 0, 0]
    hfov_deg = math.degrees(abs(math.atan(left_ray)) + abs(math.atan(right_ray)))

    return {
        "colmap_camera_model": model_name,
        "colmap_camera_params": colmap_params,
        "camera_matrix": K.tolist(),
        "dist_coeffs": D.tolist(),
        "rms_reprojection_px": round(rms_all, 4),
        "p95_reprojection_px": round(p95_all, 4),
        "max_reprojection_px": round(max_all, 4),
        "outer_field_rms_px": round(rms_outer, 4),
        "holdout_cv_rms_px": round(cv_rms, 4),
        "holdout_folds_evaluated": cv_folds,
        "estimated_hfov_deg": round(hfov_deg, 2),
        "undistort_check": bijectivity,
        "per_view_rms_px": per_view_rms,
        "per_view_diagnostics": per_view_diagnostics,
    }


def calibrate_from_directory(
    calib_dir: Path,
    measured_bar_mm: float | None = None,
    images_dir: Path | None = None,
    board_overrides: dict | None = None,
) -> dict:
    calib_dir.mkdir(parents=True, exist_ok=True)
    spec, board, detector = load_board_config(
        calib_dir, measured_bar_mm=measured_bar_mm, board_overrides=board_overrides
    )
    src_images_dir = (images_dir or (calib_dir / "images")).resolve()
    candidates = sorted(
        [*src_images_dir.glob("*.png"), *src_images_dir.glob("*.jpg"), *src_images_dir.glob("*.jpeg")]
    )
    if not candidates:
        raise RuntimeError(f"No calibration images found in {src_images_dir}")

    obj_list: list[np.ndarray] = []
    img_list: list[np.ndarray] = []
    id_list: list[list[int]] = []
    view_names: list[str] = []
    rejected_views: list[dict] = []
    all_pts_xy: list[np.ndarray] = []
    aspects: list[float] = []

    width: int | None = None
    height: int | None = None

    for img_path in candidates:
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            rejected_views.append({"file": img_path.name, "reason": "unreadable_image"})
            continue
        h, w = img.shape[:2]
        if width is None:
            width, height = w, h
        elif (w, h) != (width, height):
            raise RuntimeError(
                f"Resolution mismatch in calibration set: {img_path.name} is {w}x{h}, expected {width}x{height}"
            )
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        c_corners, c_ids, _, _ = detector.detectBoard(gray)
        if c_corners is None or c_ids is None or len(c_corners) < 6:
            n_det = 0 if c_corners is None else int(len(c_corners))
            rejected_views.append({"file": img_path.name, "reason": f"insufficient_corners:{n_det}"})
            continue
        obj_pts, img_pts = board.matchImagePoints(c_corners, c_ids)
        if obj_pts is None or len(obj_pts) < 6:
            rejected_views.append({"file": img_path.name, "reason": "matchImagePoints_under_6"})
            continue
        # Reject purely collinear detections (single row/col of ChArUco corners is degenerate for homography/PnP)
        xy_board = obj_pts.reshape(-1, 3)[:, :2]
        if np.linalg.matrix_rank(xy_board - xy_board.mean(axis=0), tol=1e-4) < 2:
            rejected_views.append({"file": img_path.name, "reason": "collinear_corners"})
            continue

        obj_list.append(obj_pts.reshape(-1, 3))
        img_list.append(img_pts.reshape(-1, 2))
        id_list.append([int(x) for x in c_ids.flatten().tolist()])
        view_names.append(img_path.name)
        all_pts_xy.append(img_pts.reshape(-1, 2))
        aspects.append(pose_descriptor(c_corners, w, h)["aspect"])

    if width is None or height is None or len(obj_list) < 8:
        raise RuntimeError(
            f"Need at least 8 valid non-degenerate ChArUco views; found {len(obj_list)} in {src_images_dir}"
        )

    pts_concat = np.vstack(all_pts_xy)
    grid_counts = np.zeros((3, 3), dtype=int)
    gx = np.clip((pts_concat[:, 0] / width * 3).astype(int), 0, 2)
    gy = np.clip((pts_concat[:, 1] / height * 3).astype(int), 0, 2)
    for ix, iy in zip(gx, gy):
        grid_counts[iy, ix] += 1
    cells_covered = int(np.sum(grid_counts >= 3))
    radii = np.hypot(pts_concat[:, 0] - width / 2.0, pts_concat[:, 1] - height / 2.0)
    outer_fraction = float(np.mean(radii >= 0.60 * math.hypot(width / 2.0, height / 2.0)))
    tilt_diversity = float(np.percentile(aspects, 90) - np.percentile(aspects, 10))

    warnings: list[str] = []
    if cells_covered < 7:
        warnings.append(
            f"Only {cells_covered}/9 image grid cells have >=3 corners; outer-edge distortion may be under-constrained."
        )
    if outer_fraction < 0.12:
        warnings.append(
            f"Outer-field corner fraction is low ({outer_fraction:.1%}); capture board closer to frame borders."
        )
    if tilt_diversity < 0.12:
        warnings.append(
            "Low tilt diversity across views; focal length uncertainty increases without 20-40 deg board tilts."
        )

    model_results: dict[str, dict] = {}
    for model_name in ("OPENCV_FISHEYE", "FULL_OPENCV", "OPENCV"):
        try:
            model_results[model_name] = evaluate_model(
                model_name, obj_list, img_list, id_list, view_names, width, height
            )
        except cv2.error as exc:
            model_results[model_name] = {"error": str(exc), "valid": False}

    valid_candidates = [
        res for res in model_results.values()
        if "colmap_camera_params" in res and res["undistort_check"]["valid"]
    ]
    if not valid_candidates:
        raise RuntimeError(
            f"No candidate camera model produced a valid bijective calibration: {json.dumps(model_results, indent=2)}"
        )

    # Select model by lowest held-out cross-validation RMS error (tie-break by outer-field RMS & fewer params)
    valid_candidates.sort(
        key=lambda r: (
            r["holdout_cv_rms_px"],
            r["outer_field_rms_px"],
            len(r["colmap_camera_params"]),
        )
    )
    winner = valid_candidates[0]

    # Save undistorted check image from first valid view
    check_dir = calib_dir / "undistorted_check"
    check_dir.mkdir(parents=True, exist_ok=True)
    sample_img = cv2.imread(str(src_images_dir / view_names[0]), cv2.IMREAD_COLOR)
    if sample_img is not None:
        K_w = np.array(winner["camera_matrix"], dtype=np.float64)
        D_w = np.array(winner["dist_coeffs"], dtype=np.float64)
        new_K = K_w.copy()
        new_K[0, 0] *= 0.70
        new_K[1, 1] *= 0.70
        if winner["colmap_camera_model"] == "OPENCV_FISHEYE":
            m1, m2 = cv2.fisheye.initUndistortRectifyMap(
                K_w, D_w.reshape(4, 1), np.eye(3), new_K, (width, height), cv2.CV_32FC1
            )
        else:
            m1, m2 = cv2.initUndistortRectifyMap(
                K_w, D_w, np.eye(3), new_K, (width, height), cv2.CV_32FC1
            )
        undist_sample = cv2.remap(sample_img, m1, m2, interpolation=cv2.INTER_LINEAR)
        cv2.imwrite(str(check_dir / f"undistorted_{view_names[0]}"), undist_sample)

    summary = {
        "calibrated_at_utc": datetime.now(timezone.utc).isoformat(),
        "images_dir": str(src_images_dir),
        "image_width": width,
        "image_height": height,
        "num_input_images": len(candidates),
        "num_valid_views": len(obj_list),
        "rejected_views": rejected_views,
        "total_charuco_corners": int(len(pts_concat)),
        "coverage": {
            "grid_3x3_counts": grid_counts.tolist(),
            "cells_with_3plus_corners": cells_covered,
            "outer_field_corner_fraction": round(outer_fraction, 4),
            "aspect_tilt_spread_p90_p10": round(tilt_diversity, 4),
        },
        "warnings": warnings,
        "board_spec": spec,
        "selected_model": winner["colmap_camera_model"],
        "colmap_camera_model": winner["colmap_camera_model"],
        "colmap_camera_params": winner["colmap_camera_params"],
        "camera_matrix": winner["camera_matrix"],
        "dist_coeffs": winner["dist_coeffs"],
        "rms_reprojection_px": winner["rms_reprojection_px"],
        "p95_reprojection_px": winner["p95_reprojection_px"],
        "max_reprojection_px": winner["max_reprojection_px"],
        "holdout_cv_rms_px": winner["holdout_cv_rms_px"],
        "outer_field_rms_px": winner["outer_field_rms_px"],
        "estimated_hfov_deg": winner["estimated_hfov_deg"],
        "undistort_check": winner["undistort_check"],
        "per_view_diagnostics": winner["per_view_diagnostics"],
        "candidate_models": model_results,
    }
    out_file = calib_dir / "calibration.json"
    out_file.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--calib-dir",
        type=Path,
        default=DEFAULT_CALIB_DIR,
        help="Calibration output directory (default: d1-observations/calibration)",
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=None,
        help="Optional directory of saved calibration images (implies --calibrate-only unless --capture is set)",
    )
    parser.add_argument(
        "--rtsp",
        default=DEFAULT_RTSP,
        help="D1 RTSP stream URL",
    )
    parser.add_argument(
        "--target-views",
        type=int,
        default=16,
        help="Number of distinct steady views to auto-capture (default: 16)",
    )
    parser.add_argument(
        "--measured-bar-mm",
        type=float,
        default=None,
        help="Measured length in mm of the printed 100.0 mm check bar (corrects any printer scaling)",
    )
    parser.add_argument("--dictionary", default=None, help="Override OpenCV ArUco dictionary (e.g. DICT_5X5_100)")
    parser.add_argument("--squares-x", type=int, default=None, help="Override ChArUco squares along X")
    parser.add_argument("--squares-y", type=int, default=None, help="Override ChArUco squares along Y")
    parser.add_argument("--square-length-m", type=float, default=None, help="Override exact square side length in meters")
    parser.add_argument("--marker-length-m", type=float, default=None, help="Override exact marker side length in meters")
    parser.add_argument(
        "--cooldown-s",
        type=float,
        default=4.5,
        help="Pause in seconds after each saved view so you can reposition the board (default: 4.5)",
    )
    parser.add_argument(
        "--startup-delay-s",
        type=float,
        default=5.0,
        help="Initial walk-over countdown in seconds after stream opens (default: 5.0)",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Archive any previous calibration images/json into archive_<timestamp>/ before capturing",
    )
    parser.add_argument(
        "--calibrate-only",
        action="store_true",
        help="Skip RTSP capture and calibrate offline from saved images",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Show live OpenCV preview window during capture",
    )
    args = parser.parse_args()

    board_overrides = {
        "dictionary": args.dictionary,
        "squares_x": args.squares_x,
        "squares_y": args.squares_y,
        "square_length_m": args.square_length_m,
        "marker_length_m": args.marker_length_m,
    }
    offline_only = args.calibrate_only or (args.images_dir is not None)

    if not offline_only:
        capture_live_frames(
            calib_dir=args.calib_dir,
            rtsp_url=args.rtsp,
            target_views=args.target_views,
            measured_bar_mm=args.measured_bar_mm,
            board_overrides=board_overrides,
            gui=args.gui,
            cooldown_s=args.cooldown_s,
            startup_delay_s=args.startup_delay_s,
            fresh=args.fresh,
        )

    summary = calibrate_from_directory(
        calib_dir=args.calib_dir,
        measured_bar_mm=args.measured_bar_mm,
        images_dir=args.images_dir,
        board_overrides=board_overrides,
    )
    print("\n=== Calibration Summary ===")
    print(f"Resolution:          {summary['image_width']}x{summary['image_height']}")
    print(f"Valid views:         {summary['num_valid_views']}/{summary['num_input_images']} ({summary['total_charuco_corners']} corners)")
    print(f"Selected model:      {summary['selected_model']} (est. HFOV {summary['estimated_hfov_deg']:.1f} deg)")
    print(f"RMS / P95 / Max:     {summary['rms_reprojection_px']:.4f} / {summary['p95_reprojection_px']:.4f} / {summary['max_reprojection_px']:.4f} px")
    print(f"Holdout CV RMS:      {summary['holdout_cv_rms_px']:.4f} px")
    print(f"Outer-field RMS:     {summary['outer_field_rms_px']:.4f} px")
    print("Model comparison:")
    for name, res in summary["candidate_models"].items():
        if "rms_reprojection_px" in res:
            print(
                f"  - {name:15s}: RMS={res['rms_reprojection_px']:.4f} px, "
                f"CV={res['holdout_cv_rms_px']:.4f} px, "
                f"Outer={res['outer_field_rms_px']:.4f} px, "
                f"Bijective={res['undistort_check']['valid']}"
            )
        else:
            print(f"  - {name:15s}: FAILED ({res.get('error')})")
    for w in summary["warnings"]:
        print(f"WARNING: {w}")
    print(f"Saved calibration -> {args.calib_dir / 'calibration.json'}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as exc:
        print(f"Calibration ended: {exc}", file=sys.stderr)
        raise SystemExit(2)
