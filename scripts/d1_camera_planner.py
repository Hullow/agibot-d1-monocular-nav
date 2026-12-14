#!/Users/francis/Robotics/Mobile-robotics/Agibot-d1-ultra-w/.venv/bin/python
"""Conservative camera-only 2D motion planner for AgiBot D1 Ultra-W (Stage 4).

Strictly planning-only: NEVER connects to the robot SDK or commands motion.
Reads Stage 2/3 camera-only validation & metric dense point cloud artifacts:
  - <sweep_dir>/quality_report.json (Milestone 1 acceptance gate)
  - <sweep_dir>/metric_validation.json (independent metric check, if present)
  - <sweep_dir>/dense/scene_dense.ply (metric dense cloud in REP-103: +X fwd, +Y left, +Z up)

Free-space vs unknown-space cell model (2 cm grid):
  - OCCUPIED           : voxel-filtered dense obstacles 0.04..0.85 m above fitted floor
  - INFLATED_KEEP_OUT  : OCCUPIED dilated by ROBOT_WIDTH_M/2 + CLEARANCE_MARGIN_M (0.33 m)
  - OBSERVED_FLOOR     : reconstructed floor points |h| < 0.04 m
  - RAY_CLEARED        : cells strictly inside horizontal camera FOV AND strictly closer than
                         the first obstacle along that ray when OBSERVED_FLOOR or OCCUPIED
                         evidence exists beyond them (handles 0..0.45 m nose blind zone with
                         mandatory operator pre-move check warning)
  - UNKNOWN            : outside HFOV, behind robot (X <= 0), occluded behind obstacles, or
                         rays with no observed evidence — NEVER traversable.

Outputs (saved in <sweep_dir>/dense/):
  - plan.json
  - plan_overlay.png
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np

# Cleanly import shared geometry & PLY helpers from scripts/d1_clearance_map.py
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from d1_clearance_map import (  # noqa: E402
    CAMERA_FORWARD_OFFSET_M,
    CLEARANCE_MARGIN_M,
    ROBOT_LENGTH_M,
    ROBOT_WIDTH_M,
    fit_floor_plane_ransac,
    load_ply_xyz,
    voxel_density_filter,
)

# Grid cell states
STATE_UNKNOWN = 0
STATE_RAY_CLEARED = 1
STATE_OBSERVED_FLOOR = 2
STATE_INFLATED_KEEP_OUT = 3
STATE_OCCUPIED = 4

# Robot frame constants (camera lens at origin (0, 0), REP-103 +X forward, +Y left)
NOSE_AHEAD_OF_CAM_M = ROBOT_LENGTH_M / 2.0 - CAMERA_FORWARD_OFFSET_M  # 0.36 - 0.30 = 0.06 m
ROBOT_CENTER_X_M = -CAMERA_FORWARD_OFFSET_M  # -0.30 m
INFLATION_RADIUS_M = ROBOT_WIDTH_M / 2.0 + CLEARANCE_MARGIN_M  # 0.21 + 0.12 = 0.33 m

# Conservative planner limits
MAX_YAW_DEG = 35.0
REAR_SWING_WARN_DEG = 5.0
DEFAULT_MAX_STEP_M = 0.50
NOSE_BLIND_ZONE_M = 0.45
MIN_USEFUL_STEP_M = 0.05

# 2D grid bounds (matching d1_clearance_map.py)
GRID_RES_M = 0.02
GRID_X_MIN = -0.80
GRID_X_MAX = 3.00
GRID_Y_MIN = -1.80
GRID_Y_MAX = 1.80


def check_milestone1_gate(project_dir: Path) -> tuple[bool, dict]:
    """Validate Milestone 1 gate from quality_report.json (and metric_validation.json if present)."""
    qr_path = project_dir / "quality_report.json"
    mv_path = project_dir / "metric_validation.json"
    details: dict = {
        "quality_report_found": qr_path.is_file(),
        "metric_validation_found": mv_path.is_file(),
        "milestone_passed": False,
        "failed_gates": [],
        "independent_metric_error_mm": None,
        "independent_metric_rel_error": None,
        "hfov_deg": 112.0,
    }

    if not qr_path.is_file():
        details["reason"] = f"Missing {qr_path.name}"
        return False, details

    try:
        qr = json.loads(qr_path.read_text())
    except Exception as exc:
        details["reason"] = f"Failed to parse {qr_path.name}: {exc}"
        return False, details

    # Extract HFOV from calibration if available
    try:
        calib = qr.get("calibration", {})
        if "fx" in calib and "image_width" in calib:
            w = float(calib["image_width"])
            fx = float(calib["fx"])
            if fx > 0 and w > 0:
                details["hfov_deg"] = round(math.degrees(2.0 * math.atan(w / (2.0 * fx))), 2)
    except Exception:
        pass

    milestone_passed = bool(qr.get("milestone_passed", False))
    failed_gates: list[str] = []
    gates = qr.get("acceptance_gates") or {}
    for gate_name, gate_val in gates.items():
        if isinstance(gate_val, dict) and not bool(gate_val.get("passed", False)):
            failed_gates.append(f"{gate_name}: {gate_val.get('detail', 'failed')}")

    # Extract metric summary from quality_report or metric_validation.json
    metric_src = qr.get("scale_and_metric") or {}
    if mv_path.is_file():
        try:
            mv = json.loads(mv_path.read_text())
            metric_src = mv
            if not bool(mv.get("is_metric_scaled", False)):
                failed_gates.append("metric_validation: is_metric_scaled is False")
            ind_sum = mv.get("independent_summary") or {}
            if ind_sum and not bool(ind_sum.get("all_passed", False)):
                failed_gates.append("metric_validation: independent_summary.all_passed is False")
        except Exception as exc:
            failed_gates.append(f"metric_validation parse error: {exc}")

    ind_sum = metric_src.get("independent_summary") or {}
    if "max_abs_error_mm" in ind_sum:
        details["independent_metric_error_mm"] = round(float(ind_sum["max_abs_error_mm"]), 2)
    if "max_rel_error" in ind_sum:
        details["independent_metric_rel_error"] = round(float(ind_sum["max_rel_error"]), 4)

    passed = milestone_passed and len(failed_gates) == 0
    details["milestone_passed"] = passed
    details["failed_gates"] = failed_gates
    if not passed:
        if failed_gates:
            details["reason"] = "Milestone 1 gate failed: " + "; ".join(failed_gates)
        else:
            details["reason"] = "quality_report.json reports milestone_passed=false"
    else:
        details["reason"] = "All Milestone 1 gates passed"
    return passed, details


def build_planner_grid(pts_raw: np.ndarray, hfov_deg: float = 112.0) -> dict:
    """Build honest 5-state 2D planner grid from metric 3D point cloud."""
    finite = np.all(np.isfinite(pts_raw), axis=1)
    pts = pts_raw[finite]
    n_plane, d_plane, floor_info = fit_floor_plane_ransac(pts)

    # Rotate points so fitted floor plane is Z=0, preserving +X forward / +Y left
    z_hat = n_plane / np.linalg.norm(n_plane)
    x_raw = np.array([1.0, 0.0, 0.0])
    x_hat = x_raw - np.dot(x_raw, z_hat) * z_hat
    x_hat /= np.linalg.norm(x_hat)
    y_hat = np.cross(z_hat, x_hat)
    R_floor = np.vstack([x_hat, y_hat, z_hat])

    origin_on_floor = np.array([0.0, 0.0, -d_plane / n_plane[2]])
    pts_f = (pts - origin_on_floor) @ R_floor.T

    in_roi = (pts_f[:, 0] >= 0.15) & (pts_f[:, 0] <= 3.20) & (np.abs(pts_f[:, 1]) <= 2.00)
    pts_roi = pts_f[in_roi]

    floor_pts = pts_roi[(pts_roi[:, 2] >= -0.04) & (pts_roi[:, 2] < 0.04)]
    obs_pts_raw = pts_roi[(pts_roi[:, 2] >= 0.04) & (pts_roi[:, 2] <= 0.85)]
    obs_pts = voxel_density_filter(obs_pts_raw, voxel_m=0.04, min_pts=5)

    res = GRID_RES_M
    nx = int(round((GRID_X_MAX - GRID_X_MIN) / res))
    ny = int(round((GRID_Y_MAX - GRID_Y_MIN) / res))

    floor_mask = np.zeros((nx, ny), dtype=np.uint8)
    occ_mask = np.zeros((nx, ny), dtype=np.uint8)
    max_height_grid = np.full((nx, ny), np.nan, dtype=np.float32)

    if len(floor_pts) > 0:
        fx_i = np.floor((floor_pts[:, 0] - GRID_X_MIN) / res).astype(np.int32)
        fy_i = np.floor((floor_pts[:, 1] - GRID_Y_MIN) / res).astype(np.int32)
        valid = (fx_i >= 0) & (fx_i < nx) & (fy_i >= 0) & (fy_i < ny)
        floor_mask[fx_i[valid], fy_i[valid]] = 1
        floor_mask = cv2.morphologyEx(floor_mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    if len(obs_pts) > 0:
        ox = np.floor((obs_pts[:, 0] - GRID_X_MIN) / res).astype(np.int32)
        oy = np.floor((obs_pts[:, 1] - GRID_Y_MIN) / res).astype(np.int32)
        valid = (ox >= 0) & (ox < nx) & (oy >= 0) & (oy < ny)
        ox, oy, oz = ox[valid], oy[valid], obs_pts[valid, 2]
        occ_mask[ox, oy] = 1
        for xi, yi, zi in zip(ox, oy, oz):
            cur = max_height_grid[xi, yi]
            if np.isnan(cur) or zi > cur:
                max_height_grid[xi, yi] = zi

    # Inflate OCCUPIED by ROBOT_WIDTH_M/2 + CLEARANCE_MARGIN_M = 0.33 m
    inflate_r_px = int(math.ceil(INFLATION_RADIUS_M / res))
    ksize = 2 * inflate_r_px + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    inflated_mask = cv2.dilate(occ_mask, kernel)

    # Ray-clearing inside camera HFOV wedge:
    # A cell along a forward ray (X > 0, |theta| <= hfov/2) is RAY_CLEARED iff:
    #   1) it is strictly closer than the first OCCUPIED cell along that ray, AND
    #   2) there is observed evidence (OBSERVED_FLOOR or OCCUPIED) beyond it along that ray.
    # Cells behind the first obstacle (occluded), outside HFOV, or X <= 0 remain UNKNOWN.
    ray_cleared_mask = np.zeros((nx, ny), dtype=np.uint8)
    half_fov_rad = math.radians(hfov_deg / 2.0)
    angles = np.linspace(-half_fov_rad, half_fov_rad, 451)  # ~0.25 deg angular step
    r_steps = np.arange(0.02, 3.00, 0.01)  # 1 cm radial step

    for ang in angles:
        ca = math.cos(float(ang))
        sa = math.sin(float(ang))
        xs = r_steps * ca
        ys = r_steps * sa
        ixs = np.floor((xs - GRID_X_MIN) / res).astype(np.int32)
        iys = np.floor((ys - GRID_Y_MIN) / res).astype(np.int32)
        in_bounds = (xs > 0.0) & (ixs >= 0) & (ixs < nx) & (iys >= 0) & (iys < ny)
        if not np.any(in_bounds):
            continue
        ixs = ixs[in_bounds]
        iys = iys[in_bounds]

        occ_hits = np.flatnonzero(occ_mask[ixs, iys] > 0)
        if len(occ_hits) > 0:
            # First obstacle along ray provides evidence beyond closer cells; stop strictly before it
            end_idx = int(occ_hits[0])
            if end_idx > 0:
                ray_cleared_mask[ixs[:end_idx], iys[:end_idx]] = 1
        else:
            # No obstacle along this ray; only clear up to furthest OBSERVED_FLOOR cell
            floor_hits = np.flatnonzero(floor_mask[ixs, iys] > 0)
            if len(floor_hits) > 0:
                end_idx = int(floor_hits[-1])
                if end_idx > 0:
                    ray_cleared_mask[ixs[:end_idx], iys[:end_idx]] = 1

    # Compose final 5-state grid in strict safety priority order
    grid = np.full((nx, ny), STATE_UNKNOWN, dtype=np.uint8)
    grid[ray_cleared_mask > 0] = STATE_RAY_CLEARED
    grid[floor_mask > 0] = STATE_OBSERVED_FLOOR
    grid[inflated_mask > 0] = STATE_INFLATED_KEEP_OUT
    grid[occ_mask > 0] = STATE_OCCUPIED

    # Extract occupied cell centers + heights for exact swept-body clearance checks
    occ_ix, occ_iy = np.where(occ_mask > 0)
    if len(occ_ix) > 0:
        occ_xy = np.column_stack([
            GRID_X_MIN + (occ_ix + 0.5) * res,
            GRID_Y_MIN + (occ_iy + 0.5) * res,
        ])
        occ_h = max_height_grid[occ_ix, occ_iy].astype(np.float64)
        occ_h = np.where(np.isnan(occ_h), 0.20, occ_h)
    else:
        occ_xy = np.empty((0, 2), dtype=np.float64)
        occ_h = np.empty((0,), dtype=np.float64)

    return {
        "grid": grid,
        "floor_mask": floor_mask,
        "ray_cleared_mask": ray_cleared_mask,
        "inflated_mask": inflated_mask,
        "occ_mask": occ_mask,
        "max_height_grid": max_height_grid,
        "occ_xy": occ_xy,
        "occ_h": occ_h,
        "floor_info": floor_info,
        "hfov_deg": hfov_deg,
        "nx": nx,
        "ny": ny,
        "res": res,
        "stats": {
            "total_dense_points": int(len(pts)),
            "floor_points_in_roi": int(len(floor_pts)),
            "obstacle_points_filtered": int(len(obs_pts)),
        },
    }


def _xy_to_grid_state(grid: np.ndarray, x: float, y: float) -> int:
    ix = int(math.floor((x - GRID_X_MIN) / GRID_RES_M))
    iy = int(math.floor((y - GRID_Y_MIN) / GRID_RES_M))
    nx, ny = grid.shape
    if ix < 0 or ix >= nx or iy < 0 or iy >= ny:
        return STATE_UNKNOWN
    return int(grid[ix, iy])


def _point_to_oriented_box_distance(
    pts_xy: np.ndarray,
    center_xy: np.ndarray,
    yaw_rad: float,
    half_len: float,
    half_wid: float,
) -> np.ndarray:
    """Exact Euclidean distance from each 2D point to the robot's oriented rectangle."""
    if len(pts_xy) == 0:
        return np.empty((0,), dtype=np.float64)
    c = math.cos(yaw_rad)
    s = math.sin(yaw_rad)
    rel = pts_xy - center_xy[None, :]
    # Rotate into robot local frame: local_x forward, local_y left
    lx = rel[:, 0] * c + rel[:, 1] * s
    ly = -rel[:, 0] * s + rel[:, 1] * c
    dx = np.maximum(np.abs(lx) - half_len, 0.0)
    dy = np.maximum(np.abs(ly) - half_wid, 0.0)
    return np.hypot(dx, dy)


def _robot_corners_world(center_xy: np.ndarray, yaw_rad: float, margin: float = 0.0) -> np.ndarray:
    """4 corners of the robot body (+ optional margin) in world (X, Y) meters."""
    hl = ROBOT_LENGTH_M / 2.0 + margin
    hw = ROBOT_WIDTH_M / 2.0 + margin
    local = np.array([
        [hl, hw],
        [hl, -hw],
        [-hl, -hw],
        [-hl, hw],
    ], dtype=np.float64)
    c = math.cos(yaw_rad)
    s = math.sin(yaw_rad)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    return (local @ rot.T) + center_xy[None, :]


def evaluate_primitive(
    grid_data: dict,
    yaw_deg: float,
    forward_m: float,
    max_step_m: float = DEFAULT_MAX_STEP_M,
) -> dict:
    """Evaluate a conservative 2-segment primitive: turn-in-place (yaw_deg) + straight forward (forward_m).

    Checks:
      1. Bounds: |yaw_deg| <= MAX_YAW_DEG, 0 <= forward_m <= max_step_m.
      2. Turn-in-place swept body (0.72 x 0.42 m) + 0.12 m margin stays clear of all OCCUPIED obstacles.
      3. Forward translation swept body + 0.12 m margin stays clear of all OCCUPIED obstacles.
      4. Forward swept corridor (nose centerline + front bumper once past pinhole cone) stays strictly
         inside OBSERVED_FLOOR | RAY_CLEARED (never touches INFLATED_KEEP_OUT, OCCUPIED, or UNKNOWN).
    """
    grid = grid_data["grid"]
    occ_xy = grid_data["occ_xy"]
    occ_h = grid_data["occ_h"]
    half_len = ROBOT_LENGTH_M / 2.0
    half_wid = ROBOT_WIDTH_M / 2.0
    c0 = np.array([ROBOT_CENTER_X_M, 0.0], dtype=np.float64)

    result: dict = {
        "feasible": False,
        "yaw_deg": round(float(yaw_deg), 2),
        "forward_m": round(float(forward_m), 3),
        "min_clearance_m": None,
        "uses_nose_blind_zone": False,
        "rear_swing_warning": abs(yaw_deg) > REAR_SWING_WARN_DEG,
        "hold_reason": None,
        "blocking_obstacle": None,
        "blocking_state": None,
        "blocking_s_m": None,
    }

    if abs(yaw_deg) > MAX_YAW_DEG + 1e-6:
        result["hold_reason"] = (
            f"Requested yaw {yaw_deg:+.1f} deg exceeds conservative turn-in-place limit "
            f"(+/-{MAX_YAW_DEG:.0f} deg; rear/lateral clearance is UNKNOWN)."
        )
        return result

    if forward_m < 0.0:
        result["hold_reason"] = "Blind reverse motion (forward_m < 0) is forbidden; rear space is UNKNOWN."
        return result

    if forward_m > max_step_m + 1e-6:
        result["hold_reason"] = (
            f"Requested step {forward_m:.2f} m exceeds conservative single-step limit ({max_step_m:.2f} m)."
        )
        return result

    min_clearance = float("inf")
    nearest_obs_info: dict | None = None

    def check_body_pose(center_xy: np.ndarray, yaw_rad: float, phase_label: str) -> bool:
        nonlocal min_clearance, nearest_obs_info
        if len(occ_xy) == 0:
            return True
        dists = _point_to_oriented_box_distance(occ_xy, center_xy, yaw_rad, half_len, half_wid)
        idx = int(np.argmin(dists))
        d_min = float(dists[idx])
        if d_min < min_clearance:
            min_clearance = d_min
            ox, oy = float(occ_xy[idx, 0]), float(occ_xy[idx, 1])
            oh = float(occ_h[idx])
            nearest_obs_info = {
                "x_m": round(ox, 3),
                "y_m": round(oy, 3),
                "height_m": round(oh, 3),
                "distance_from_origin_m": round(math.hypot(ox, oy), 3),
                "body_clearance_m": round(d_min, 3),
            }
        if d_min < CLEARANCE_MARGIN_M - 1e-6:
            ox, oy = float(occ_xy[idx, 0]), float(occ_xy[idx, 1])
            oh = float(occ_h[idx])
            result["blocking_obstacle"] = {
                "x_m": round(ox, 3),
                "y_m": round(oy, 3),
                "height_m": round(oh, 3),
                "distance_from_origin_m": round(math.hypot(ox, oy), 3),
                "body_clearance_m": round(d_min, 3),
            }
            result["blocking_state"] = "OCCUPIED_CLEARANCE_VIOLATION"
            result["hold_reason"] = (
                f"Blocked during {phase_label}: obstacle at (x={ox:.2f} m, y={oy:+.2f} m, h={oh:.2f} m) "
                f"leaves only {d_min:.2f} m body clearance (< {CLEARANCE_MARGIN_M:.2f} m required)."
            )
            return False
        return True

    # Segment 1: Turn-in-place from 0 to yaw_deg around robot center c0
    n_turn = max(2, int(math.ceil(abs(yaw_deg) / 2.5)) + 1)
    for deg in np.linspace(0.0, yaw_deg, n_turn):
        yaw_rad = math.radians(float(deg))
        if not check_body_pose(c0, yaw_rad, f"turn-in-place ({deg:+.1f} deg)"):
            result["min_clearance_m"] = round(min_clearance, 3) if math.isfinite(min_clearance) else None
            return result
        # Also verify the rotated front nose stays in OBSERVED_FLOOR | RAY_CLEARED (not INFLATED/OCCUPIED/UNKNOWN)
        nose_xy = c0 + half_len * np.array([math.cos(yaw_rad), math.sin(yaw_rad)])
        st = _xy_to_grid_state(grid, float(nose_xy[0]), float(nose_xy[1]))
        if st == STATE_RAY_CLEARED and float(nose_xy[0]) <= NOSE_BLIND_ZONE_M:
            result["uses_nose_blind_zone"] = True
        if st not in (STATE_OBSERVED_FLOOR, STATE_RAY_CLEARED):
            result["blocking_state"] = _state_name(st)
            result["blocking_s_m"] = 0.0
            result["blocking_obstacle"] = _find_nearest_obstacle(occ_xy, occ_h, nose_xy)
            obs_txt = _format_obs_snippet(result["blocking_obstacle"])
            result["hold_reason"] = (
                f"Blocked during turn-in-place at {deg:+.1f} deg: front nose enters {_state_name(st)} "
                f"at (x={nose_xy[0]:.2f} m, y={nose_xy[1]:+.2f} m){obs_txt}."
            )
            result["min_clearance_m"] = round(min_clearance, 3) if math.isfinite(min_clearance) else None
            return result

    # Segment 2: Straight forward from s = 0 to s = forward_m along heading yaw_rad
    yaw_rad = math.radians(float(yaw_deg))
    u = np.array([math.cos(yaw_rad), math.sin(yaw_rad)], dtype=np.float64)
    v_left = np.array([-math.sin(yaw_rad), math.cos(yaw_rad)], dtype=np.float64)
    n_fwd = max(2, int(math.ceil(forward_m / 0.01)) + 1)

    for s_val in np.linspace(0.0, forward_m, n_fwd):
        s_f = float(s_val)
        c_s = c0 + s_f * u
        if not check_body_pose(c_s, yaw_rad, f"forward step (s={s_f:.2f} m)"):
            result["blocking_s_m"] = round(s_f, 3)
            result["min_clearance_m"] = round(min_clearance, 3) if math.isfinite(min_clearance) else None
            return result

        # Check front nose centerline against grid states (INFLATED_KEEP_OUT already encodes 0.33 m corridor!)
        nose_s = c_s + half_len * u
        st_nose = _xy_to_grid_state(grid, float(nose_s[0]), float(nose_s[1]))
        if st_nose == STATE_RAY_CLEARED and float(nose_s[0]) <= NOSE_BLIND_ZONE_M:
            result["uses_nose_blind_zone"] = True
        if st_nose not in (STATE_OBSERVED_FLOOR, STATE_RAY_CLEARED):
            result["blocking_state"] = _state_name(st_nose)
            result["blocking_s_m"] = round(s_f, 3)
            result["blocking_obstacle"] = _find_nearest_obstacle(occ_xy, occ_h, nose_s)
            obs_txt = _format_obs_snippet(result["blocking_obstacle"])
            result["hold_reason"] = (
                f"Forward corridor blocked at step s={s_f:.2f} m (nose at x={nose_s[0]:.2f} m, y={nose_s[1]:+.2f} m): "
                f"enters {_state_name(st_nose)}{obs_txt}."
            )
            result["min_clearance_m"] = round(min_clearance, 3) if math.isfinite(min_clearance) else None
            return result

        # Once a front body corner is past the immediate 0.25 m pinhole FOV cone neck (where HFOV
        # exceeds robot half-width + margin), also verify front-left & front-right body corners do
        # not enter UNKNOWN (prevents clipping unobserved edges outside camera HFOV or behind obstacles).
        for side_sign, side_name in ((1.0, "front-left"), (-1.0, "front-right")):
            corner = nose_s + (side_sign * half_wid) * v_left
            if float(corner[0]) < 0.25:
                continue
            st_c = _xy_to_grid_state(grid, float(corner[0]), float(corner[1]))
            if st_c == STATE_RAY_CLEARED and float(corner[0]) <= NOSE_BLIND_ZONE_M:
                result["uses_nose_blind_zone"] = True
            if st_c in (STATE_UNKNOWN, STATE_OCCUPIED):
                result["blocking_state"] = _state_name(st_c)
                result["blocking_s_m"] = round(s_f, 3)
                result["blocking_obstacle"] = _find_nearest_obstacle(occ_xy, occ_h, corner)
                obs_txt = _format_obs_snippet(result["blocking_obstacle"])
                result["hold_reason"] = (
                    f"Forward corridor blocked at step s={s_f:.2f} m: {side_name} body corner "
                    f"(x={corner[0]:.2f} m, y={corner[1]:+.2f} m) enters {_state_name(st_c)}{obs_txt}."
                )
                result["min_clearance_m"] = round(min_clearance, 3) if math.isfinite(min_clearance) else None
                return result

    result["feasible"] = True
    result["min_clearance_m"] = round(min_clearance, 3) if math.isfinite(min_clearance) else None
    result["nearest_obstacle"] = nearest_obs_info
    return result


def _state_name(state: int) -> str:
    return {
        STATE_UNKNOWN: "UNKNOWN",
        STATE_RAY_CLEARED: "RAY_CLEARED",
        STATE_OBSERVED_FLOOR: "OBSERVED_FLOOR",
        STATE_INFLATED_KEEP_OUT: "INFLATED_KEEP_OUT",
        STATE_OCCUPIED: "OCCUPIED",
    }.get(state, f"STATE_{state}")


def _find_nearest_obstacle(occ_xy: np.ndarray, occ_h: np.ndarray, ref_xy: np.ndarray) -> dict | None:
    if len(occ_xy) == 0:
        return None
    dists = np.hypot(occ_xy[:, 0] - ref_xy[0], occ_xy[:, 1] - ref_xy[1])
    idx = int(np.argmin(dists))
    ox, oy = float(occ_xy[idx, 0]), float(occ_xy[idx, 1])
    oh = float(occ_h[idx])
    return {
        "x_m": round(ox, 3),
        "y_m": round(oy, 3),
        "height_m": round(oh, 3),
        "distance_from_origin_m": round(math.hypot(ox, oy), 3),
        "distance_to_check_pt_m": round(float(dists[idx]), 3),
    }


def _format_obs_snippet(obs: dict | None) -> str:
    if not obs:
        return ""
    return (
        f" (nearest obstacle at x={obs['x_m']:.2f} m, y={obs['y_m']:+.2f} m, "
        f"h={obs['height_m']:.2f} m, range={obs['distance_from_origin_m']:.2f} m)"
    )


def compute_max_safe_forward(grid_data: dict, yaw_deg: float = 0.0, max_probe_m: float = 2.50) -> tuple[float, dict | None]:
    """Find the furthest safe forward distance along yaw_deg (in 1 cm increments)."""
    best_s = 0.0
    first_fail: dict | None = None
    # Check 0.00 first
    ev0 = evaluate_primitive(grid_data, yaw_deg=yaw_deg, forward_m=0.0, max_step_m=max_probe_m)
    if not ev0["feasible"]:
        return 0.0, ev0
    for cm in range(1, int(round(max_probe_m * 100)) + 1):
        s_m = cm / 100.0
        ev = evaluate_primitive(grid_data, yaw_deg=yaw_deg, forward_m=s_m, max_step_m=max_probe_m)
        if ev["feasible"]:
            best_s = s_m
        else:
            first_fail = ev
            break
    return round(best_s, 3), first_fail


def plan_motion(
    grid_data: dict,
    mode: str = "goal",
    goal_x: float = 0.50,
    goal_y: float = 0.0,
    max_step_m: float = DEFAULT_MAX_STEP_M,
    milestone1_passed: bool = True,
    milestone1_details: dict | None = None,
    allow_unvalidated: bool = False,
) -> dict:
    """Run conservative 2D camera-only motion planner and return structured plan dict."""
    max_straight_m, straight_fail = compute_max_safe_forward(grid_data, yaw_deg=0.0, max_probe_m=2.50)

    plan: dict = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "HOLD",
        "mode": mode,
        "milestone1_gate": "PASS" if milestone1_passed else "FAIL",
        "milestone1_details": milestone1_details or {},
        "allow_unvalidated": bool(allow_unvalidated),
        "goal_xy_m": [round(float(goal_x), 3), round(float(goal_y), 3)] if mode == "goal" else None,
        "max_step_m": round(float(max_step_m), 3),
        "primitive": None,
        "attempted_primitive": None,
        "min_clearance_m": None,
        "max_safe_straight_forward_m": max_straight_m,
        "nearest_blocking_obstacle": None,
        "rear_swing_warning": False,
        "warnings": [],
        "hold_reason": None,
        "grid_stats": grid_data["stats"],
        "floor_plane": grid_data["floor_info"],
    }

    if not milestone1_passed and not allow_unvalidated:
        reason = (milestone1_details or {}).get("reason", "Milestone 1 gate did not pass")
        plan["hold_reason"] = f"Pre-plan gate HOLD: {reason} (use --allow-unvalidated only for offline testing)."
        return plan

    if not milestone1_passed and allow_unvalidated:
        plan["warnings"].append(
            "UNVALIDATED_OVERRIDE: --allow-unvalidated was set; Milestone 1 gate did NOT pass. Do NOT execute on hardware."
        )

    if mode == "max-forward":
        # Search conservative yaw angles, preferring straight ahead (0 deg) unless angled offers meaningfully more room
        candidate_yaws = [0.0, 5.0, -5.0, 10.0, -10.0, 15.0, -15.0, 20.0, -20.0, 25.0, -25.0, 30.0, -30.0, 35.0, -35.0]
        best_choice: tuple[float, float, dict] | None = None
        straight_ev: dict | None = None

        for y_deg in candidate_yaws:
            safe_d, _ = compute_max_safe_forward(grid_data, yaw_deg=y_deg, max_probe_m=max_step_m)
            if safe_d >= MIN_USEFUL_STEP_M:
                ev = evaluate_primitive(grid_data, yaw_deg=y_deg, forward_m=safe_d, max_step_m=max_step_m)
                if ev["feasible"]:
                    if y_deg == 0.0:
                        straight_ev = ev
                    if best_choice is None or safe_d > best_choice[0] + 0.05:
                        best_choice = (safe_d, y_deg, ev)

        # Prefer straight-ahead if within 0.05 m of the best angled step
        if straight_ev is not None and best_choice is not None:
            if straight_ev["forward_m"] >= best_choice[0] - 0.05:
                best_choice = (straight_ev["forward_m"], 0.0, straight_ev)

        if best_choice is None:
            plan["hold_reason"] = (
                f"No safe forward primitive >= {MIN_USEFUL_STEP_M:.2f} m found within +/-{MAX_YAW_DEG:.0f} deg "
                f"(max_safe_straight_forward_m={max_straight_m:.2f} m)."
            )
            if straight_fail and straight_fail.get("blocking_obstacle"):
                plan["nearest_blocking_obstacle"] = straight_fail["blocking_obstacle"]
            return plan

        chosen_d, chosen_yaw, chosen_ev = best_choice
        chosen_rad = math.radians(chosen_yaw)
        plan["status"] = "PLAN_READY"
        plan["goal_xy_m"] = [round(chosen_d * math.cos(chosen_rad), 3), round(chosen_d * math.sin(chosen_rad), 3)]
        plan["primitive"] = {"yaw_deg": chosen_ev["yaw_deg"], "forward_m": chosen_ev["forward_m"]}
        plan["min_clearance_m"] = chosen_ev["min_clearance_m"]
        plan["rear_swing_warning"] = bool(chosen_ev["rear_swing_warning"])
        _append_operational_warnings(plan, chosen_ev)
        return plan

    # mode == "goal"
    if goal_x <= 0.0:
        plan["hold_reason"] = (
            f"Goal (x={goal_x:.2f} m, y={goal_y:+.2f} m) is behind or at the robot (X <= 0). "
            f"Rear space is UNKNOWN; blind reverse and 180-deg turnarounds are forbidden "
            f"(max_safe_straight_forward_m={max_straight_m:.2f} m)."
        )
        return plan

    dist_to_goal = math.hypot(goal_x, goal_y)
    yaw_deg = math.degrees(math.atan2(goal_y, goal_x))
    plan["attempted_primitive"] = {
        "yaw_deg": round(yaw_deg, 2),
        "forward_m": round(dist_to_goal, 3),
    }

    if abs(yaw_deg) > MAX_YAW_DEG + 1e-6:
        plan["hold_reason"] = (
            f"Goal (x={goal_x:.2f} m, y={goal_y:+.2f} m) requires yaw {yaw_deg:+.1f} deg, exceeding "
            f"conservative +/-{MAX_YAW_DEG:.0f} deg turn-in-place limit "
            f"(max_safe_straight_forward_m={max_straight_m:.2f} m)."
        )
        return plan

    # Evaluate the full requested path to the goal first (so goals blocked beyond max_step_m still report the obstacle!)
    ev_full = evaluate_primitive(grid_data, yaw_deg=yaw_deg, forward_m=dist_to_goal, max_step_m=max(dist_to_goal, max_step_m))
    if not ev_full["feasible"]:
        plan["min_clearance_m"] = ev_full["min_clearance_m"]
        plan["nearest_blocking_obstacle"] = ev_full.get("blocking_obstacle")
        plan["hold_reason"] = (
            f"{ev_full['hold_reason']} Max safe straight forward: {max_straight_m:.2f} m."
        )
        return plan

    # Path to goal is completely clear; enforce conservative single-step cap
    if dist_to_goal > max_step_m + 1e-6:
        ev_step = evaluate_primitive(grid_data, yaw_deg=yaw_deg, forward_m=max_step_m, max_step_m=max_step_m)
        plan["status"] = "PLAN_READY"
        plan["primitive"] = {"yaw_deg": ev_step["yaw_deg"], "forward_m": ev_step["forward_m"]}
        plan["min_clearance_m"] = ev_step["min_clearance_m"]
        plan["rear_swing_warning"] = bool(ev_step["rear_swing_warning"])
        plan["warnings"].append(
            f"STEP_CAPPED: Goal distance ({dist_to_goal:.2f} m) exceeds single-step cap ({max_step_m:.2f} m); "
            f"emitting first conservative sub-step of {max_step_m:.2f} m. Re-scan before advancing further."
        )
        _append_operational_warnings(plan, ev_step)
        return plan

    plan["status"] = "PLAN_READY"
    plan["primitive"] = {"yaw_deg": ev_full["yaw_deg"], "forward_m": ev_full["forward_m"]}
    plan["min_clearance_m"] = ev_full["min_clearance_m"]
    plan["rear_swing_warning"] = bool(ev_full["rear_swing_warning"])
    _append_operational_warnings(plan, ev_full)
    return plan


def _append_operational_warnings(plan: dict, ev: dict) -> None:
    if ev.get("uses_nose_blind_zone"):
        plan["warnings"].append(
            "NOSE_BLIND_ZONE_CHECK_REQUIRED: Path traverses RAY_CLEARED cells inside the 0..0.45 m "
            "vertical-FOV blind zone under the ~13-deg tilted camera. Operator MUST visually confirm "
            "the floor directly in front of the nose (0..0.45 m) is clear of low cables/objects before moving."
        )
    if ev.get("rear_swing_warning"):
        plan["warnings"].append(
            f"REAR_SWING_WARNING: Turn-in-place ({ev['yaw_deg']:+.1f} deg) exceeds +/-{REAR_SWING_WARN_DEG:.0f} deg; "
            "rear/lateral clearance is UNKNOWN from a forward camera scan. Operator MUST verify rear/lateral body "
            "swing clearance before executing."
        )


def render_plan_overlay(grid_data: dict, plan: dict, out_png: Path) -> None:
    """Render bird's-eye top-down plan overlay (X up = forward, Y left = left)."""
    grid = grid_data["grid"]
    max_height_grid = grid_data["max_height_grid"]
    hfov_deg = grid_data["hfov_deg"]
    nx, ny = grid_data["nx"], grid_data["ny"]
    res = grid_data["res"]

    scale = 4  # 4 px per 2 cm cell -> 200 px/m (760 x 720)
    H_img = nx * scale
    W_img = ny * scale
    banner_h = 84
    canvas = np.full((H_img + banner_h, W_img, 3), (28, 30, 34), dtype=np.uint8)
    map_view = canvas[banner_h:, :]

    def world_to_px(x_m: float, y_m: float) -> tuple[int, int]:
        col = int(round((GRID_Y_MAX - y_m) / res * scale))
        row = int(round((GRID_X_MAX - x_m) / res * scale))
        return col, row

    g_disp = grid[::-1, ::-1]
    h_disp = max_height_grid[::-1, ::-1]
    g_big = cv2.resize(g_disp, (W_img, H_img), interpolation=cv2.INTER_NEAREST)

    # State colors (BGR)
    map_view[g_big == STATE_UNKNOWN] = (28, 30, 34)          # dark gray = UNKNOWN
    map_view[g_big == STATE_RAY_CLEARED] = (76, 72, 46)      # muted blue-teal = RAY_CLEARED
    map_view[g_big == STATE_OBSERVED_FLOOR] = (52, 92, 62)   # muted green = OBSERVED_FLOOR
    map_view[g_big == STATE_INFLATED_KEEP_OUT] = (45, 50, 115)  # dark red = INFLATED_KEEP_OUT

    occ_rows, occ_cols = np.where(g_disp == STATE_OCCUPIED)
    for r, c in zip(occ_rows, occ_cols):
        hz = float(h_disp[r, c]) if not np.isnan(h_disp[r, c]) else 0.2
        if hz < 0.25:
            color = (255, 220, 60)   # cyan: low (<25 cm)
        elif hz < 0.60:
            color = (40, 165, 255)   # orange: mid (25-60 cm)
        else:
            color = (70, 70, 255)    # red: tall (>60 cm)
        cv2.rectangle(map_view, (c * scale, r * scale), ((c + 1) * scale - 1, (r + 1) * scale - 1), color, -1)

    # Metric grid lines (0.5 m)
    for xm in np.arange(-0.5, 3.01, 0.5):
        _, r = world_to_px(float(xm), 0.0)
        if 0 <= r < H_img:
            cv2.line(map_view, (0, r), (W_img - 1, r), (55, 58, 64), 1)
            cv2.putText(map_view, f"{xm:+.1f}m", (8, max(16, r - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (165, 170, 180), 1, cv2.LINE_AA)
    for ym in np.arange(-1.5, 1.51, 0.5):
        c, _ = world_to_px(0.0, float(ym))
        if 0 <= c < W_img:
            cv2.line(map_view, (c, 0), (c, H_img - 1), (55, 58, 64), 1)

    cam_px = world_to_px(0.0, 0.0)
    for rad_m in (0.5, 1.0, 1.5, 2.0, 2.5):
        rad_px = int(round(rad_m / res * scale))
        cv2.circle(map_view, cam_px, rad_px, (75, 82, 92), 1, cv2.LINE_AA)

    # Nose blind-zone arc (0.45 m)
    blind_px = int(round(NOSE_BLIND_ZONE_M / res * scale))
    cv2.ellipse(
        map_view, cam_px, (blind_px, blind_px),
        0, -90 - hfov_deg / 2.0, -90 + hfov_deg / 2.0,
        (160, 200, 120), 1, cv2.LINE_AA,
    )

    # Camera HFOV wedge
    half_fov = math.radians(hfov_deg / 2.0)
    for sign in (-1.0, 1.0):
        end_x = 3.0 * math.cos(half_fov)
        end_y = sign * 3.0 * math.sin(half_fov)
        cv2.line(map_view, cam_px, world_to_px(end_x, end_y), (120, 180, 220), 1, cv2.LINE_AA)

    # Draw candidate / chosen swept-volume corridor
    is_ready = plan["status"] == "PLAN_READY"
    prim = plan["primitive"] if is_ready else plan.get("attempted_primitive")
    if prim is not None:
        yaw_rad = math.radians(float(prim["yaw_deg"]))
        fwd_m = float(prim["forward_m"])
        c0 = np.array([ROBOT_CENTER_X_M, 0.0], dtype=np.float64)
        u = np.array([math.cos(yaw_rad), math.sin(yaw_rad)], dtype=np.float64)
        c1 = c0 + fwd_m * u

        # Swept corridor polygon (start & end body boxes)
        start_corners = _robot_corners_world(c0, yaw_rad, margin=0.0)
        end_corners = _robot_corners_world(c1, yaw_rad, margin=0.0)
        end_margin_corners = _robot_corners_world(c1, yaw_rad, margin=CLEARANCE_MARGIN_M)

        pts_end = np.array([world_to_px(p[0], p[1]) for p in end_corners], dtype=np.int32)
        pts_end_m = np.array([world_to_px(p[0], p[1]) for p in end_margin_corners], dtype=np.int32)
        hull_pts = np.vstack([start_corners, end_corners])
        hull_px = cv2.convexHull(np.array([world_to_px(p[0], p[1]) for p in hull_pts], dtype=np.int32))

        if is_ready:
            overlay = map_view.copy()
            cv2.fillPoly(overlay, [hull_px], (70, 220, 110))
            cv2.addWeighted(overlay, 0.25, map_view, 0.75, 0, map_view)
            cv2.polylines(map_view, [hull_px], True, (80, 255, 130), 2, cv2.LINE_AA)
            cv2.polylines(map_view, [pts_end], True, (180, 255, 190), 2, cv2.LINE_AA)
            cv2.polylines(map_view, [pts_end_m], True, (120, 220, 150), 1, cv2.LINE_AA)
            p_start = world_to_px(NOSE_AHEAD_OF_CAM_M * math.cos(yaw_rad) + ROBOT_CENTER_X_M + 0.30 * math.cos(yaw_rad),
                                  (ROBOT_LENGTH_M / 2.0) * math.sin(yaw_rad))
            p_end = world_to_px(float((c1 + (ROBOT_LENGTH_M / 2.0) * u)[0]), float((c1 + (ROBOT_LENGTH_M / 2.0) * u)[1]))
            cv2.arrowedLine(map_view, p_start, p_end, (80, 255, 130), 2, cv2.LINE_AA, tipLength=0.18)
        else:
            # Red dashed outline for blocked/HOLD candidate
            _draw_dashed_poly(map_view, hull_px.reshape(-1, 2), (70, 80, 255), thickness=2, dash_len=10)
            _draw_dashed_poly(map_view, pts_end, (90, 100, 255), thickness=1, dash_len=8)
            p0 = cam_px
            p1 = world_to_px(float(fwd_m * math.cos(yaw_rad)), float(fwd_m * math.sin(yaw_rad)))
            _draw_dashed_line(map_view, p0, p1, (70, 80, 255), thickness=2, dash_len=10)

    # Draw goal marker
    if plan.get("goal_xy_m") is not None:
        gx, gy = plan["goal_xy_m"]
        gpx = world_to_px(gx, gy)
        g_col = (80, 255, 140) if is_ready else (80, 90, 255)
        cv2.drawMarker(map_view, gpx, g_col, cv2.MARKER_TILTED_CROSS, 16, 2, cv2.LINE_AA)
        cv2.putText(map_view, f"GOAL ({gx:.2f}, {gy:+.2f})", (gpx[0] + 10, gpx[1] - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, g_col, 1, cv2.LINE_AA)

    # Draw nearest blocking obstacle marker if HOLD
    blk = plan.get("nearest_blocking_obstacle")
    if not is_ready and blk is not None:
        bpx = world_to_px(blk["x_m"], blk["y_m"])
        cv2.circle(map_view, bpx, 9, (0, 230, 255), 2, cv2.LINE_AA)
        cv2.putText(map_view, f"BLOCK ({blk['x_m']:.2f},{blk['y_m']:+.2f})", (bpx[0] + 11, bpx[1] + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 230, 255), 1, cv2.LINE_AA)

    # Draw current robot footprint at pose_00
    rb_tl = world_to_px(NOSE_AHEAD_OF_CAM_M, ROBOT_WIDTH_M / 2.0)
    rb_br = world_to_px(NOSE_AHEAD_OF_CAM_M - ROBOT_LENGTH_M, -ROBOT_WIDTH_M / 2.0)
    cv2.rectangle(map_view, rb_tl, rb_br, (240, 240, 240), 2)
    mg_tl = world_to_px(NOSE_AHEAD_OF_CAM_M + CLEARANCE_MARGIN_M, INFLATION_RADIUS_M)
    mg_br = world_to_px(NOSE_AHEAD_OF_CAM_M - ROBOT_LENGTH_M - CLEARANCE_MARGIN_M, -INFLATION_RADIUS_M)
    cv2.rectangle(map_view, mg_tl, mg_br, (160, 210, 255), 1)
    cv2.circle(map_view, cam_px, 5, (0, 255, 255), -1)
    cv2.putText(map_view, "D1", (cam_px[0] - 12, cam_px[1] + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(map_view, "REAR BLIND (UNKNOWN)", (cam_px[0] - 95, H_img - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (150, 155, 165), 1, cv2.LINE_AA)

    # Top status banner
    banner_bg = (28, 72, 38) if is_ready else (32, 28, 95)
    cv2.rectangle(canvas, (0, 0), (W_img, banner_h), banner_bg, -1)
    status_str = plan["status"]
    if is_ready and plan["primitive"] is not None:
        p = plan["primitive"]
        clr_txt = f"{plan['min_clearance_m']:.2f} m" if plan["min_clearance_m"] is not None else "n/a"
        line1 = f"D1 CAMERA PLANNER: {status_str}  |  yaw={p['yaw_deg']:+.1f} deg, fwd={p['forward_m']:.2f} m  |  min_clr={clr_txt}"
    else:
        line1 = f"D1 CAMERA PLANNER: {status_str}  |  max_safe_straight={plan['max_safe_straight_forward_m']:.2f} m  |  M1={plan['milestone1_gate']}"

    cv2.putText(canvas, line1, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (245, 250, 255), 1, cv2.LINE_AA)

    detail_line = (plan["hold_reason"] or "Warnings: " + str(len(plan["warnings"])))
    if len(detail_line) > 108:
        detail_line = detail_line[:105] + "..."
    cv2.putText(canvas, detail_line, (12, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (220, 230, 240), 1, cv2.LINE_AA)
    cv2.putText(
        canvas,
        "Green: Floor  BlueTeal: RayCleared  DarkRed: +33cm KeepOut  Cyan/Orange/Red: Obstacles  Gray: UNKNOWN",
        (12, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (185, 195, 205), 1, cv2.LINE_AA,
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), canvas)


def _draw_dashed_line(
    img: np.ndarray, p1: tuple[int, int], p2: tuple[int, int],
    color: tuple[int, int, int], thickness: int = 2, dash_len: int = 10,
) -> None:
    dist = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
    if dist < 1.0:
        return
    steps = max(1, int(dist // dash_len))
    for i in range(0, steps, 2):
        t0 = i / steps
        t1 = min(1.0, (i + 1) / steps)
        a = (int(round(p1[0] + t0 * (p2[0] - p1[0]))), int(round(p1[1] + t0 * (p2[1] - p1[1]))))
        b = (int(round(p1[0] + t1 * (p2[0] - p1[0]))), int(round(p1[1] + t1 * (p2[1] - p1[1]))))
        cv2.line(img, a, b, color, thickness, cv2.LINE_AA)


def _draw_dashed_poly(
    img: np.ndarray, pts: np.ndarray,
    color: tuple[int, int, int], thickness: int = 2, dash_len: int = 10,
) -> None:
    n = len(pts)
    for i in range(n):
        p1 = (int(pts[i][0]), int(pts[i][1]))
        p2 = (int(pts[(i + 1) % n][0]), int(pts[(i + 1) % n][1]))
        _draw_dashed_line(img, p1, p2, color, thickness=thickness, dash_len=dash_len)


def run_planner(
    project_dir: Path,
    mode: str = "goal",
    goal_x: float = 0.50,
    goal_y: float = 0.0,
    max_step_m: float = DEFAULT_MAX_STEP_M,
    allow_unvalidated: bool = False,
    ply_path: Path | None = None,
) -> dict:
    dense_dir = project_dir / "dense"
    dense_dir.mkdir(parents=True, exist_ok=True)
    out_json = dense_dir / "plan.json"
    out_png = dense_dir / "plan_overlay.png"

    m1_passed, m1_details = check_milestone1_gate(project_dir)
    if ply_path is None:
        ply_path = dense_dir / "scene_dense.ply"

    if not ply_path.is_file():
        plan = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "status": "HOLD",
            "mode": mode,
            "milestone1_gate": "PASS" if m1_passed else "FAIL",
            "milestone1_details": m1_details,
            "goal_xy_m": [round(float(goal_x), 3), round(float(goal_y), 3)] if mode == "goal" else None,
            "primitive": None,
            "min_clearance_m": None,
            "max_safe_straight_forward_m": 0.0,
            "warnings": [],
            "hold_reason": f"Dense point cloud not found: {ply_path}",
            "outputs": {"plan_json": str(out_json), "plan_overlay_png": None},
        }
        out_json.write_text(json.dumps(plan, indent=2) + "\n")
        return plan

    pts_raw = load_ply_xyz(ply_path)
    grid_data = build_planner_grid(pts_raw, hfov_deg=float(m1_details.get("hfov_deg", 112.0)))

    plan = plan_motion(
        grid_data=grid_data,
        mode=mode,
        goal_x=goal_x,
        goal_y=goal_y,
        max_step_m=max_step_m,
        milestone1_passed=m1_passed,
        milestone1_details=m1_details,
        allow_unvalidated=allow_unvalidated,
    )
    plan["source_ply"] = str(ply_path)
    plan["outputs"] = {
        "plan_json": str(out_json),
        "plan_overlay_png": str(out_png),
    }

    render_plan_overlay(grid_data, plan, out_png)
    out_json.write_text(json.dumps(plan, indent=2) + "\n")
    return plan


def _make_synthetic_floor(x_lo: float = 0.45, x_hi: float = 2.60, y_lo: float = -1.60, y_hi: float = 1.60, z_floor: float = -0.20) -> np.ndarray:
    xs = np.arange(x_lo, x_hi, 0.025)
    ys = np.arange(y_lo, y_hi, 0.025)
    xx, yy = np.meshgrid(xs, ys)
    zz = np.full_like(xx, z_floor)
    return np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])


def _make_synthetic_box(x_lo: float, x_hi: float, y_lo: float, y_hi: float, z_lo: float, z_hi: float, step: float = 0.015) -> np.ndarray:
    xs = np.arange(x_lo, x_hi + 1e-6, step)
    ys = np.arange(y_lo, y_hi + 1e-6, step)
    zs = np.arange(z_lo, z_hi + 1e-6, step)
    xx, yy, zz = np.meshgrid(xs, ys, zs)
    return np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])


def run_self_test() -> int:
    """Self-test covering blocked scene (HOLD), open corridor (PLAN_READY), rear-swing warning, and M1 gate refusal."""
    print("Running d1_camera_planner self-test...")

    floor = _make_synthetic_floor()

    # 1. Blocked synthetic scene: box directly ahead at x = 0.70..0.90, y = -0.35..0.35, h = 0.05..0.45 m
    block_box = _make_synthetic_box(0.70, 0.85, -0.35, 0.35, -0.15, 0.25)
    pts_blocked = np.vstack([floor, block_box])
    grid_blocked = build_planner_grid(pts_blocked, hfov_deg=112.0)

    plan_blk = plan_motion(grid_blocked, mode="goal", goal_x=1.20, goal_y=0.0, milestone1_passed=True)
    assert plan_blk["status"] == "HOLD", f"Expected HOLD on blocked scene, got {plan_blk['status']}"
    assert plan_blk["primitive"] is None, "Expected primitive=None on HOLD"
    assert plan_blk["hold_reason"], "Expected non-empty hold_reason on HOLD"
    assert plan_blk["nearest_blocking_obstacle"] is not None, "Expected nearest_blocking_obstacle on HOLD"
    assert 0.25 <= plan_blk["max_safe_straight_forward_m"] <= 0.40, (
        f"Expected max_safe_straight_forward_m around 0.30 m, got {plan_blk['max_safe_straight_forward_m']}"
    )
    print(
        f"  [PASS] Blocked scene -> HOLD (max_safe_straight={plan_blk['max_safe_straight_forward_m']:.2f} m, "
        f"reason={plan_blk['hold_reason']})"
    )

    # 2. Open synthetic corridor: wide side walls at |Y| = 0.90..1.05 m, completely clear center
    left_wall = _make_synthetic_box(0.50, 2.20, 0.90, 1.00, -0.15, 0.30, step=0.02)
    right_wall = _make_synthetic_box(0.50, 2.20, -1.00, -0.90, -0.15, 0.30, step=0.02)
    pts_open = np.vstack([floor, left_wall, right_wall])
    grid_open = build_planner_grid(pts_open, hfov_deg=112.0)

    plan_open = plan_motion(grid_open, mode="goal", goal_x=0.45, goal_y=0.0, milestone1_passed=True)
    assert plan_open["status"] == "PLAN_READY", f"Expected PLAN_READY on open corridor, got {plan_open}"
    assert plan_open["primitive"] == {"yaw_deg": 0.0, "forward_m": 0.45}, f"Unexpected primitive: {plan_open['primitive']}"
    assert plan_open["min_clearance_m"] is not None and plan_open["min_clearance_m"] >= 0.60, (
        f"Expected >= 0.60 m clearance in open corridor, got {plan_open['min_clearance_m']}"
    )
    assert any("NOSE_BLIND_ZONE" in w for w in plan_open["warnings"]), "Expected nose blind-zone warning"
    assert not plan_open["rear_swing_warning"], "Did not expect rear_swing_warning for yaw=0"
    print(
        f"  [PASS] Open corridor straight -> PLAN_READY (primitive={plan_open['primitive']}, "
        f"min_clearance={plan_open['min_clearance_m']:.2f} m)"
    )

    # 3. Open corridor angled step (~14 deg) -> PLAN_READY + rear_swing_warning
    plan_ang = plan_motion(grid_open, mode="goal", goal_x=0.40, goal_y=0.10, milestone1_passed=True)
    assert plan_ang["status"] == "PLAN_READY", f"Expected PLAN_READY on open angled goal, got {plan_ang}"
    assert plan_ang["rear_swing_warning"] is True, "Expected rear_swing_warning for ~14 deg yaw"
    assert any("REAR_SWING_WARNING" in w for w in plan_ang["warnings"]), "Expected REAR_SWING_WARNING in warnings"
    print(
        f"  [PASS] Open corridor angled -> PLAN_READY (primitive={plan_ang['primitive']}, rear_swing_warning=True)"
    )

    # 4. Blind reverse / rear goal -> HOLD
    plan_rev = plan_motion(grid_open, mode="goal", goal_x=-0.30, goal_y=0.0, milestone1_passed=True)
    assert plan_rev["status"] == "HOLD", "Expected HOLD for rear goal X < 0"
    print("  [PASS] Rear goal (X < 0) -> HOLD")

    # 5. Milestone 1 gate FAIL -> HOLD unless --allow-unvalidated
    plan_gate_fail = plan_motion(
        grid_open, mode="goal", goal_x=0.40, goal_y=0.0,
        milestone1_passed=False, milestone1_details={"reason": "synthetic gate fail"},
        allow_unvalidated=False,
    )
    assert plan_gate_fail["status"] == "HOLD", "Expected HOLD when Milestone 1 gate fails"
    print("  [PASS] Milestone 1 FAIL gate -> HOLD")

    # 6. Verify overlay rendering produces valid PNG
    with tempfile.TemporaryDirectory() as tmp:
        out_png = Path(tmp) / "test_overlay.png"
        render_plan_overlay(grid_open, plan_open, out_png)
        assert out_png.is_file() and out_png.stat().st_size > 5000, "Overlay PNG missing or empty"
    print("  [PASS] Overlay PNG rendering verified")

    print("ALL SELF-TESTS PASSED.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project_dir", nargs="?", type=Path, help="Sweep directory containing quality_report.json and dense/scene_dense.ply")
    parser.add_argument("--mode", choices=("goal", "max-forward"), default="goal", help="Planning mode (default: goal)")
    parser.add_argument("--goal-x", type=float, default=0.50, help="Goal X forward in meters (default: 0.50)")
    parser.add_argument("--goal-y", type=float, default=0.0, help="Goal Y left in meters (default: 0.0)")
    parser.add_argument("--max-step-m", type=float, default=DEFAULT_MAX_STEP_M, help="Max conservative forward step in meters (default: 0.50)")
    parser.add_argument("--allow-unvalidated", action="store_true", help="Allow planning even if Milestone 1 gate failed (offline testing only)")
    parser.add_argument("--ply", type=Path, default=None, help="Optional explicit dense PLY path")
    parser.add_argument("--self-test", action="store_true", help="Run built-in synthetic blocked/open corridor self-tests and exit")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    if args.project_dir is None:
        parser.error("project_dir is required unless --self-test is specified")

    plan = run_planner(
        project_dir=args.project_dir,
        mode=args.mode,
        goal_x=args.goal_x,
        goal_y=args.goal_y,
        max_step_m=args.max_step_m,
        allow_unvalidated=args.allow_unvalidated,
        ply_path=args.ply,
    )
    print(json.dumps(plan, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
