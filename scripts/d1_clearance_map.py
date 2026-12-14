#!/Users/francis/Robotics/Mobile-robotics/Agibot-d1-ultra-w/.venv/bin/python
"""Camera-only 2D bird's-eye clearance & obstacle map from Stage 3 metric dense point cloud.

Strictly separates:
  - OBSERVED_FLOOR (reconstructed ground points within camera FOV)
  - OCCUPIED (reconstructed obstacles 0.04..0.85 m above floor, projecting upper chair seats
    down to the floor so thin missing chair legs underneath are never treated as passable)
  - INFLATED_KEEP_OUT (occupied dilated by robot half-width + 0.12 m clearance margin)
  - UNKNOWN (outside camera FOV, occluded behind obstacles, or unobserved cells — NEVER free)

Does NOT use lidar, IMU, or wheel odometry. Does NOT touch robot drive controllers.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import struct

import cv2
import numpy as np


# Conservative AgiBot D1 Ultra-W wheeled body envelope (meters)
ROBOT_LENGTH_M = 0.72
ROBOT_WIDTH_M = 0.42
CLEARANCE_MARGIN_M = 0.12
CAMERA_FORWARD_OFFSET_M = 0.30  # camera near front nose; robot body extends ~0.65 m behind camera


def load_ply_xyz(ply_path: Path) -> np.ndarray:
    """Binary/ASCII PLY loader supporting variable-length list properties (e.g. OpenMVS view_indices)."""
    with ply_path.open("rb") as f:
        header_lines: list[str] = []
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"Truncated PLY header in {ply_path}")
            decoded = line.decode("ascii", errors="strict").strip()
            header_lines.append(decoded)
            if decoded == "end_header":
                break

        fmt = None
        n_verts = 0
        in_vertex = False
        props: list[tuple] = []
        for line in header_lines:
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "format":
                fmt = parts[1]
            elif parts[0] == "element":
                in_vertex = parts[1] == "vertex"
                if in_vertex:
                    n_verts = int(parts[2])
            elif parts[0] == "property" and in_vertex:
                if parts[1] == "list":
                    props.append(("list", parts[2], parts[3], parts[4]))
                else:
                    props.append(("scalar", parts[1], parts[2]))

        type_map = {
            "char": ("i1", "b", 1), "int8": ("i1", "b", 1),
            "uchar": ("u1", "B", 1), "uint8": ("u1", "B", 1),
            "short": ("i2", "h", 2), "int16": ("i2", "h", 2),
            "ushort": ("u2", "H", 2), "uint16": ("u2", "H", 2),
            "int": ("i4", "i", 4), "int32": ("i4", "i", 4),
            "uint": ("u4", "I", 4), "uint32": ("u4", "I", 4),
            "float": ("f4", "f", 4), "float32": ("f4", "f", 4),
            "double": ("f8", "d", 8), "float64": ("f8", "d", 8),
        }
        has_lists = any(p[0] == "list" for p in props)
        if fmt == "binary_little_endian":
            if not has_lists:
                dt = np.dtype([(p[2], "<" + type_map[p[1]][0]) for p in props])
                raw = np.frombuffer(f.read(n_verts * dt.itemsize), dtype=dt, count=n_verts)
                return np.column_stack([raw["x"], raw["y"], raw["z"]]).astype(np.float64)
            # Variable-length binary records (e.g. OpenMVS scene_dense.ply with trailing view_indices/weights)
            buf = memoryview(f.read())
            off = 0
            pts = np.empty((n_verts, 3), dtype=np.float64)
            # Group leading contiguous scalars into one struct.unpack_from for speed
            lead_scalars: list[tuple[str, str]] = []
            tail_props: list[tuple] = []
            for p in props:
                if not tail_props and p[0] == "scalar":
                    lead_scalars.append((p[1], p[2]))
                else:
                    tail_props.append(p)
            lead_fmt = "<" + "".join(type_map[t][1] for t, _ in lead_scalars)
            lead_struct = struct.Struct(lead_fmt)
            lead_size = lead_struct.size
            names = [n for _, n in lead_scalars]
            ix, iy, iz = names.index("x"), names.index("y"), names.index("z")
            tail_spec = []
            for p in tail_props:
                if p[0] == "list":
                    _, cnt_t, val_t, _ = p
                    tail_spec.append(("list", struct.Struct("<" + type_map[cnt_t][1]), type_map[val_t][2]))
                else:
                    tail_spec.append(("scalar", type_map[p[1]][2]))
            for i in range(n_verts):
                vals = lead_struct.unpack_from(buf, off)
                pts[i, 0] = vals[ix]
                pts[i, 1] = vals[iy]
                pts[i, 2] = vals[iz]
                off += lead_size
                for item in tail_spec:
                    if item[0] == "list":
                        cnt = item[1].unpack_from(buf, off)[0]
                        off += item[1].size + cnt * item[2]
                    else:
                        off += item[1]
            return pts
        if fmt == "ascii":
            names = [p[2] for p in props if p[0] == "scalar"]
            ix, iy, iz = names.index("x"), names.index("y"), names.index("z")
            pts = np.empty((n_verts, 3), dtype=np.float64)
            for i in range(n_verts):
                vals = f.readline().decode("ascii").split()
                pts[i] = (float(vals[ix]), float(vals[iy]), float(vals[iz]))
            return pts
        raise ValueError(f"Unsupported PLY format {fmt!r}")


def fit_floor_plane_ransac(
    pts: np.ndarray,
    z_band_max: float = -0.10,
    x_min: float = 0.35,
    x_max: float = 2.80,
    inlier_thresh_m: float = 0.025,
    iters: int = 800,
) -> tuple[np.ndarray, float, dict]:
    """Fit ground plane n·p + d = 0 (with n pointing +Z up, ||n||=1) via RANSAC on low points."""
    mask = (pts[:, 0] >= x_min) & (pts[:, 0] <= x_max) & (pts[:, 2] <= z_band_max) & (pts[:, 2] >= -0.75)
    cand = pts[mask]
    if len(cand) < 50:
        # Fallback: lowest 10% Z percentile assuming level camera
        z_floor = float(np.percentile(pts[(pts[:, 0] >= 0.35) & (pts[:, 0] <= 2.5), 2], 5))
        return np.array([0.0, 0.0, 1.0]), -z_floor, {
            "method": "percentile_fallback",
            "inliers": 0,
            "tilt_deg": 0.0,
            "floor_z_at_origin_m": round(z_floor, 4),
        }

    # Restrict RANSAC sampling to the bottom 35% of low candidates so chair/box undersides don't dominate
    z_cut = float(np.percentile(cand[:, 2], 35))
    seed_pts = cand[cand[:, 2] <= z_cut + 0.05]
    if len(seed_pts) < 30:
        seed_pts = cand

    rng = np.random.default_rng(42)
    best_inliers = 0
    best_n = np.array([0.0, 0.0, 1.0])
    best_d = -float(np.median(seed_pts[:, 2]))

    for _ in range(iters):
        idx = rng.choice(len(seed_pts), size=3, replace=False)
        p0, p1, p2 = seed_pts[idx]
        n = np.cross(p1 - p0, p2 - p0)
        norm = float(np.linalg.norm(n))
        if norm < 1e-6:
            continue
        n /= norm
        if n[2] < 0:
            n = -n
        # Reject steep planes (> 15 deg from horizontal)
        if n[2] < math.cos(math.radians(15.0)):
            continue
        d = -float(np.dot(n, p0))
        dist = np.abs(cand @ n + d)
        inliers = int(np.sum(dist <= inlier_thresh_m))
        if inliers > best_inliers:
            best_inliers = inliers
            best_n = n
            best_d = d

    # Refine on all inliers via SVD
    dist = np.abs(cand @ best_n + best_d)
    inl = cand[dist <= inlier_thresh_m]
    if len(inl) >= 20:
        centroid = inl.mean(axis=0)
        _, _, vt = np.linalg.svd(inl - centroid, full_matrices=False)
        n_ref = vt[-1]
        if n_ref[2] < 0:
            n_ref = -n_ref
        if n_ref[2] >= math.cos(math.radians(15.0)):
            best_n = n_ref / np.linalg.norm(n_ref)
            best_d = -float(np.dot(best_n, centroid))
            best_inliers = int(np.sum(np.abs(cand @ best_n + best_d) <= inlier_thresh_m))

    tilt_deg = math.degrees(math.acos(float(np.clip(best_n[2], -1.0, 1.0))))
    z_at_origin = -best_d / best_n[2]
    return best_n, best_d, {
        "method": "ransac_svd",
        "inliers": best_inliers,
        "candidate_low_pts": int(len(cand)),
        "normal_xyz": [round(float(v), 5) for v in best_n],
        "tilt_deg": round(tilt_deg, 2),
        "floor_z_at_origin_m": round(float(z_at_origin), 4),
    }


def voxel_density_filter(pts: np.ndarray, voxel_m: float = 0.04, min_pts: int = 4) -> np.ndarray:
    """Keep only points in 3D voxels with >= min_pts support (removes isolated MVS floating speckles)."""
    if len(pts) == 0:
        return pts
    keys = np.floor(pts / voxel_m).astype(np.int64)
    # Pack 3 int64 coords into structured array for fast np.unique
    keys_view = np.ascontiguousarray(keys).view([("x", np.int64), ("y", np.int64), ("z", np.int64)]).ravel()
    _, inv, counts = np.unique(keys_view, return_inverse=True, return_counts=True)
    return pts[counts[inv] >= min_pts]


def build_clearance_map(project_dir: Path, ply_path: Path | None = None) -> dict:
    dense_dir = project_dir / "dense"
    if ply_path is None:
        ply_path = dense_dir / "scene_dense.ply"
    if not ply_path.is_file():
        raise FileNotFoundError(f"Dense PLY not found: {ply_path}")

    calib_path = project_dir / "quality_report.json"
    hfov_deg = 112.0
    if calib_path.is_file():
        try:
            qr = json.loads(calib_path.read_text())
            w = float(qr.get("calibration", {}).get("image_width", 1920))
            fx = float(qr.get("calibration", {}).get("fx", 790.0))
            hfov_deg = math.degrees(2.0 * math.atan(w / (2.0 * fx)))
        except Exception:
            pass

    pts_raw = load_ply_xyz(ply_path)
    # Keep finite points in plausible room volume around the robot
    finite = np.all(np.isfinite(pts_raw), axis=1)
    pts = pts_raw[finite]
    n_plane, d_plane, floor_info = fit_floor_plane_ransac(pts)

    # Rotate points slightly so the fitted floor plane is exact Z=0, preserving +X forward / +Y left
    # Construct orthonormal basis: z_hat = n_plane, x_hat = proj([1,0,0]) onto floor, y_hat = z_hat x x_hat
    z_hat = n_plane / np.linalg.norm(n_plane)
    x_raw = np.array([1.0, 0.0, 0.0])
    x_hat = x_raw - np.dot(x_raw, z_hat) * z_hat
    x_hat /= np.linalg.norm(x_hat)
    y_hat = np.cross(z_hat, x_hat)
    R_floor = np.vstack([x_hat, y_hat, z_hat])  # rows are new axes

    # Point on floor directly under origin (camera at pose_00)
    origin_on_floor = np.array([0.0, 0.0, -d_plane / n_plane[2]])
    pts_f = (pts - origin_on_floor) @ R_floor.T  # X=forward, Y=left, Z=height above floor

    # Separate floor vs obstacle points (0.04 m to 0.85 m above floor covers box, board, chair seats & legs, cases)
    in_roi = (pts_f[:, 0] >= 0.15) & (pts_f[:, 0] <= 3.20) & (np.abs(pts_f[:, 1]) <= 2.00)
    pts_roi = pts_f[in_roi]

    floor_pts = pts_roi[(pts_roi[:, 2] >= -0.04) & (pts_roi[:, 2] < 0.04)]
    obs_pts_raw = pts_roi[(pts_roi[:, 2] >= 0.04) & (pts_roi[:, 2] <= 0.85)]
    obs_pts = voxel_density_filter(obs_pts_raw, voxel_m=0.04, min_pts=5)

    # Build 2D top-down grid (2 cm resolution)
    res = 0.02
    x_min, x_max = -0.80, 3.00  # X forward (meters)
    y_min, y_max = -1.80, 1.80  # Y left (meters)
    nx = int(round((x_max - x_min) / res))
    ny = int(round((y_max - y_min) / res))

    # Grid states: 0=UNKNOWN, 1=OBSERVED_FLOOR, 2=INFLATED_KEEP_OUT, 3=OCCUPIED
    grid = np.zeros((nx, ny), dtype=np.uint8)
    max_height_grid = np.full((nx, ny), np.nan, dtype=np.float32)

    def to_ij(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ix = np.floor((xy[:, 0] - x_min) / res).astype(np.int32)
        iy = np.floor((xy[:, 1] - y_min) / res).astype(np.int32)
        valid = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        return ix[valid], iy[valid]

    # Mark observed floor cells (require >= 2 floor points per 2 cm cell or dilate 1 cell for carpet continuity)
    fx_i, fy_i = to_ij(floor_pts[:, :2])
    floor_mask = np.zeros((nx, ny), dtype=np.uint8)
    floor_mask[fx_i, fy_i] = 1
    floor_mask = cv2.morphologyEx(floor_mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    grid[floor_mask > 0] = 1

    # Mark occupied obstacle cells & track max obstacle height per cell
    occ_mask = np.zeros((nx, ny), dtype=np.uint8)
    if len(obs_pts) > 0:
        ox = np.floor((obs_pts[:, 0] - x_min) / res).astype(np.int32)
        oy = np.floor((obs_pts[:, 1] - y_min) / res).astype(np.int32)
        valid = (ox >= 0) & (ox < nx) & (oy >= 0) & (oy < ny)
        ox, oy, oz = ox[valid], oy[valid], obs_pts[valid, 2]
        occ_mask[ox, oy] = 1
        for xi, yi, zi in zip(ox, oy, oz):
            cur = max_height_grid[xi, yi]
            if np.isnan(cur) or zi > cur:
                max_height_grid[xi, yi] = zi

    # Inflate occupied cells by robot half-width + safety margin (0.21 + 0.12 = 0.33 m)
    inflate_r_m = ROBOT_WIDTH_M / 2.0 + CLEARANCE_MARGIN_M
    inflate_r_px = int(math.ceil(inflate_r_m / res))
    ksize = 2 * inflate_r_px + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    inflated_mask = cv2.dilate(occ_mask, kernel)

    grid[inflated_mask > 0] = 2
    grid[occ_mask > 0] = 3

    # Compute straight-ahead clearance along Y=0 corridor (robot center y=0; inflated_mask already accounts for half-width+margin!)
    iy_center = int(round((0.0 - y_min) / res))
    ix_cam = int(round((0.0 - x_min) / res))
    nearest_corridor_obs_x = None
    for ix in range(ix_cam, nx):
        if inflated_mask[ix, iy_center] > 0:
            nearest_corridor_obs_x = x_min + ix * res
            break

    # Also find raw nearest obstacle inside the direct robot corridor |Y| <= 0.33 m
    corridor_obs = obs_pts[np.abs(obs_pts[:, 1]) <= inflate_r_m] if len(obs_pts) > 0 else np.empty((0, 3))
    nearest_raw_corridor_m = float(np.min(corridor_obs[:, 0])) if len(corridor_obs) > 0 else None
    nearest_any_m = float(np.min(obs_pts[:, 0])) if len(obs_pts) > 0 else None

    # Find distinct obstacle clusters in the foreground (0.3..2.5 m) for readable summary
    fg_obs = obs_pts[(obs_pts[:, 0] >= 0.30) & (obs_pts[:, 0] <= 2.50)]
    sector_summaries = []
    for name, y_lo, y_hi in (
        ("right (Y < -0.30 m)", -1.80, -0.30),
        ("center corridor (|Y| <= 0.30 m)", -0.30, 0.30),
        ("left (Y > +0.30 m)", 0.30, 1.80),
    ):
        sub = fg_obs[(fg_obs[:, 1] >= y_lo) & (fg_obs[:, 1] <= y_hi)]
        if len(sub) >= 15:
            sector_summaries.append({
                "sector": name,
                "num_points": int(len(sub)),
                "nearest_x_m": round(float(np.percentile(sub[:, 0], 2)), 3),
                "median_x_m": round(float(np.median(sub[:, 0])), 3),
                "y_range_m": [round(float(np.percentile(sub[:, 1], 5)), 3), round(float(np.percentile(sub[:, 1], 95)), 3)],
                "max_height_m": round(float(np.percentile(sub[:, 2], 98)), 3),
            })
        else:
            sector_summaries.append({"sector": name, "num_points": int(len(sub)), "nearest_x_m": None})

    # Render crisp bird's-eye top-down visualization (X up = forward, Y left = left!)
    # Image rows: row 0 = x_max (top), row H-1 = x_min (bottom)
    # Image cols: col 0 = y_max (left), col W-1 = y_min (right)
    scale = 4  # 4 px per 2 cm cell -> 200 px/m (760 x 720)
    H_img = nx * scale
    W_img = ny * scale
    canvas = np.full((H_img, W_img, 3), (28, 30, 34), dtype=np.uint8)  # dark gray = UNKNOWN

    def world_to_px(x_m: float, y_m: float) -> tuple[int, int]:
        col = int(round((y_max - y_m) / res * scale))
        row = int(round((x_max - x_m) / res * scale))
        return col, row

    # Paint grid cells (flip X and Y so +X is UP and +Y is LEFT)
    g_disp = grid[::-1, ::-1]
    h_disp = max_height_grid[::-1, ::-1]
    g_big = cv2.resize(g_disp, (W_img, H_img), interpolation=cv2.INTER_NEAREST)

    # Observed floor = muted dark green-teal
    canvas[g_big == 1] = (52, 74, 58)
    # Inflated keep-out = muted dark amber/red
    canvas[g_big == 2] = (45, 50, 115)

    # Occupied cells colored by height above floor (low 0.04-0.25m = cyan/yellow, mid 0.25-0.60m = orange, high >0.60m = bright red)
    occ_rows, occ_cols = np.where(g_disp == 3)
    for r, c in zip(occ_rows, occ_cols):
        hz = float(h_disp[r, c]) if not np.isnan(h_disp[r, c]) else 0.2
        if hz < 0.25:
            color = (255, 220, 60)   # BGR cyan-blue: low floor obstacle (box / ChArUco)
        elif hz < 0.60:
            color = (40, 165, 255)   # BGR orange: mid obstacle (chair legs/seat, flight case)
        else:
            color = (70, 70, 255)    # BGR red: tall obstacle (chair back, cabinet, wall)
        cv2.rectangle(canvas, (c * scale, r * scale), ((c + 1) * scale - 1, (r + 1) * scale - 1), color, -1)

    # Draw subtle 0.5 m metric grid & forward distance arcs
    for xm in np.arange(-0.5, 3.01, 0.5):
        _, r = world_to_px(float(xm), 0.0)
        cv2.line(canvas, (0, r), (W_img - 1, r), (55, 58, 64), 1)
        cv2.putText(canvas, f"{xm:+.1f}m", (8, max(16, r - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 165, 175), 1, cv2.LINE_AA)
    for ym in np.arange(-1.5, 1.51, 0.5):
        c, _ = world_to_px(0.0, float(ym))
        cv2.line(canvas, (c, 0), (c, H_img - 1), (55, 58, 64), 1)

    cam_px = world_to_px(0.0, 0.0)
    for rad_m in (0.5, 1.0, 1.5, 2.0, 2.5):
        rad_px = int(round(rad_m / res * scale))
        cv2.circle(canvas, cam_px, rad_px, (75, 82, 92), 1, cv2.LINE_AA)

    # Draw camera HFOV wedge
    half_fov = math.radians(hfov_deg / 2.0)
    for sign in (-1.0, 1.0):
        end_x = 3.0 * math.cos(half_fov)
        end_y = sign * 3.0 * math.sin(half_fov)
        cv2.line(canvas, cam_px, world_to_px(end_x, end_y), (120, 180, 220), 1, cv2.LINE_AA)

    # Draw robot footprint (camera near front nose at x=0, body extends back to x=-0.72 m)
    rb_tl = world_to_px(0.06, ROBOT_WIDTH_M / 2.0)
    rb_br = world_to_px(0.06 - ROBOT_LENGTH_M, -ROBOT_WIDTH_M / 2.0)
    cv2.rectangle(canvas, rb_tl, rb_br, (240, 240, 240), 2)
    # Draw clearance envelope around robot
    mg_tl = world_to_px(0.06 + CLEARANCE_MARGIN_M, ROBOT_WIDTH_M / 2.0 + CLEARANCE_MARGIN_M)
    mg_br = world_to_px(0.06 - ROBOT_LENGTH_M - CLEARANCE_MARGIN_M, -(ROBOT_WIDTH_M / 2.0 + CLEARANCE_MARGIN_M))
    cv2.rectangle(canvas, mg_tl, mg_br, (160, 210, 255), 1)
    cv2.circle(canvas, cam_px, 5, (0, 255, 255), -1)
    cv2.putText(canvas, "D1", (cam_px[0] - 12, cam_px[1] + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, "REAR BLIND (UNKNOWN)", (cam_px[0] - 95, H_img - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (150, 155, 165), 1, cv2.LINE_AA)

    # Draw straight-ahead safe corridor arrow if > 0.05 m
    safe_fwd_m = max(0.0, (nearest_corridor_obs_x or 2.5) - 0.06)
    if safe_fwd_m > 0.05:
        cv2.arrowedLine(canvas, cam_px, world_to_px(safe_fwd_m, 0.0), (80, 240, 120), 2, cv2.LINE_AA, tipLength=0.08)

    # Top title & legend bar
    cv2.rectangle(canvas, (0, 0), (W_img, 62), (18, 20, 24), -1)
    cv2.putText(
        canvas,
        f"D1 Camera-Only Top-Down Clearance Map (2 cm grid, floor tilt {floor_info['tilt_deg']:.1f} deg)",
        (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 245, 250), 1, cv2.LINE_AA,
    )
    fwd_txt = f"{safe_fwd_m:.2f} m" if nearest_corridor_obs_x is not None else ">2.5 m"
    cv2.putText(
        canvas,
        f"Cyan: low (<25cm)  Orange: mid (25-60cm)  Red: tall (>60cm)  DarkRed: +33cm keep-out  Green: floor  |  Straight safe: {fwd_txt}",
        (12, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (200, 210, 220), 1, cv2.LINE_AA,
    )

    out_png = dense_dir / "clearance_map.png"
    out_json = dense_dir / "clearance_map.json"
    cv2.imwrite(str(out_png), canvas)

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_ply": str(ply_path),
        "total_dense_points": int(len(pts)),
        "floor_plane": floor_info,
        "floor_points_in_roi": int(len(floor_pts)),
        "obstacle_points_raw_in_roi": int(len(obs_pts_raw)),
        "obstacle_points_filtered": int(len(obs_pts)),
        "robot_width_m": ROBOT_WIDTH_M,
        "clearance_margin_m": CLEARANCE_MARGIN_M,
        "inflation_radius_m": round(inflate_r_m, 3),
        "nearest_obstacle_any_m": round(nearest_any_m, 3) if nearest_any_m is not None else None,
        "nearest_obstacle_in_corridor_raw_m": round(nearest_raw_corridor_m, 3) if nearest_raw_corridor_m is not None else None,
        "max_safe_straight_forward_m": round(safe_fwd_m, 3),
        "sector_obstacles_0p3_to_2p5m": sector_summaries,
        "outputs": {
            "clearance_map_png": str(out_png),
            "clearance_map_json": str(out_json),
        },
    }
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project_dir", type=Path, help="Sweep directory containing dense/scene_dense.ply")
    parser.add_argument("--ply", type=Path, default=None, help="Optional explicit PLY path")
    args = parser.parse_args()
    summary = build_clearance_map(args.project_dir, ply_path=args.ply)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
