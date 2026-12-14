#!/Users/francis/Robotics/Mobile-robotics/Agibot-d1-ultra-w/.venv/bin/python
"""Stage 2: Image-only PyCOLMAP sparse reconstruction, metric validation, and quality report.

Strictly uses images and visual reference measurements only (zero lidar, IMU, or wheel
odometry inputs). Locks PyCOLMAP 4.2.1 intrinsics to `calibration.json`, runs SIFT extraction,
exhaustive two-view matching, and incremental bundle adjustment WITHOUT relaxing stock COLMAP
geometric thresholds, runs metric scale-fitting and independent distance error checks via
`d1_metric_check`, reports missing obstacle geometry / blind areas, and writes
`quality_report.json` + `quality_report.md`.

Stage 3 (OpenMVS Dense Reconstruction) is deferred until Stage 1-2 physical validation passes;
an optional `--with-dense` flag is retained for CPU multi-view rectified stereo diagnostics.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import cv2
import numpy as np
import pycolmap

import d1_metric_check as metric_mod

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CALIB = ROOT / "d1-observations" / "calibration" / "calibration.json"

# Acceptance gates derived from D1 0.12 m clearance margin & 1920x1080 wide-angle geometry
MAX_MEAN_REPROJ_PX = 1.50
MIN_REGISTERED_FRACTION = 0.80
MIN_FOREGROUND_TRI_ANGLE_DEG = 2.0
MAX_INDEPENDENT_METRIC_ERR_M = metric_mod.MAX_INDEPENDENT_METRIC_ERR_M
MAX_INDEPENDENT_METRIC_REL_ERR = metric_mod.MAX_INDEPENDENT_METRIC_REL_ERR


def find_bin(name: str) -> str | None:
    for prefix in ("/opt/homebrew/bin", "/usr/local/bin"):
        candidate = Path(prefix) / name
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return shutil.which(name)


def write_ply_xyzrgb(path: Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    n = len(xyz)
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    ).encode("ascii")
    dtype = np.dtype([
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("r", "u1"), ("g", "u1"), ("b", "u1"),
    ])
    arr = np.empty(n, dtype=dtype)
    if n > 0:
        arr["x"] = xyz[:, 0].astype(np.float32)
        arr["y"] = xyz[:, 1].astype(np.float32)
        arr["z"] = xyz[:, 2].astype(np.float32)
        arr["r"] = rgb[:, 0].astype(np.uint8)
        arr["g"] = rgb[:, 1].astype(np.uint8)
        arr["b"] = rgb[:, 2].astype(np.uint8)
    with path.open("wb") as f:
        f.write(header)
        f.write(arr.tobytes())


def inspect_database_two_view_parallax(db_path: Path) -> dict:
    """Compute calibrated two-view relative-pose triangulation angles directly from database.db."""
    pair_summaries: list[dict] = []
    pair_median_angles: list[float] = []
    with pycolmap.Database.open(db_path) as db:
        cams = {c.camera_id: c for c in db.read_all_cameras()}
        imgs = sorted(db.read_all_images(), key=lambda im: im.name)
        kps = {im.image_id: db.read_keypoints(im.image_id)[:, :2].astype(np.float64) for im in imgs}

        for i in range(len(imgs)):
            for j in range(i + 1, len(imgs)):
                im1, im2 = imgs[i], imgs[j]
                tvg = db.read_two_view_geometry(im1.image_id, im2.image_id)
                n_inliers = len(tvg.inlier_matches)
                if n_inliers < 15:
                    continue
                ok = pycolmap.estimate_two_view_geometry_pose(
                    cams[im1.camera_id],
                    kps[im1.image_id],
                    cams[im2.camera_id],
                    kps[im2.image_id],
                    tvg,
                )
                ang_deg = math.degrees(float(tvg.tri_angle)) if (ok and tvg.tri_angle > 0) else 0.0
                if ang_deg > 0.0:
                    pair_median_angles.append(ang_deg)
                pair_summaries.append({
                    "image_a": im1.name,
                    "image_b": im2.name,
                    "inliers": int(n_inliers),
                    "config": int(tvg.config),
                    "median_tri_angle_deg": round(ang_deg, 3),
                })

    return {
        "verified_pairs": len(pair_summaries),
        "max_pair_median_tri_angle_deg": round(max(pair_median_angles), 3) if pair_median_angles else 0.0,
        "median_pair_median_tri_angle_deg": round(float(np.median(pair_median_angles)), 3) if pair_median_angles else 0.0,
        "pairs": pair_summaries,
    }


def compute_sparse_diagnostics(
    rec: pycolmap.Reconstruction,
    focal_px: float,
    scaled_metric: bool,
    width: int,
    height: int,
) -> dict:
    centers = {
        img_id: np.asarray(img.projection_center(), dtype=np.float64).reshape(3)
        for img_id, img in rec.images.items()
        if img.has_pose
    }
    baselines: list[float] = []
    c_list = list(centers.values())
    for i in range(len(c_list)):
        for j in range(i + 1, len(c_list)):
            baselines.append(float(np.linalg.norm(c_list[i] - c_list[j])))

    max_angles_deg: list[float] = []
    fg_angles_deg: list[float] = []
    depth_sigmas_m: list[float] = []
    reproj_errors: list[float] = []
    track_lengths: list[int] = []

    for pt in rec.points3D.values():
        reproj_errors.append(float(pt.error))
        track_lengths.append(int(pt.track.length()))
        obs_img_ids = [el.image_id for el in pt.track.elements if el.image_id in centers]
        best_ang = 0.0
        for i in range(len(obs_img_ids)):
            for j in range(i + 1, len(obs_img_ids)):
                ang = pycolmap.calculate_triangulation_angle(
                    centers[obs_img_ids[i]].reshape(3, 1),
                    centers[obs_img_ids[j]].reshape(3, 1),
                    np.asarray(pt.xyz, dtype=np.float64).reshape(3, 1),
                )
                best_ang = max(best_ang, math.degrees(float(ang)))
        max_angles_deg.append(best_ang)

        # In robot-aligned nominal camera frame, +X is forward depth
        depth_x = float(pt.xyz[0])
        if scaled_metric and 0.30 <= depth_x <= 2.50:
            fg_angles_deg.append(best_ang)
            if best_ang > 0.1:
                sigma_p = max(float(pt.error), 0.5)
                sigma_z = (depth_x / (2.0 * math.tan(math.radians(best_ang) / 2.0))) * (sigma_p / focal_px)
                depth_sigmas_m.append(sigma_z)

    # Per-view registered 3D observations, reprojection residuals, and 12x8 spatial cell coverage
    grid_nx, grid_ny = 12, 8
    per_view_stats: list[dict] = []
    lower_half_empty_fractions: list[float] = []

    for img in sorted(rec.images.values(), key=lambda im: im.name):
        if not img.has_pose:
            per_view_stats.append({
                "image": img.name,
                "registered": False,
                "num_points3D_visible": 0,
            })
            continue
        cam = rec.camera(img.camera_id)
        P = img.cam_from_world().matrix()
        v_sq_errs: list[float] = []
        cell_grid = np.zeros((grid_ny, grid_nx), dtype=int)
        for p2d in img.points2D:
            if not p2d.has_point3D():
                continue
            pt3 = rec.points3D[p2d.point3D_id]
            x_cam = P[:, :3] @ np.asarray(pt3.xyz, dtype=np.float64) + P[:, 3]
            if x_cam[2] > 1e-4:
                proj = cam.img_from_cam(x_cam.reshape(1, 3))
                if proj is not None and len(proj) > 0:
                    uv = np.asarray(p2d.xy, dtype=np.float64)
                    err_px = float(np.linalg.norm(proj[0] - uv))
                    v_sq_errs.append(err_px ** 2)
                    gx = min(grid_nx - 1, max(0, int(uv[0] / width * grid_nx)))
                    gy = min(grid_ny - 1, max(0, int(uv[1] / height * grid_ny)))
                    cell_grid[gy, gx] += 1

        lower_cells = cell_grid[grid_ny // 2 :, :]
        lower_empty_frac = float(np.mean(lower_cells == 0))
        lower_half_empty_fractions.append(lower_empty_frac)
        n_vis = img.num_points3D() if callable(img.num_points3D) else img.num_points3D
        per_view_stats.append({
            "image": img.name,
            "registered": True,
            "num_points3D_visible": int(n_vis),
            "rms_reprojection_px": round(float(np.sqrt(np.mean(v_sq_errs))), 4) if v_sq_errs else None,
            "lower_half_sparse_void_cell_fraction": round(lower_empty_frac, 4),
        })

    # Repeatability between nominal_start and nominal_end if both exist
    repeatability = None
    start_img = next((im for im in rec.images.values() if im.has_pose and "nominal_start" in im.name), None)
    end_img = next((im for im in rec.images.values() if im.has_pose and "nominal_end" in im.name), None)
    if start_img is not None and end_img is not None:
        c_s = np.asarray(start_img.projection_center(), dtype=np.float64).reshape(3)
        c_e = np.asarray(end_img.projection_center(), dtype=np.float64).reshape(3)
        R_s = start_img.cam_from_world().matrix()[:, :3]
        R_e = end_img.cam_from_world().matrix()[:, :3]
        R_rel = R_e @ R_s.T
        cos_ang = max(-1.0, min(1.0, (float(np.trace(R_rel)) - 1.0) / 2.0))
        rot_deg = math.degrees(math.acos(cos_ang))
        repeatability = {
            "start_image": start_img.name,
            "end_image": end_img.name,
            "position_diff_norm": round(float(np.linalg.norm(c_e - c_s)), 5),
            "position_diff_xyz": [round(float(x), 5) for x in (c_e - c_s).tolist()],
            "rotation_diff_deg": round(rot_deg, 3),
        }

    low_parallax_frac = float(np.mean(np.asarray(max_angles_deg) < 2.0)) if max_angles_deg else 1.0
    mean_lower_void = float(np.mean(lower_half_empty_fractions)) if lower_half_empty_fractions else 1.0

    return {
        "num_registered_images": rec.num_reg_images(),
        "num_points3D": rec.num_points3D(),
        "mean_reprojection_px": round(float(rec.compute_mean_reprojection_error()), 4) if rec.num_points3D() else None,
        "median_reprojection_px": round(float(np.median(reproj_errors)), 4) if reproj_errors else None,
        "p95_reprojection_px": round(float(np.percentile(reproj_errors, 95)), 4) if reproj_errors else None,
        "max_reprojection_px": round(float(max(reproj_errors)), 4) if reproj_errors else None,
        "mean_track_length": round(float(rec.compute_mean_track_length()), 2) if rec.num_points3D() else 0.0,
        "median_track_length": round(float(np.median(track_lengths)), 2) if track_lengths else 0.0,
        "p90_track_length": round(float(np.percentile(track_lengths, 90)), 2) if track_lengths else 0.0,
        "max_track_length": int(max(track_lengths)) if track_lengths else 0,
        "min_camera_baseline": round(min(baselines), 5) if baselines else 0.0,
        "median_camera_baseline": round(float(np.median(baselines)), 5) if baselines else 0.0,
        "max_camera_baseline": round(max(baselines), 5) if baselines else 0.0,
        "median_tri_angle_all_deg": round(float(np.median(max_angles_deg)), 3) if max_angles_deg else 0.0,
        "p90_tri_angle_all_deg": round(float(np.percentile(max_angles_deg, 90)), 3) if max_angles_deg else 0.0,
        "fraction_points_under_2deg": round(low_parallax_frac, 4),
        "median_tri_angle_foreground_deg": round(float(np.median(fg_angles_deg)), 3) if fg_angles_deg else None,
        "p10_tri_angle_foreground_deg": round(float(np.percentile(fg_angles_deg, 10)), 3) if fg_angles_deg else None,
        "median_foreground_depth_sigma_m": round(float(np.median(depth_sigmas_m)), 4) if depth_sigmas_m else None,
        "p90_foreground_depth_sigma_m": round(float(np.percentile(depth_sigmas_m, 90)), 4) if depth_sigmas_m else None,
        "missing_geometry_diagnostics": {
            "lower_half_12x4_sparse_void_fraction": round(mean_lower_void, 4),
            "known_blind_and_dropout_hazards": [
                "Sparse point clouds do NOT establish free space between reconstructed feature points.",
                "Thin tubular chair legs (~18-25 mm), floor cables, smooth black plastic/metal surfaces, and specular latches frequently lack SIFT keypoints.",
                "Horizontal epipolar edges aligned with camera translation direction have aperture ambiguity.",
                "Forward posture sweep has zero visibility of lateral wheel-envelope blind spots or rear clearance (never use to justify a 180-deg turnaround).",
            ],
        },
        "per_view": per_view_stats,
        "nominal_posture_repeatability": repeatability,
    }


def run_consistent_cpu_dense(
    sparse_model_dir: Path,
    images_dir: Path,
    dense_dir: Path,
    scaled_metric: bool,
    min_consistent_views: int = 2,
) -> dict:
    """Optional CPU rectified SGBM stereo depth & cross-view consistency check (Stage 3 preview)."""
    t0 = time.monotonic()
    colmap_bin = find_bin("colmap")
    if not colmap_bin:
        raise RuntimeError("colmap binary not found for image_undistorter")

    dense_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        colmap_bin, "image_undistorter",
        "--image_path", str(images_dir),
        "--input_path", str(sparse_model_dir),
        "--output_path", str(dense_dir),
        "--output_type", "COLMAP",
        "--max_image_size", "1920",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if res.returncode != 0:
        raise RuntimeError(f"colmap image_undistorter failed: {res.stderr.strip()}")

    undist_rec = pycolmap.Reconstruction(dense_dir / "sparse")
    undist_img_dir = dense_dir / "images"
    depth_out_dir = dense_dir / "depth_maps"
    depth_out_dir.mkdir(parents=True, exist_ok=True)

    views = []
    for img in sorted(undist_rec.images.values(), key=lambda im: im.name):
        if not img.has_pose:
            continue
        cam = undist_rec.camera(img.camera_id)
        K = cam.calibration_matrix().astype(np.float64)
        T_cw = img.cam_from_world().matrix().astype(np.float64)
        R_cw = T_cw[:, :3]
        t_cw = T_cw[:, 3]
        C_w = -R_cw.T @ t_cw
        bgr = cv2.imread(str(undist_img_dir / img.name), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        views.append({
            "name": img.name,
            "width": cam.width,
            "height": cam.height,
            "K": K,
            "R_cw": R_cw,
            "t_cw": t_cw,
            "C_w": C_w,
            "bgr": bgr,
            "gray": cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY),
        })

    if len(views) < 2:
        raise RuntimeError("Need >=2 undistorted views for dense stereo evaluation")

    all_baselines = [
        float(np.linalg.norm(views[i]["C_w"] - views[j]["C_w"]))
        for i in range(len(views))
        for j in range(i + 1, len(views))
    ]
    max_b = max(all_baselines)
    min_pair_b = 0.025 if scaled_metric else 0.35 * max_b
    if min_pair_b > 0.85 * max_b:
        min_pair_b = 0.35 * max_b

    num_disp = 192
    block_size = 5
    sgbm_left = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=num_disp,
        blockSize=block_size,
        P1=8 * block_size * block_size,
        P2=32 * block_size * block_size,
        disp12MaxDiff=1,
        uniquenessRatio=12,
        speckleWindowSize=80,
        speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    sgbm_right = cv2.StereoSGBM_create(
        minDisparity=-num_disp,
        numDisparities=num_disp,
        blockSize=block_size,
        P1=8 * block_size * block_size,
        P2=32 * block_size * block_size,
        disp12MaxDiff=1,
        uniquenessRatio=12,
        speckleWindowSize=80,
        speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )

    per_ref_depths: dict[int, list[np.ndarray]] = {i: [] for i in range(len(views))}
    pairs_evaluated = 0

    for i in range(len(views)):
        ref = views[i]
        w, h = ref["width"], ref["height"]
        candidates = []
        for j in range(len(views)):
            if i == j:
                continue
            b = float(np.linalg.norm(ref["C_w"] - views[j]["C_w"]))
            if b >= min_pair_b:
                candidates.append((b, j))
        candidates.sort(reverse=True)
        for _, j in candidates[:4]:
            src = views[j]
            R_sr = src["R_cw"] @ ref["R_cw"].T
            t_sr = src["t_cw"] - R_sr @ ref["t_cw"]

            R1, R2, P1, P2, _, _, _ = cv2.stereoRectify(
                ref["K"], np.zeros((5, 1), dtype=np.float64),
                src["K"], np.zeros((5, 1), dtype=np.float64),
                (w, h), R_sr.astype(np.float64), t_sr.reshape(3, 1).astype(np.float64),
                flags=cv2.CALIB_ZERO_DISPARITY,
                alpha=0,
            )
            m1x, m1y = cv2.initUndistortRectifyMap(ref["K"], np.zeros(5), R1, P1, (w, h), cv2.CV_32FC1)
            m2x, m2y = cv2.initUndistortRectifyMap(src["K"], np.zeros(5), R2, P2, (w, h), cv2.CV_32FC1)
            rect1 = cv2.remap(ref["gray"], m1x, m1y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            rect2 = cv2.remap(src["gray"], m2x, m2y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            valid_rect_fov = (m1x >= 0) & (m1x < w - 1) & (m1y >= 0) & (m1y < h - 1)

            vertical_epipolar = abs(float(P2[1, 3])) > abs(float(P2[0, 3]))
            p_baseline = float(P2[1, 3] if vertical_epipolar else P2[0, 3])
            in1, in2 = (rect1.T, rect2.T) if vertical_epipolar else (rect1, rect2)

            if p_baseline < 0:
                d_fwd = sgbm_left.compute(in1, in2).astype(np.float32) / 16.0
                d_bwd = sgbm_right.compute(in2, in1).astype(np.float32) / 16.0
                ih, iw = in1.shape
                xs = np.arange(iw, dtype=np.float32)[None, :]
                xr = np.rint(xs - d_fwd).astype(np.int32)
                ok_d = (d_fwd > 1.0) & (xr >= 0) & (xr < iw)
                xr_s = np.clip(xr, 0, iw - 1)
                ok_d &= np.abs(d_fwd + d_bwd[np.arange(ih)[:, None], xr_s]) <= 1.5
                disp_signed = d_fwd
            else:
                d_swap = sgbm_left.compute(in2, in1).astype(np.float32) / 16.0
                d_bwd = sgbm_right.compute(in1, in2).astype(np.float32) / 16.0
                ih, iw = in1.shape
                d_in1 = -d_bwd
                xs = np.arange(iw, dtype=np.float32)[None, :]
                x2 = np.rint(xs + d_in1).astype(np.int32)
                ok_d = (d_in1 > 1.0) & (x2 >= 0) & (x2 < iw)
                x2_s = np.clip(x2, 0, iw - 1)
                ok_d &= np.abs(d_in1 - d_swap[np.arange(ih)[:, None], x2_s]) <= 1.5
                disp_signed = -d_in1

            disp_l = disp_signed.T if vertical_epipolar else disp_signed
            valid_lr = valid_rect_fov & (ok_d.T if vertical_epipolar else ok_d)

            with np.errstate(divide="ignore", invalid="ignore"):
                z_rect = -p_baseline / disp_l
            max_z = 5.0 if scaled_metric else 25.0 * max_b
            min_z = 0.25 if scaled_metric else 0.8 * max_b
            valid_lr &= np.isfinite(z_rect) & (z_rect >= min_z) & (z_rect <= max_z)

            u_grid, v_grid = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
            x_rect = (u_grid - P1[0, 2]) * z_rect / P1[0, 0]
            y_rect = (v_grid - P1[1, 2]) * z_rect / P1[1, 1]
            pts_rect = np.dstack([x_rect, y_rect, z_rect])
            pts_ref_rect = (pts_rect.reshape(-1, 3) @ R1).reshape(h, w, 3)

            depth_ref = np.full((h, w), np.nan, dtype=np.float32)
            proj_h = pts_ref_rect.reshape(-1, 3) @ ref["K"].T
            valid_flat = valid_lr.reshape(-1) & (proj_h[:, 2] > min_z)
            if np.any(valid_flat):
                u_ref = np.rint(proj_h[valid_flat, 0] / proj_h[valid_flat, 2]).astype(np.int32)
                v_ref = np.rint(proj_h[valid_flat, 1] / proj_h[valid_flat, 2]).astype(np.int32)
                z_vals = proj_h[valid_flat, 2].astype(np.float32)
                in_img = (u_ref >= 0) & (u_ref < w) & (v_ref >= 0) & (v_ref < h)
                depth_ref[v_ref[in_img], u_ref[in_img]] = z_vals[in_img]

            per_ref_depths[i].append(depth_ref)
            pairs_evaluated += 1

    fused_xyz: list[np.ndarray] = []
    fused_rgb: list[np.ndarray] = []
    raw_valid_ratios: list[float] = []
    consistent_valid_ratios: list[float] = []
    lower_half_consistent_ratios: list[float] = []

    req_support = min(min_consistent_views, max(1, max(len(v) for v in per_ref_depths.values())))

    for i, ref in enumerate(views):
        stack_list = per_ref_depths[i]
        if not stack_list:
            continue
        w, h = ref["width"], ref["height"]
        stack = np.stack(stack_list, axis=0)
        any_valid = np.any(np.isfinite(stack), axis=0)
        raw_valid_ratios.append(float(np.mean(any_valid)))

        with np.errstate(all="ignore"):
            med_depth = np.nanmedian(stack, axis=0)
            rel_dev = np.abs(stack - med_depth[None, :, :]) / np.maximum(med_depth[None, :, :], 1e-4)
            agree_count = np.sum(np.isfinite(stack) & (rel_dev <= 0.03), axis=0)

        consistent_mask = np.isfinite(med_depth) & (agree_count >= req_support)
        consistent_valid_ratios.append(float(np.mean(consistent_mask)))
        lower_half_consistent_ratios.append(float(np.mean(consistent_mask[h // 2 :, :])))

        if i in (0, len(views) - 1):
            clean_depth = np.where(consistent_mask, med_depth, np.nan)
            np.save(depth_out_dir / f"depth_{Path(ref['name']).stem}.npy", clean_depth)
            vis = np.zeros((h, w, 3), dtype=np.uint8)
            if np.any(consistent_mask):
                vmin, vmax = np.nanpercentile(clean_depth, [5, 95])
                norm = np.clip((clean_depth - vmin) / max(vmax - vmin, 1e-3), 0.0, 1.0)
                cmap = cv2.applyColorMap((255.0 * (1.0 - np.nan_to_num(norm, nan=1.0))).astype(np.uint8), cv2.COLORMAP_TURBO)
                vis[consistent_mask] = cmap[consistent_mask]
            cv2.imwrite(str(depth_out_dir / f"depth_vis_{Path(ref['name']).stem}.jpg"), vis)

        stride = 2
        ys, xs = np.where(consistent_mask[::stride, ::stride])
        ys = ys * stride
        xs = xs * stride
        if len(xs) == 0:
            continue
        z = med_depth[ys, xs].astype(np.float64)
        K = ref["K"]
        x_cam = (xs - K[0, 2]) * z / K[0, 0]
        y_cam = (ys - K[1, 2]) * z / K[1, 1]
        pts_cam = np.stack([x_cam, y_cam, z], axis=1)
        pts_w = (pts_cam - ref["t_cw"][None, :]) @ ref["R_cw"]
        colors_rgb = ref["bgr"][ys, xs][:, ::-1]

        fused_xyz.append(pts_w)
        fused_rgb.append(colors_rgb)

    if fused_xyz:
        xyz_all = np.vstack(fused_xyz)
        rgb_all = np.vstack(fused_rgb)
        voxel = 0.005 if scaled_metric else max(1e-4, 0.008 * max_b)
        vox_keys = np.floor(xyz_all / voxel).astype(np.int64)
        _, unique_idx = np.unique(vox_keys, axis=0, return_index=True)
        unique_idx.sort()
        xyz_all = xyz_all[unique_idx]
        rgb_all = rgb_all[unique_idx]
    else:
        xyz_all = np.zeros((0, 3), dtype=np.float32)
        rgb_all = np.zeros((0, 3), dtype=np.uint8)

    ply_path = dense_dir / "dense_consistent.ply"
    write_ply_xyzrgb(ply_path, xyz_all, rgb_all)
    runtime_s = time.monotonic() - t0

    mean_cons = float(np.mean(consistent_valid_ratios)) if consistent_valid_ratios else 0.0
    lower_cons = float(np.mean(lower_half_consistent_ratios)) if lower_half_consistent_ratios else 0.0

    return {
        "engine": "colmap_undistort + cpu_multiview_sgbm_consistency",
        "openmvs_installed": bool(find_bin("DensifyPointCloud") and find_bin("InterfaceCOLMAP")),
        "stereo_pairs_evaluated": pairs_evaluated,
        "required_consistent_pairs": req_support,
        "mean_raw_stereo_coverage": round(float(np.mean(raw_valid_ratios)), 4) if raw_valid_ratios else 0.0,
        "mean_consistent_depth_coverage": round(mean_cons, 4),
        "lower_half_obstacle_floor_coverage": round(lower_cons, 4),
        "missing_geometry_fraction_lower_half": round(1.0 - lower_cons, 4),
        "num_fused_dense_points": int(len(xyz_all)),
        "dense_ply": str(ply_path),
        "runtime_seconds": round(runtime_s, 2),
    }


def evaluate_acceptance_gates(sparse_diag: dict, metric_res: dict, num_input_images: int) -> dict:
    reg_frac = sparse_diag["num_registered_images"] / max(1, num_input_images)
    mean_rep = sparse_diag["mean_reprojection_px"]
    fg_ang = sparse_diag["median_tri_angle_foreground_deg"]
    eff_ang = fg_ang if fg_ang is not None else sparse_diag["median_tri_angle_all_deg"]
    p90_sigma = sparse_diag["p90_foreground_depth_sigma_m"]
    is_metric = bool(metric_res["is_metric_scaled"])
    independent_checks = metric_res.get("independent_checks") or []

    indep_passed = bool(independent_checks) and all(
        c["abs_error_m"] <= MAX_INDEPENDENT_METRIC_ERR_M or c["rel_error"] <= MAX_INDEPENDENT_METRIC_REL_ERR
        for c in independent_checks
    )

    return {
        "registration_coverage": {
            "passed": reg_frac >= MIN_REGISTERED_FRACTION,
            "detail": (
                f"{sparse_diag['num_registered_images']}/{num_input_images} "
                f"({reg_frac:.0%}) registered (min {MIN_REGISTERED_FRACTION:.0%})"
            ),
        },
        "reprojection_residual": {
            "passed": mean_rep is not None and mean_rep <= MAX_MEAN_REPROJ_PX,
            "detail": f"mean {mean_rep} px <= {MAX_MEAN_REPROJ_PX:.2f} px",
        },
        "parallax_triangulation_angle": {
            "passed": eff_ang >= MIN_FOREGROUND_TRI_ANGLE_DEG,
            "detail": f"median angle {eff_ang:.2f} deg >= {MIN_FOREGROUND_TRI_ANGLE_DEG:.1f} deg",
        },
        "depth_uncertainty_vs_clearance": {
            "passed": is_metric and p90_sigma is not None and (3.0 * p90_sigma) < 0.12,
            "detail": (
                f"3*sigma_p90 = {3.0 * p90_sigma:.3f} m < 0.120 m clearance margin"
                if (is_metric and p90_sigma is not None)
                else "Requires metric scale and foreground points in [0.3, 2.5] m"
            ),
        },
        "independent_metric_validation": {
            "passed": is_metric and indep_passed,
            "detail": (
                f"{len(independent_checks)} independent span(s) within "
                f"{MAX_INDEPENDENT_METRIC_ERR_M*1000:.0f} mm / {MAX_INDEPENDENT_METRIC_REL_ERR:.0%}"
                if independent_checks
                else "Pending --check-span measurement on an independent scene object (not used for scale fitting)"
            ),
        },
    }


def write_markdown_report(path: Path, report: dict) -> None:
    sp = report["sparse"]
    sc = report["scale_and_metric"]
    dn = report.get("dense")
    gates = report["acceptance_gates"]
    rt = report.get("runtimes_seconds", {})
    mg = sp.get("missing_geometry_diagnostics", {})

    lines = [
        "# D1 Camera-Only Photogrammetry Quality Report",
        "",
        f"- **Generated (UTC)**: `{report['generated_at_utc']}`",
        f"- **Project directory**: `{report['project_dir']}`",
        f"- **Overall Milestone 1 Gate**: **{'PASS' if report['milestone_passed'] else 'HOLD / INCOMPLETE'}**",
        f"- **Total runtime**: `{report['total_runtime_seconds']:.2f} s` "
        f"(SIFT `{rt.get('feature_extraction_s', 0):.2f} s`, match `{rt.get('matching_s', 0):.2f} s`, "
        f"BA `{rt.get('mapping_s', 0):.2f} s`, metric `{rt.get('metric_check_s', 0):.2f} s`)",
        "",
        "## 1. Calibration & Intrinsics Integrity",
        f"- **Camera model (locked)**: `{report['calibration']['selected_model']}` "
        f"(`{report['calibration']['image_width']}x{report['calibration']['image_height']}`)",
        f"- **Intrinsics drift during BA**: `{report['calibration'].get('max_post_ba_param_drift', 0.0):.2e}` (locked constant)",
        f"- **Calibration RMS / Holdout CV RMS**: `{report['calibration']['rms_reprojection_px']:.4f} px` / "
        f"`{report['calibration']['holdout_cv_rms_px']:.4f} px`",
        f"- **Input views**: `{report['num_input_images']}` (`{sp['num_registered_images']}` registered)",
        f"- **COLMAP mapper thresholds**: `init_min_tri_angle={report['colmap_options']['init_min_tri_angle']} deg`, "
        f"`ba_local_min_tri_angle={report['colmap_options']['ba_local_min_tri_angle']} deg`, "
        f"`filter_min_tri_angle={report['colmap_options']['filter_min_tri_angle']} deg`, "
        f"`filter_max_reproj_error={report['colmap_options']['filter_max_reproj_error']} px`",
        "",
        "## 2. Sparse Reconstruction & Parallax Evidence",
        f"- **3D sparse points**: `{sp['num_points3D']}` "
        f"(track length mean `{sp['mean_track_length']}`, median `{sp['median_track_length']}`, "
        f"P90 `{sp['p90_track_length']}`, max `{sp['max_track_length']}`)",
        f"- **Reprojection residuals (Mean / Median / P95 / Max)**: "
        f"`{sp['mean_reprojection_px']} px` / `{sp['median_reprojection_px']} px` / "
        f"`{sp['p95_reprojection_px']} px` / `{sp['max_reprojection_px']} px`",
        f"- **Camera baseline (Min / Median / Max)**: "
        f"`{sp['min_camera_baseline']}` / `{sp['median_camera_baseline']}` / `{sp['max_camera_baseline']}` "
        f"({'meters' if sc['is_metric_scaled'] else 'unscaled units'})",
        f"- **Triangulation angle, all points (Median / P90 / <2 deg fraction)**: "
        f"`{sp['median_tri_angle_all_deg']} deg` / `{sp['p90_tri_angle_all_deg']} deg` / `{sp['fraction_points_under_2deg']*100:.1f}%`",
        f"- **Foreground triangulation angle (0.3-2.5 m, P10 / Median)**: "
        f"`{sp['p10_tri_angle_foreground_deg']} deg` / `{sp['median_tri_angle_foreground_deg']} deg`",
        f"- **Analytical foreground depth 1-sigma / P90 uncertainty**: "
        f"`{sp['median_foreground_depth_sigma_m']} m` / `{sp['p90_foreground_depth_sigma_m']} m`",
    ]
    if sp["nominal_posture_repeatability"]:
        rep = sp["nominal_posture_repeatability"]
        lines.append(
            f"- **Nominal travel posture repeatability (`{rep['start_image']}` -> `{rep['end_image']}`)**: "
            f"position delta `{rep['position_diff_norm']}` ({'m' if sc['is_metric_scaled'] else 'units'}), "
            f"orientation delta `{rep['rotation_diff_deg']} deg`"
        )

    lines += [
        "",
        "## 3. Metric Scale & Independent Distance Validation",
        f"- **Metric scale established**: `{sc['is_metric_scaled']}` (method: `{sc['scale_method']}`)",
    ]
    if sc.get("board_anchor"):
        ba = sc["board_anchor"]
        loo_str = (
            f", leave-one-corner-out 3D RMS `{ba['leave_one_corner_out_rms_m']*1000:.2f} mm`"
            if ba.get("leave_one_corner_out_rms_m") is not None
            else ""
        )
        lines.append(
            f"- **ChArUco board scale fit**: `{ba['num_board_corners_triangulated']}` corners, "
            f"3D fit RMS `{ba['fit_rms_m']*1000:.2f} mm`{loo_str}"
        )
    if sc.get("scale_span_fit"):
        sf = sc["scale_span_fit"]
        lines.append(
            f"- **Visual reference scale fit**: `{sf['num_scale_spans']}` span(s), "
            f"scale factor `{sf['scale_factor']}`, fit RMS `{sf['fit_rms_m']*1000:.2f} mm`"
        )
    if sc.get("independent_checks"):
        for chk in sc["independent_checks"]:
            lines.append(
                f"- **Independent metric check (`{chk['name']}`)**: measured `{chk['measured_m']:.4f} m` vs "
                f"reconstructed `{chk['reconstructed_distance']:.4f} m` -> "
                f"abs error **`{chk['abs_error_mm']:.2f} mm`** (`{chk['rel_error']*100:.2f}%`, "
                f"min angle `{chk['min_endpoint_tri_angle_deg']:.2f} deg`)"
            )
    else:
        lines.append(
            "- **Independent metric check**: `NOT PROVIDED` (run `scripts/d1_metric_check.py --check-span ...` "
            "on an independent measured object NOT used for scale fitting before driving)"
        )

    lines += [
        "",
        "## 4. Missing Obstacle Geometry & Blind Regions",
        f"- **Lower-half (near-floor / obstacle zone) sparse 12x4 cell void fraction**: "
        f"**`{mg.get('lower_half_12x4_sparse_void_fraction', 1.0)*100:.1f}%`** of image cells contain zero 3D sparse points",
    ]
    for hazard in mg.get("known_blind_and_dropout_hazards", []):
        lines.append(f"- {hazard}")

    if dn:
        lines += [
            "",
            "## 5. Optional Dense Stereo Consistency Diagnostics",
            f"- **Engine**: `{dn['engine']}` (`{dn['stereo_pairs_evaluated']}` stereo pairs, "
            f"`>={dn['required_consistent_pairs']}` agreeing pairs required, `{dn['runtime_seconds']} s`)",
            f"- **Raw stereo valid coverage -> Multi-view consistent coverage**: "
            f"`{dn['mean_raw_stereo_coverage']*100:.1f}%` -> `{dn['mean_consistent_depth_coverage']*100:.1f}%`",
            f"- **Lower-half consistent coverage / missing fraction**: "
            f"`{dn['lower_half_obstacle_floor_coverage']*100:.1f}%` / **`{dn['missing_geometry_fraction_lower_half']*100:.1f}%`**",
            f"- **Fused consistent dense points**: `{dn['num_fused_dense_points']}` (`{dn['dense_ply']}`)",
        ]
    else:
        lines += [
            "",
            "## 5. Stage 3 Dense Reconstruction Status",
            "- **Deferred**: Stage 3 (OpenMVS Dense Reconstruction) is intentionally deferred until Stage 1-2 physical sparse & metric validation succeeds.",
        ]

    lines += ["", "## 6. Physics-Based Acceptance Gates (D1 0.12 m Clearance Margin)"]
    for g_name, g_val in gates.items():
        lines.append(f"- **{g_name}**: `{'PASS' if g_val['passed'] else 'FAIL'}` — {g_val['detail']}")

    path.write_text("\n".join(lines) + "\n")


def run_pipeline(args: argparse.Namespace) -> int:
    t_start = time.monotonic()
    project_dir = args.project_dir.resolve()
    images_dir = project_dir / "images"
    if not images_dir.is_dir():
        raise RuntimeError(f"Images directory missing: {images_dir}")

    image_files = sorted([
        p for p in images_dir.iterdir()
        if p.suffix.lower() in (".png", ".jpg", ".jpeg") and p.is_file()
    ])
    if len(image_files) < 3:
        raise RuntimeError(f"Need at least 3 sweep images in {images_dir}; found {len(image_files)}")

    if not args.calib.is_file():
        raise RuntimeError(f"Calibration file missing: {args.calib}. Run scripts/d1_calibrate.py first.")
    calib = json.loads(args.calib.read_text())
    cw, ch = int(calib["image_width"]), int(calib["image_height"])
    expected_params = np.asarray(calib["colmap_camera_params"], dtype=np.float64)

    for p in image_files:
        im = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if im is None:
            raise RuntimeError(f"Unreadable image: {p}")
        h, w = im.shape[:2]
        if (w, h) != (cw, ch):
            raise RuntimeError(
                f"Image {p.name} resolution {w}x{h} does not match calibration {cw}x{ch}!"
            )

    db_path = project_dir / "database.db"
    sparse_root = project_dir / "sparse"
    if db_path.exists():
        db_path.unlink()
    if sparse_root.exists():
        shutil.rmtree(sparse_root)
    sparse_root.mkdir(parents=True, exist_ok=True)

    reader_opts = pycolmap.ImageReaderOptions()
    reader_opts.camera_model = str(calib["colmap_camera_model"])
    reader_opts.camera_params = ",".join(f"{float(x):.10f}" for x in expected_params.tolist())

    print(f"Extracting SIFT features on {len(image_files)} images ({cw}x{ch}, locked {reader_opts.camera_model})...")
    t0 = time.monotonic()
    pycolmap.extract_features(
        database_path=db_path,
        image_path=images_dir,
        camera_mode=pycolmap.CameraMode.SINGLE,
        reader_options=reader_opts,
    )
    t_extract = time.monotonic() - t0

    with pycolmap.Database.open(db_path) as db:
        db_cams = db.read_all_cameras()
        if not db_cams:
            raise RuntimeError("No cameras written to PyCOLMAP database during feature extraction")
        cam_ids = {c.camera_id for c in db_cams}
        for c in db_cams:
            if not c.has_prior_focal_length:
                c.has_prior_focal_length = True
                db.update_camera(c)

    print("Running exhaustive two-view geometric matching...")
    t0 = time.monotonic()
    pycolmap.match_exhaustive(database_path=db_path)
    t_match = time.monotonic() - t0

    two_view_diag = inspect_database_two_view_parallax(db_path)

    # Stock PyCOLMAP 4.2.1 geometric thresholds (no silent relaxation!) + strictly locked calibrated intrinsics
    pipe_opts = pycolmap.IncrementalPipelineOptions()
    pipe_opts.min_model_size = 3
    pipe_opts.constant_cameras = cam_ids
    pipe_opts.ba_refine_focal_length = False
    pipe_opts.ba_refine_principal_point = False
    pipe_opts.ba_refine_extra_params = False
    pipe_opts.mapper.constant_cameras = cam_ids
    pipe_opts.mapper.abs_pose_refine_focal_length = False
    pipe_opts.mapper.abs_pose_refine_extra_params = False
    if args.init_min_tri_angle is not None:
        if args.init_min_tri_angle < 4.0:
            raise ValueError("Refusing --init-min-tri-angle < 4.0 deg (would allow <1.0 deg after COLMAP halving)")
        pipe_opts.mapper.init_min_tri_angle = float(args.init_min_tri_angle)

    colmap_opts_record = {
        "stock_thresholds_unmodified": args.init_min_tri_angle is None,
        "init_min_tri_angle": float(pipe_opts.mapper.init_min_tri_angle),
        "ba_local_min_tri_angle": float(pipe_opts.mapper.ba_local_min_tri_angle),
        "filter_min_tri_angle": float(pipe_opts.mapper.filter_min_tri_angle),
        "filter_max_reproj_error": float(pipe_opts.mapper.filter_max_reproj_error),
        "init_min_num_inliers": int(pipe_opts.mapper.init_min_num_inliers),
        "abs_pose_min_num_inliers": int(pipe_opts.mapper.abs_pose_min_num_inliers),
    }

    print(
        f"Running incremental sparse mapping with locked intrinsics "
        f"(init_min_tri_angle={colmap_opts_record['init_min_tri_angle']:.1f} deg, "
        f"ba_local_min_tri_angle={colmap_opts_record['ba_local_min_tri_angle']:.1f} deg)..."
    )
    t0 = time.monotonic()
    reconstructions = pycolmap.incremental_mapping(
        database_path=db_path,
        image_path=images_dir,
        output_path=sparse_root,
        options=pipe_opts,
    )
    t_map = time.monotonic() - t0

    if not reconstructions:
        raise RuntimeError(
            "PyCOLMAP refused to register a sparse model under unrelaxed geometric thresholds. "
            f"Two-view parallax diagnostic across {two_view_diag['verified_pairs']} verified pairs: "
            f"max pair median triangulation angle = {two_view_diag['max_pair_median_tri_angle_deg']:.2f} deg, "
            f"median = {two_view_diag['median_pair_median_tri_angle_deg']:.2f} deg. "
            "Check camera translation baseline and foreground scene texture (do NOT force a degenerate model)."
        )

    best_idx, rec = max(
        reconstructions.items(),
        key=lambda kv: (kv[1].num_reg_images(), kv[1].num_points3D()),
    )

    # Verify locked intrinsics remained constant through bundle adjustment
    max_param_drift = 0.0
    for cam in rec.cameras.values():
        drift = float(np.max(np.abs(np.asarray(cam.params, dtype=np.float64) - expected_params)))
        max_param_drift = max(max_param_drift, drift)
    if max_param_drift > 1e-7:
        raise RuntimeError(f"Locked camera intrinsics drifted during BA by {max_param_drift:.3e}!")

    # Metric scale fitting & independent distance validation (via d1_metric_check)
    t0 = time.monotonic()
    metric_res = metric_mod.fit_scale_and_check_independent(
        rec=rec,
        project_dir=project_dir,
        images_dir=images_dir,
        calib_path=args.calib.resolve(),
        measured_bar_mm=args.measured_bar_mm,
        scale_span_paths=args.scale_span,
        check_span_paths=args.check_span,
        prefer_scale_span=args.prefer_scale_span,
    )
    t_metric = time.monotonic() - t0

    is_metric = bool(metric_res["is_metric_scaled"])
    if metric_res["board_anchor"]:
        ba = metric_res["board_anchor"]
        print(
            f"Metric scale anchored via {ba['num_board_corners_triangulated']} ChArUco corners "
            f"(3D fit RMS = {ba['fit_rms_m']*1000:.2f} mm)."
        )
    elif metric_res["scale_span_fit"]:
        sf = metric_res["scale_span_fit"]
        print(f"Metric scale anchored via {sf['num_scale_spans']} visual reference span(s) (factor={sf['scale_factor']:.5f}).")
    else:
        print("WARNING: No ChArUco board or --scale-span found in scene; model remains UNSCALED.")

    for chk in metric_res["independent_checks"]:
        print(
            f"Independent check {chk['name']!r}: measured={chk['measured_m']:.4f} m, "
            f"reconstructed={chk['reconstructed_distance']:.4f} m, "
            f"error={chk['abs_error_mm']:.2f} mm ({chk['rel_error']*100:.2f}%)"
        )

    focal_px = float(expected_params[0])
    sparse_diag = compute_sparse_diagnostics(
        rec, focal_px=focal_px, scaled_metric=is_metric, width=cw, height=ch
    )

    dense_diag = None
    t_dense = 0.0
    if args.with_dense:
        print("Evaluating optional undistorted multi-view stereo depth & consistency...")
        t0 = time.monotonic()
        dense_diag = run_consistent_cpu_dense(
            sparse_model_dir=project_dir / "sparse_aligned",
            images_dir=images_dir,
            dense_dir=project_dir / "dense",
            scaled_metric=is_metric,
            min_consistent_views=args.min_consistent_pairs,
        )
        t_dense = time.monotonic() - t0

    gates = evaluate_acceptance_gates(sparse_diag, metric_res, len(image_files))
    milestone_passed = all(g["passed"] for g in gates.values())
    total_runtime = time.monotonic() - t_start

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_dir": str(project_dir),
        "num_input_images": len(image_files),
        "selected_submodel_id": int(best_idx),
        "milestone_passed": milestone_passed,
        "total_runtime_seconds": round(total_runtime, 3),
        "runtimes_seconds": {
            "feature_extraction_s": round(t_extract, 3),
            "matching_s": round(t_match, 3),
            "mapping_s": round(t_map, 3),
            "metric_check_s": round(t_metric, 3),
            "dense_s": round(t_dense, 3),
        },
        "colmap_options": colmap_opts_record,
        "two_view_parallax_precheck": {
            "verified_pairs": two_view_diag["verified_pairs"],
            "max_pair_median_tri_angle_deg": two_view_diag["max_pair_median_tri_angle_deg"],
            "median_pair_median_tri_angle_deg": two_view_diag["median_pair_median_tri_angle_deg"],
        },
        "calibration": {
            "selected_model": calib["selected_model"],
            "image_width": cw,
            "image_height": ch,
            "rms_reprojection_px": calib["rms_reprojection_px"],
            "holdout_cv_rms_px": calib["holdout_cv_rms_px"],
            "max_post_ba_param_drift": max_param_drift,
        },
        "sparse": sparse_diag,
        "scale_and_metric": metric_res,
        "dense": dense_diag,
        "acceptance_gates": gates,
    }

    (project_dir / "quality_report.json").write_text(json.dumps(report, indent=2) + "\n")
    write_markdown_report(project_dir / "quality_report.md", report)

    print(f"\nQuality report written to: {project_dir / 'quality_report.md'}")
    print(f"Camera poses JSON:         {project_dir / 'camera_poses.json'}")
    print(f"Sparse PLY:                {project_dir / 'sparse_metric.ply'}")
    if dense_diag:
        print(f"Consistent Dense PLY:      {dense_diag['dense_ply']} ({dense_diag['num_fused_dense_points']} pts)")
    print(f"Milestone gate status:     {'PASS' if milestone_passed else 'HOLD / INCOMPLETE'}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project_dir", type=Path, help="Sweep directory containing images/")
    parser.add_argument("--calib", type=Path, default=DEFAULT_CALIB, help="Path to calibration.json")
    parser.add_argument("--measured-bar-mm", type=float, default=None, help="Measured 100 mm bar length on ChArUco sheet")
    parser.add_argument(
        "--scale-span",
        type=Path,
        nargs="+",
        default=None,
        help="Optional JSON visual span(s) for metric scale if ChArUco board not in scene",
    )
    parser.add_argument(
        "--prefer-scale-span",
        action="store_true",
        help="Fit metric scale from --scale-span even if ChArUco board is visible",
    )
    parser.add_argument(
        "--check-span",
        type=Path,
        nargs="+",
        default=None,
        help="Independent JSON measured span(s) NOT used for scale fitting",
    )
    parser.add_argument(
        "--init-min-tri-angle",
        type=float,
        default=None,
        help="Optional explicit initial pair min triangulation angle in deg (default: stock COLMAP 16.0)",
    )
    parser.add_argument(
        "--with-dense",
        action="store_true",
        help="Also run optional CPU multi-view stereo depth consistency check (Stage 3 OpenMVS is deferred)",
    )
    parser.add_argument("--skip-dense", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--min-consistent-pairs", type=int, default=2, help="Min agreeing stereo pairs for --with-dense")
    args = parser.parse_args()
    return run_pipeline(args)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as exc:
        print(f"Reconstruction ended: {exc}", file=sys.stderr)
        raise SystemExit(2)
