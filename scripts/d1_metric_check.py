#!/Users/francis/Robotics/Mobile-robotics/Agibot-d1-ultra-w/.venv/bin/python
"""Standalone metric scale-fitting and independent distance error check for D1 sparse models.

Anchors a PyCOLMAP sparse reconstruction to meters purely from visual observations
(either multi-view ChArUco board corners in the scene or designated `--scale-span`
reference measurements), enforces strict disjointness between scale-fitting features
and independent `--check-span` validation spans, exports `sparse_aligned/`,
`sparse_metric.ply`, `camera_poses.json`, and `metric_validation.json`, and updates
the project quality report if present.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shutil
import sys
import cv2
import numpy as np
import pycolmap

import d1_calibrate as calib_mod

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CALIB = ROOT / "d1-observations" / "calibration" / "calibration.json"

# Acceptance thresholds derived from D1 0.12 m clearance margin
MAX_INDEPENDENT_METRIC_ERR_M = 0.025  # <= 25 mm (~20% of 120 mm clearance margin)
MAX_INDEPENDENT_METRIC_REL_ERR = 0.04


def triangulate_rays_dlt(
    proj_mats: list[np.ndarray],
    norm_xy: list[np.ndarray],
) -> np.ndarray:
    """Linear DLT triangulation from normalized camera rays (x/z, y/z) and 3x4 [R|t] matrices."""
    rows = []
    for P, (nx, ny) in zip(proj_mats, norm_xy):
        rows.append(nx * P[2, :] - P[0, :])
        rows.append(ny * P[2, :] - P[1, :])
    A = np.asarray(rows, dtype=np.float64)
    _, _, vt = np.linalg.svd(A)
    X_h = vt[-1]
    if abs(float(X_h[3])) <= 1e-12:
        return np.full(3, np.nan, dtype=np.float64)
    return X_h[:3] / X_h[3]


def triangulate_pixel_observations(
    rec: pycolmap.Reconstruction,
    obs_by_image_name: dict[str, tuple[float, float] | list[float]],
    max_reproj_px: float = 2.5,
) -> dict | None:
    """Triangulate one 3D point from >=2 named images in `rec` and verify reprojection & angle."""
    name_to_img = {img.name: img for img in rec.images.values() if img.has_pose}
    proj_mats: list[np.ndarray] = []
    norm_rays: list[np.ndarray] = []
    centers: list[np.ndarray] = []
    used_imgs: list[tuple[pycolmap.Image, np.ndarray]] = []

    for img_name, uv in obs_by_image_name.items():
        if img_name not in name_to_img:
            continue
        img = name_to_img[img_name]
        cam = rec.camera(img.camera_id)
        pt_2d = np.array([[float(uv[0]), float(uv[1])]], dtype=np.float64)
        ray = cam.cam_from_img(pt_2d)
        if ray is None or len(ray) == 0 or not np.all(np.isfinite(ray)):
            continue
        P = img.cam_from_world().matrix()
        proj_mats.append(P)
        norm_rays.append(ray[0])
        centers.append(np.asarray(img.projection_center(), dtype=np.float64).reshape(3))
        used_imgs.append((img, np.array([float(uv[0]), float(uv[1])], dtype=np.float64)))

    if len(proj_mats) < 2:
        return None

    xyz = triangulate_rays_dlt(proj_mats, norm_rays)
    if not np.all(np.isfinite(xyz)):
        return None

    errors_px: list[float] = []
    for img, uv in used_imgs:
        cam = rec.camera(img.camera_id)
        P = img.cam_from_world().matrix()
        x_cam = P[:, :3] @ xyz + P[:, 3]
        if x_cam[2] <= 1e-4:
            return None
        proj = cam.img_from_cam(x_cam.reshape(1, 3))
        if proj is None or len(proj) == 0:
            return None
        errors_px.append(float(np.linalg.norm(proj[0] - uv)))

    mean_err = float(np.mean(errors_px))
    if mean_err > max_reproj_px:
        return None

    max_angle_deg = 0.0
    for i in range(len(centers)):
        for j in range(i + 1, len(centers)):
            ang = pycolmap.calculate_triangulation_angle(
                centers[i].reshape(3, 1),
                centers[j].reshape(3, 1),
                xyz.reshape(3, 1),
            )
            max_angle_deg = max(max_angle_deg, math.degrees(float(ang)))

    return {
        "xyz": xyz,
        "mean_reproj_px": mean_err,
        "max_reproj_px": float(np.max(errors_px)),
        "max_tri_angle_deg": max_angle_deg,
        "num_views": len(used_imgs),
    }


def umeyama_sim3d(src: np.ndarray, tgt: np.ndarray) -> pycolmap.Sim3d | None:
    """Closed-form Umeyama similarity transform tgt ≈ scale * R @ src + t.

    Works for BOTH planar (rank-2, e.g. flat ChArUco board) and 3D (rank-3) point sets,
    enforcing det(R) = +1, then wraps into a rank-3 pycolmap.Sim3d.
    """
    if len(src) < 3 or src.shape != tgt.shape:
        return None
    mu_s = src.mean(axis=0)
    mu_t = tgt.mean(axis=0)
    ds = src - mu_s
    dt = tgt - mu_t
    var_s = float(np.mean(np.sum(ds ** 2, axis=1)))
    if var_s <= 1e-12:
        return None
    cov = (dt.T @ ds) / len(src)
    U, S, Vt = np.linalg.svd(cov)
    d = np.ones(3, dtype=np.float64)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        d[2] = -1.0
    R = U @ np.diag(d) @ Vt
    scale = float(np.sum(S * d) / var_s)
    if not math.isfinite(scale) or scale <= 0:
        return None
    t = mu_t - scale * (R @ mu_s)

    basis_src = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    basis_tgt = scale * (basis_src @ R.T) + t
    return pycolmap.estimate_sim3d(basis_src, basis_tgt)


def detect_board_scale_anchor(
    rec: pycolmap.Reconstruction,
    images_dir: Path,
    calib_dir: Path,
    measured_bar_mm: float | None = None,
    board_overrides: dict | None = None,
) -> dict | None:
    """Detect ChArUco corners across registered sweep views to anchor metric scale purely visually."""
    spec_file = calib_dir / "board_spec.json"
    has_overrides = any(v is not None for v in (board_overrides or {}).values())
    if not spec_file.is_file() and not has_overrides:
        return None

    _, board, detector = calib_mod.load_board_config(
        calib_dir, measured_bar_mm=measured_bar_mm, board_overrides=board_overrides
    )
    board_corners_3d = board.getChessboardCorners()  # (N, 3) in meters

    corner_obs: dict[int, dict[str, tuple[float, float]]] = {}
    all_detected_pixels: dict[str, list[tuple[float, float]]] = {}

    for img in rec.images.values():
        if not img.has_pose:
            continue
        fpath = images_dir / img.name
        bgr = cv2.imread(str(fpath), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        c_corners, c_ids, _, _ = detector.detectBoard(gray)
        if c_corners is None or c_ids is None:
            continue
        for pt, cid in zip(c_corners.reshape(-1, 2), c_ids.flatten()):
            uv = (float(pt[0]), float(pt[1]))
            corner_obs.setdefault(int(cid), {})[img.name] = uv
            all_detected_pixels.setdefault(img.name, []).append(uv)

    src_colmap: list[np.ndarray] = []
    tgt_metric: list[np.ndarray] = []
    used_cids: list[int] = []
    reproj_list: list[float] = []
    angle_list: list[float] = []

    for cid, obs in sorted(corner_obs.items()):
        if len(obs) < 2:
            continue
        tri = triangulate_pixel_observations(rec, obs, max_reproj_px=2.0)
        if tri is None or tri["max_tri_angle_deg"] < 1.0:
            continue
        src_colmap.append(tri["xyz"])
        tgt_metric.append(board_corners_3d[cid].astype(np.float64))
        used_cids.append(cid)
        reproj_list.append(tri["mean_reproj_px"])
        angle_list.append(tri["max_tri_angle_deg"])

    if len(src_colmap) < 4:
        return None

    src_arr = np.asarray(src_colmap, dtype=np.float64)
    tgt_arr = np.asarray(tgt_metric, dtype=np.float64)

    # Require non-collinear (rank-2) board corners so 3D rigid orientation + scale is well-posed
    xy_board = tgt_arr[:, :2]
    if np.linalg.matrix_rank(xy_board - xy_board.mean(axis=0), tol=1e-4) < 2:
        return None

    sim3 = umeyama_sim3d(src_arr, tgt_arr)
    if sim3 is None or not math.isfinite(sim3.scale) or sim3.scale <= 0:
        return None

    R_s = sim3.matrix()[:, :3]  # includes scale
    t_s = sim3.matrix()[:, 3]
    aligned_all = (src_arr @ R_s.T) + t_s
    fit_residuals_m = np.linalg.norm(aligned_all - tgt_arr, axis=1)

    # Leave-one-corner-out internal board cross-validation (self-consistency check; NOT independent object check)
    loo_errors_m: list[float] = []
    if len(src_arr) >= 6:
        for hold_i in range(len(src_arr)):
            mask = [k for k in range(len(src_arr)) if k != hold_i]
            sub_xy = tgt_arr[mask, :2]
            if np.linalg.matrix_rank(sub_xy - sub_xy.mean(axis=0), tol=1e-4) < 2:
                continue
            sim_loo = umeyama_sim3d(src_arr[mask], tgt_arr[mask])
            if sim_loo is not None:
                pred_i = (src_arr[hold_i] @ sim_loo.matrix()[:, :3].T) + sim_loo.matrix()[:, 3]
                loo_errors_m.append(float(np.linalg.norm(pred_i - tgt_arr[hold_i])))

    loo_rms_m = float(np.sqrt(np.mean(np.square(loo_errors_m)))) if loo_errors_m else None

    return {
        "method": "charuco_multi_view_sim3",
        "scale_factor": float(sim3.scale),
        "sim3": sim3,
        "board_pixel_observations": all_detected_pixels,
        "num_board_corners_triangulated": len(src_arr),
        "num_corners_used_for_fit": len(src_arr),
        "corner_ids_used": used_cids,
        "fit_rms_m": round(float(np.sqrt(np.mean(fit_residuals_m ** 2))), 5),
        "leave_one_corner_out_rms_m": round(loo_rms_m, 5) if loo_rms_m is not None else None,
        "mean_corner_reproj_px": round(float(np.mean(reproj_list)), 4),
        "median_corner_tri_angle_deg": round(float(np.median(angle_list)), 3),
    }


def load_span_specs(paths: list[Path] | Path | None) -> list[dict]:
    if paths is None:
        return []
    path_list = [paths] if isinstance(paths, Path) else list(paths)
    specs: list[dict] = []
    for p in path_list:
        raw = json.loads(p.read_text())
        items = raw if isinstance(raw, list) else [raw]
        for item in items:
            item_copy = dict(item)
            item_copy["_source_file"] = str(p.resolve())
            specs.append(item_copy)
    return specs


def evaluate_visual_span(rec: pycolmap.Reconstruction, span_spec: dict) -> dict:
    """Evaluate a 2-endpoint visual span JSON on `rec`."""
    name = str(span_spec.get("name", "span"))
    tri_a = triangulate_pixel_observations(rec, span_spec["point_a"], max_reproj_px=2.5)
    tri_b = triangulate_pixel_observations(rec, span_spec["point_b"], max_reproj_px=2.5)
    if tri_a is None or tri_b is None:
        raise RuntimeError(
            f"Could not triangulate visual span {name!r} within 2.5 px reprojection threshold"
        )
    dist_rec = float(np.linalg.norm(tri_b["xyz"] - tri_a["xyz"]))
    measured_m = float(span_spec["measured_m"])
    if measured_m <= 0 or dist_rec <= 1e-9:
        raise RuntimeError(f"Invalid distance for visual span {name!r}: measured={measured_m}, rec={dist_rec}")
    abs_err = abs(dist_rec - measured_m)
    return {
        "name": name,
        "measured_m": round(measured_m, 6),
        "reconstructed_distance": round(dist_rec, 6),
        "abs_error_m": round(abs_err, 6),
        "abs_error_mm": round(abs_err * 1000.0, 3),
        "rel_error": round(abs_err / measured_m, 6),
        "point_a_xyz": [round(float(v), 6) for v in tri_a["xyz"].tolist()],
        "point_b_xyz": [round(float(v), 6) for v in tri_b["xyz"].tolist()],
        "min_endpoint_tri_angle_deg": round(min(tri_a["max_tri_angle_deg"], tri_b["max_tri_angle_deg"]), 3),
        "max_endpoint_reproj_px": round(max(tri_a["mean_reproj_px"], tri_b["mean_reproj_px"]), 4),
    }


def verify_check_span_independence(
    check_specs: list[dict],
    scale_specs: list[dict],
    board_pixels: dict[str, list[tuple[float, float]]] | None,
    min_pixel_separation: float = 10.0,
) -> None:
    """Ensure independent metric check spans are strictly disjoint from scale-fitting data."""
    scale_names = {str(s.get("name", "")).strip().lower() for s in scale_specs if s.get("name")}
    scale_files = {s.get("_source_file") for s in scale_specs if s.get("_source_file")}

    scale_pixels: dict[str, list[tuple[float, float]]] = {}
    for s in scale_specs:
        for key in ("point_a", "point_b"):
            for img_name, uv in s.get(key, {}).items():
                scale_pixels.setdefault(img_name, []).append((float(uv[0]), float(uv[1])))
    if board_pixels:
        for img_name, pts in board_pixels.items():
            scale_pixels.setdefault(img_name, []).extend(pts)

    for chk in check_specs:
        cname = str(chk.get("name", "")).strip()
        if chk.get("_source_file") and chk.get("_source_file") in scale_files:
            raise ValueError(
                f"Independent check span {cname!r} comes from the exact same file used for --scale-span!"
            )
        if cname.lower() in scale_names:
            raise ValueError(
                f"Independent check span {cname!r} has the same name as a --scale-span used for scale fitting!"
            )
        for key in ("point_a", "point_b"):
            for img_name, uv in chk.get(key, {}).items():
                ux, uy = float(uv[0]), float(uv[1])
                for sx, sy in scale_pixels.get(img_name, []):
                    if math.hypot(ux - sx, uy - sy) < min_pixel_separation:
                        raise ValueError(
                            f"Independent check span {cname!r} endpoint ({ux:.1f}, {uy:.1f}) in {img_name} "
                            f"overlaps within {min_pixel_separation:.1f} px of a scale-fitting feature ({sx:.1f}, {sy:.1f})!"
                        )


def align_to_nominal_camera_frame(rec: pycolmap.Reconstruction) -> str | None:
    """Rotate/translate metric reconstruction (unit scale=1.0) so the first nominal camera is at origin
    with robot-aligned axes: +X forward (camera +Z), +Y left (camera -X), +Z up (camera -Y).
    """
    candidates = sorted(
        [img for img in rec.images.values() if img.has_pose],
        key=lambda im: (0 if "nominal_start" in im.name else 1, im.name),
    )
    if not candidates:
        return None
    ref = candidates[0]
    T_cw = ref.cam_from_world().matrix()  # 3x4: X_cam = R_cw X_w + t_cw
    R_cw = T_cw[:, :3]
    t_cw = T_cw[:, 3]

    # Robot axes from optical camera axes: X_rob = Z_cam, Y_rob = -X_cam, Z_rob = -Y_cam
    M_rob_cam = np.array([
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ], dtype=np.float64)

    R_rw = M_rob_cam @ R_cw
    t_rw = M_rob_cam @ t_cw

    pts_w = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    pts_r = (pts_w @ R_rw.T) + t_rw
    sim_align = pycolmap.estimate_sim3d(pts_w, pts_r)
    if sim_align is not None:
        rec.transform(sim_align)
    return ref.name


def export_poses_and_ply(rec: pycolmap.Reconstruction, project_dir: Path) -> tuple[Path, Path]:
    metric_sparse_dir = project_dir / "sparse_aligned"
    if metric_sparse_dir.exists():
        shutil.rmtree(metric_sparse_dir)
    metric_sparse_dir.mkdir(parents=True, exist_ok=True)
    rec.write(metric_sparse_dir)

    sparse_ply = project_dir / "sparse_metric.ply"
    rec.export_PLY(sparse_ply)

    poses_out = []
    for img in sorted(rec.images.values(), key=lambda im: im.name):
        if not img.has_pose:
            continue
        T_cw = img.cam_from_world().matrix()
        c_w = np.asarray(img.projection_center(), dtype=np.float64).reshape(3)
        poses_out.append({
            "image": img.name,
            "camera_center_world": [round(float(x), 6) for x in c_w.tolist()],
            "cam_from_world_3x4": [[round(float(v), 6) for v in row] for row in T_cw.tolist()],
        })
    poses_path = project_dir / "camera_poses.json"
    poses_path.write_text(json.dumps(poses_out, indent=2) + "\n")
    return sparse_ply, poses_path


def fit_scale_and_check_independent(
    rec: pycolmap.Reconstruction,
    project_dir: Path,
    images_dir: Path,
    calib_path: Path,
    measured_bar_mm: float | None = None,
    scale_span_paths: list[Path] | Path | None = None,
    check_span_paths: list[Path] | Path | None = None,
    prefer_scale_span: bool = False,
    board_overrides: dict | None = None,
) -> dict:
    scale_specs = load_span_specs(scale_span_paths)
    check_specs = load_span_specs(check_span_paths)

    scale_method = "unscaled"
    is_metric = False
    scale_factor_applied = 1.0
    board_anchor = None
    scale_span_fit = None
    board_pixels = None

    if not prefer_scale_span:
        board_anchor = detect_board_scale_anchor(
            rec, images_dir, calib_path.parent, measured_bar_mm=measured_bar_mm, board_overrides=board_overrides
        )

    if board_anchor is not None:
        board_pixels = board_anchor.pop("board_pixel_observations", None)
        sim3 = board_anchor.pop("sim3")
        scale_factor_applied = float(sim3.scale)
        rec.transform(sim3)
        ref_frame_image = align_to_nominal_camera_frame(rec)
        is_metric = True
        scale_method = "charuco_board_in_scene"
    elif scale_specs:
        unscaled_evals = [evaluate_visual_span(rec, sp) for sp in scale_specs]
        d_rec = np.array([e["reconstructed_distance"] for e in unscaled_evals], dtype=np.float64)
        d_meas = np.array([e["measured_m"] for e in unscaled_evals], dtype=np.float64)
        # Least-squares metric scale factor: min_s sum_i (s * d_rec_i - d_meas_i)^2
        scale_factor_applied = float(np.sum(d_rec * d_meas) / np.sum(d_rec ** 2))
        pts_w = np.eye(4, 3, dtype=np.float64)
        sim_s = pycolmap.estimate_sim3d(pts_w, pts_w * scale_factor_applied)
        if sim_s is None:
            raise RuntimeError("Failed to construct scale Sim3d")
        rec.transform(sim_s)
        ref_frame_image = align_to_nominal_camera_frame(rec)
        is_metric = True
        names = ",".join(e["name"] for e in unscaled_evals)
        scale_method = f"visual_reference_span:{names}"
        post_fit_evals = [evaluate_visual_span(rec, sp) for sp in scale_specs]
        fit_errs = [e["abs_error_m"] for e in post_fit_evals]
        scale_span_fit = {
            "num_scale_spans": len(post_fit_evals),
            "scale_factor": round(scale_factor_applied, 6),
            "fit_rms_m": round(float(np.sqrt(np.mean(np.square(fit_errs)))), 6),
            "spans": post_fit_evals,
        }
    else:
        ref_frame_image = align_to_nominal_camera_frame(rec)

    if check_specs:
        verify_check_span_independence(
            check_specs=check_specs,
            scale_specs=scale_specs if scale_span_fit is not None else [],
            board_pixels=board_pixels if board_anchor is not None else None,
        )

    independent_checks: list[dict] = []
    for chk_spec in check_specs:
        chk_res = evaluate_visual_span(rec, chk_spec)
        chk_res["within_gate"] = bool(
            is_metric and (
                chk_res["abs_error_m"] <= MAX_INDEPENDENT_METRIC_ERR_M
                or chk_res["rel_error"] <= MAX_INDEPENDENT_METRIC_REL_ERR
            )
        )
        independent_checks.append(chk_res)

    indep_summary = None
    if independent_checks:
        abs_errs = [c["abs_error_m"] for c in independent_checks]
        rel_errs = [c["rel_error"] for c in independent_checks]
        indep_summary = {
            "num_independent_spans": len(independent_checks),
            "rms_abs_error_m": round(float(np.sqrt(np.mean(np.square(abs_errs)))), 6),
            "rms_abs_error_mm": round(float(np.sqrt(np.mean(np.square(abs_errs)))) * 1000.0, 3),
            "max_abs_error_m": round(float(max(abs_errs)), 6),
            "max_abs_error_mm": round(float(max(abs_errs)) * 1000.0, 3),
            "max_rel_error": round(float(max(rel_errs)), 6),
            "all_passed": bool(is_metric and all(c["within_gate"] for c in independent_checks)),
        }

    export_poses_and_ply(rec, project_dir)

    result = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "is_metric_scaled": is_metric,
        "scale_method": scale_method,
        "applied_scale_factor": round(scale_factor_applied, 6),
        "reference_camera_frame_image": ref_frame_image,
        "board_anchor": board_anchor,
        "scale_span_fit": scale_span_fit,
        "independent_checks": independent_checks,
        "independent_summary": indep_summary,
    }
    (project_dir / "metric_validation.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def load_best_unscaled_sparse(project_dir: Path, submodel_id: int | None = None) -> tuple[int, pycolmap.Reconstruction]:
    sparse_root = project_dir / "sparse"
    if not sparse_root.is_dir():
        raise RuntimeError(f"Sparse reconstruction directory not found: {sparse_root}")
    if submodel_id is not None:
        sub_dir = sparse_root / str(submodel_id)
        if not sub_dir.is_dir():
            raise RuntimeError(f"Requested submodel directory not found: {sub_dir}")
        return submodel_id, pycolmap.Reconstruction(sub_dir)

    candidates: list[tuple[int, pycolmap.Reconstruction]] = []
    for child in sorted(sparse_root.iterdir()):
        if child.is_dir() and child.name.isdigit():
            candidates.append((int(child.name), pycolmap.Reconstruction(child)))
    if not candidates:
        raise RuntimeError(f"No PyCOLMAP submodels found under {sparse_root}")
    best_id, best_rec = max(candidates, key=lambda kv: (kv[1].num_reg_images(), kv[1].num_points3D()))
    return best_id, best_rec


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project_dir", type=Path, help="Sweep project directory containing images/ and sparse/")
    parser.add_argument("--calib", type=Path, default=DEFAULT_CALIB, help="Path to calibration.json")
    parser.add_argument("--submodel-id", type=int, default=None, help="Specific sparse/<id> submodel (default: largest)")
    parser.add_argument("--measured-bar-mm", type=float, default=None, help="Measured 100 mm check bar on ChArUco board")
    parser.add_argument(
        "--scale-span",
        type=Path,
        nargs="+",
        default=None,
        help="One or more JSON visual reference span files used to fit metric scale",
    )
    parser.add_argument(
        "--prefer-scale-span",
        action="store_true",
        help="Fit scale from --scale-span even if a ChArUco board is visible in the scene",
    )
    parser.add_argument(
        "--check-span",
        type=Path,
        nargs="+",
        default=None,
        help="One or more independent JSON measured span files NOT used for scale fitting",
    )
    args = parser.parse_args()

    project_dir = args.project_dir.resolve()
    images_dir = project_dir / "images"
    if not images_dir.is_dir():
        raise RuntimeError(f"Images directory missing: {images_dir}")
    if not args.calib.is_file():
        raise RuntimeError(f"Calibration file missing: {args.calib}")

    sub_id, rec = load_best_unscaled_sparse(project_dir, args.submodel_id)
    res = fit_scale_and_check_independent(
        rec=rec,
        project_dir=project_dir,
        images_dir=images_dir,
        calib_path=args.calib.resolve(),
        measured_bar_mm=args.measured_bar_mm,
        scale_span_paths=args.scale_span,
        check_span_paths=args.check_span,
        prefer_scale_span=args.prefer_scale_span,
    )

    # Refresh quality_report.json / quality_report.md if d1_reconstruct has already been run
    report_json = project_dir / "quality_report.json"
    if report_json.is_file():
        import d1_reconstruct as recon_mod

        calib = json.loads(args.calib.read_text())
        focal_px = float(calib["colmap_camera_params"][0])
        report = json.loads(report_json.read_text())
        image_count = int(report.get("num_input_images", rec.num_reg_images()))
        sparse_diag = recon_mod.compute_sparse_diagnostics(
            rec,
            focal_px=focal_px,
            scaled_metric=res["is_metric_scaled"],
            width=int(calib["image_width"]),
            height=int(calib["image_height"]),
        )
        report["selected_submodel_id"] = sub_id
        report["sparse"] = sparse_diag
        report["scale_and_metric"] = res
        gates = recon_mod.evaluate_acceptance_gates(sparse_diag, res, image_count)
        report["acceptance_gates"] = gates
        report["milestone_passed"] = all(g["passed"] for g in gates.values())
        report_json.write_text(json.dumps(report, indent=2) + "\n")
        recon_mod.write_markdown_report(project_dir / "quality_report.md", report)

    print(f"Metric scale status: {res['is_metric_scaled']} (method={res['scale_method']}, factor={res['applied_scale_factor']:.6f})")
    if res["board_anchor"]:
        ba = res["board_anchor"]
        print(f"  ChArUco corners fit: {ba['num_board_corners_triangulated']} corners, 3D RMS = {ba['fit_rms_m']*1000:.2f} mm")
    if res["scale_span_fit"]:
        sf = res["scale_span_fit"]
        print(f"  Scale span fit: {sf['num_scale_spans']} span(s), fit RMS = {sf['fit_rms_m']*1000:.2f} mm")
    for chk in res["independent_checks"]:
        print(
            f"  Independent check {chk['name']!r}: measured={chk['measured_m']:.4f} m, "
            f"reconstructed={chk['reconstructed_distance']:.4f} m, "
            f"error={chk['abs_error_mm']:.2f} mm ({chk['rel_error']*100:.2f}%) -> "
            f"{'PASS' if chk['within_gate'] else 'FAIL'}"
        )
    print(f"Saved metric validation -> {project_dir / 'metric_validation.json'}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, ValueError, OSError) as exc:
        print(f"Metric check ended: {exc}", file=sys.stderr)
        raise SystemExit(2)
