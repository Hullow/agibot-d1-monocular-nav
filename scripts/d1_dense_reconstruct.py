#!/usr/bin/env python3
"""
Stage 3 Dense Reconstruction (OpenMVS) for the AgiBot D1 Ultra-W
camera-only photogrammetry pipeline.

Takes a validated Stage 2 sweep directory (e.g. d1-observations/sweep-20261212-160543)
containing `images/` and `sparse_aligned/` (or `sparse/0`), undistorts images with
COLMAP `image_undistorter`, converts to OpenMVS via `InterfaceCOLMAP`, runs
`DensifyPointCloud` and `ReconstructMesh` (and optionally `RefineMesh`), and writes
metric-coordinate outputs and Stage 3 diagnostics under `<sweep_dir>/dense/`:
  - `scene.mvs`
  - `scene_dense.mvs` / `scene_dense.ply`
  - `scene_dense_mesh.ply`
  - `dense_projection_check.png` (visual sparse vs dense projection on reference view)
  - `dense_report.json`
  - `dense_report.md`
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pycolmap

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OPENMVS_BIN_DIR = REPO_ROOT / "openMVS" / "build" / "bin"


def find_colmap_bin(explicit: str | None = None) -> str:
    if explicit:
        p = Path(explicit)
        if p.exists():
            return str(p)
        raise FileNotFoundError(f"Specified COLMAP binary not found: {explicit}")
    for candidate in ("/opt/homebrew/bin/colmap", "/usr/local/bin/colmap", shutil.which("colmap")):
        if candidate and Path(candidate).exists():
            return str(candidate)
    raise FileNotFoundError("Could not locate `colmap` binary (checked /opt/homebrew/bin/colmap and PATH).")


def find_openmvs_bin(name: str, bin_dir: Path) -> str:
    candidate = bin_dir / name
    if candidate.exists():
        return str(candidate)
    in_path = shutil.which(name)
    if in_path:
        return in_path
    raise FileNotFoundError(f"Could not locate OpenMVS binary `{name}` in {bin_dir} or PATH.")


def run_step(
    label: str,
    cmd: list[str],
    log_path: Path,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
) -> float:
    print(f"[Stage 3] {label}: {' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    elapsed = time.perf_counter() - t0
    log_path.write_text(proc.stdout or "", encoding="utf-8")
    if proc.returncode != 0:
        tail = "\n".join((proc.stdout or "").splitlines()[-40:])
        raise RuntimeError(
            f"Step `{label}` failed with exit code {proc.returncode} after {elapsed:.2f}s.\n"
            f"Log: {log_path}\n--- tail ---\n{tail}"
        )
    print(f"[Stage 3] {label} completed in {elapsed:.2f}s (log: {log_path.name})", flush=True)
    return elapsed


_PLY_TYPE_MAP: dict[str, tuple[str, int]] = {
    "char": ("b", 1),
    "int8": ("b", 1),
    "uchar": ("B", 1),
    "uint8": ("B", 1),
    "short": ("h", 2),
    "int16": ("h", 2),
    "ushort": ("H", 2),
    "uint16": ("H", 2),
    "int": ("i", 4),
    "int32": ("i", 4),
    "uint": ("I", 4),
    "uint32": ("I", 4),
    "float": ("f", 4),
    "float32": ("f", 4),
    "double": ("d", 8),
    "float64": ("d", 8),
}


def read_ply_geometry(ply_path: Path) -> dict[str, Any]:
    """
    Fast pure-Python + NumPy PLY reader for binary_little_endian and ascii PLY files.
    Returns vertex coordinates (N, 3) float64, optional RGB (N, 3) uint8, and face count.
    """
    with ply_path.open("rb") as f:
        fmt = None
        elements: list[dict[str, Any]] = []
        current_elem: dict[str, Any] | None = None
        while True:
            raw_line = f.readline()
            if not raw_line:
                raise ValueError(f"Unexpected EOF in PLY header: {ply_path}")
            line = raw_line.decode("ascii", errors="replace").strip()
            if line == "end_header":
                break
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "format":
                fmt = parts[1]
            elif parts[0] == "element":
                current_elem = {"name": parts[1], "count": int(parts[2]), "properties": []}
                elements.append(current_elem)
            elif parts[0] == "property" and current_elem is not None:
                if parts[1] == "list":
                    current_elem["properties"].append(("list", parts[2], parts[3], parts[4]))
                else:
                    current_elem["properties"].append(("scalar", parts[1], parts[2]))

        vertex_elem = next((e for e in elements if e["name"] == "vertex"), None)
        face_elem = next((e for e in elements if e["name"] == "face"), None)
        num_vertices = vertex_elem["count"] if vertex_elem else 0
        num_faces = face_elem["count"] if face_elem else 0

        xyz = np.empty((0, 3), dtype=np.float64)
        rgb: np.ndarray | None = None

        if vertex_elem is None or num_vertices == 0:
            return {"xyz": xyz, "rgb": rgb, "num_vertices": 0, "num_faces": num_faces}

        if fmt == "binary_little_endian":
            has_list_prop = any(p[0] == "list" for p in vertex_elem["properties"])
            for e in elements:
                if e["name"] == "vertex":
                    if not has_list_prop:
                        np_fields = []
                        for prop in vertex_elem["properties"]:
                            _, ptype, pname = prop
                            code, _ = _PLY_TYPE_MAP[ptype]
                            np_fields.append((pname, "<" + code))
                        vdtype = np.dtype(np_fields)
                        data = np.fromfile(f, dtype=vdtype, count=num_vertices)
                        xyz = np.column_stack([data["x"], data["y"], data["z"]]).astype(np.float64)
                        if all(k in data.dtype.names for k in ("red", "green", "blue")):
                            rgb = np.column_stack([data["red"], data["green"], data["blue"]]).astype(np.uint8)
                    else:
                        # Handle variable-length list properties on vertex (e.g. OpenMVS view_indices/view_weights)
                        buf = memoryview(f.read())
                        offset = 0
                        # Group leading scalar properties before the first list property
                        leading_scalars: list[tuple[str, str]] = []
                        trailing_props: list[tuple] = []
                        seen_list = False
                        for prop in vertex_elem["properties"]:
                            if not seen_list and prop[0] == "scalar":
                                leading_scalars.append((prop[2], prop[1]))
                            else:
                                seen_list = True
                                trailing_props.append(prop)
                        lead_fmt = "<" + "".join(_PLY_TYPE_MAP[t][0] for _, t in leading_scalars)
                        lead_struct = struct.Struct(lead_fmt)
                        lead_names = [n for n, _ in leading_scalars]
                        ix, iy, iz = lead_names.index("x"), lead_names.index("y"), lead_names.index("z")
                        has_rgb = all(k in lead_names for k in ("red", "green", "blue"))
                        ir = lead_names.index("red") if has_rgb else -1
                        ig = lead_names.index("green") if has_rgb else -1
                        ib = lead_names.index("blue") if has_rgb else -1

                        # Precompute step descriptors for trailing properties
                        trail_steps: list[tuple[str, Any, int]] = []
                        for prop in trailing_props:
                            if prop[0] == "scalar":
                                _, ptype, _ = prop
                                _, sz = _PLY_TYPE_MAP[ptype]
                                trail_steps.append(("skip", None, sz))
                            else:
                                _, cnt_type, val_type, _ = prop
                                cnt_code, cnt_sz = _PLY_TYPE_MAP[cnt_type]
                                _, val_sz = _PLY_TYPE_MAP[val_type]
                                trail_steps.append(("list", struct.Struct("<" + cnt_code), val_sz))

                        pts = np.empty((num_vertices, 3), dtype=np.float64)
                        cols = np.empty((num_vertices, 3), dtype=np.uint8) if has_rgb else None
                        unpack_lead = lead_struct.unpack_from
                        lead_sz = lead_struct.size
                        for i in range(num_vertices):
                            vals = unpack_lead(buf, offset)
                            offset += lead_sz
                            pts[i, 0] = vals[ix]
                            pts[i, 1] = vals[iy]
                            pts[i, 2] = vals[iz]
                            if cols is not None:
                                cols[i, 0] = vals[ir]
                                cols[i, 1] = vals[ig]
                                cols[i, 2] = vals[ib]
                            for kind, st, sz in trail_steps:
                                if kind == "skip":
                                    offset += sz
                                else:
                                    cnt = st.unpack_from(buf, offset)[0]
                                    offset += st.size + cnt * sz
                        xyz = pts
                        rgb = cols
                    break
                else:
                    for prop in e["properties"]:
                        if prop[0] != "scalar":
                            raise ValueError(f"Cannot skip list element {e['name']} before vertex")
                    elem_size = sum(_PLY_TYPE_MAP[p[1]][1] for p in e["properties"])
                    f.seek(elem_size * e["count"], os.SEEK_CUR)
        elif fmt == "ascii":
            pnames = [p[2] for p in vertex_elem["properties"] if p[0] == "scalar"]
            ix, iy, iz = pnames.index("x"), pnames.index("y"), pnames.index("z")
            has_rgb = all(k in pnames for k in ("red", "green", "blue"))
            if has_rgb:
                ir, ig, ib = pnames.index("red"), pnames.index("green"), pnames.index("blue")
            pts = np.empty((num_vertices, 3), dtype=np.float64)
            cols = np.empty((num_vertices, 3), dtype=np.uint8) if has_rgb else None
            for i in range(num_vertices):
                toks = f.readline().decode("ascii").split()
                pts[i, 0] = float(toks[ix])
                pts[i, 1] = float(toks[iy])
                pts[i, 2] = float(toks[iz])
                if cols is not None:
                    cols[i, 0] = int(toks[ir])
                    cols[i, 1] = int(toks[ig])
                    cols[i, 2] = int(toks[ib])
            xyz = pts
            rgb = cols
        else:
            raise ValueError(f"Unsupported PLY format `{fmt}` in {ply_path}")

    return {
        "xyz": xyz,
        "rgb": rgb,
        "num_vertices": int(len(xyz)),
        "num_faces": int(num_faces),
    }


def bbox_summary(xyz: np.ndarray) -> dict[str, Any]:
    if len(xyz) == 0:
        return {"min_m": None, "max_m": None, "extent_m": None, "p02_m": None, "p98_m": None, "robust_extent_m": None}
    mn = np.min(xyz, axis=0)
    mx = np.max(xyz, axis=0)
    p02 = np.percentile(xyz, 2, axis=0)
    p98 = np.percentile(xyz, 98, axis=0)
    return {
        "min_m": [round(float(v), 4) for v in mn],
        "max_m": [round(float(v), 4) for v in mx],
        "extent_m": [round(float(v), 4) for v in (mx - mn)],
        "p02_m": [round(float(v), 4) for v in p02],
        "p98_m": [round(float(v), 4) for v in p98],
        "robust_extent_m": [round(float(v), 4) for v in (p98 - p02)],
    }


def project_points_to_image(
    xyz: np.ndarray,
    cam: pycolmap.Camera,
    img: pycolmap.Image,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Project world 3D points into a registered COLMAP camera.
    Returns (uv_valid (M, 2), mask_valid (N,)).
    """
    if len(xyz) == 0:
        return np.empty((0, 2), dtype=np.float64), np.zeros((0,), dtype=bool)
    P = img.cam_from_world().matrix()
    x_cam = xyz @ P[:, :3].T + P[:, 3]
    in_front = x_cam[:, 2] > 0.05
    if not np.any(in_front):
        return np.empty((0, 2), dtype=np.float64), np.zeros((len(xyz),), dtype=bool)

    idx_front = np.nonzero(in_front)[0]
    proj = cam.img_from_cam(x_cam[idx_front])
    if proj is None or len(proj) == 0:
        return np.empty((0, 2), dtype=np.float64), np.zeros((len(xyz),), dtype=bool)
    uv = np.asarray(proj, dtype=np.float64)
    in_bounds = (
        np.isfinite(uv[:, 0])
        & np.isfinite(uv[:, 1])
        & (uv[:, 0] >= 0.0)
        & (uv[:, 0] < float(cam.width))
        & (uv[:, 1] >= 0.0)
        & (uv[:, 1] < float(cam.height))
    )
    mask = np.zeros((len(xyz),), dtype=bool)
    mask[idx_front[in_bounds]] = True
    return uv[in_bounds], mask


def compute_coverage_diagnostics(
    rec: pycolmap.Reconstruction,
    dense_xyz: np.ndarray,
    sparse_xyz: np.ndarray,
    is_metric: bool,
    metric_validation_path: Path | None,
) -> dict[str, Any]:
    """
    Compare dense vs sparse coverage using the exact same 12x8 (lower-half 12x4) grid
    and foreground (+X in [0.30, 2.50] m) definitions as Stage 2 `d1_reconstruct.py`.
    """
    grid_nx, grid_ny = 12, 8
    sparse_lower_voids: list[float] = []
    dense_lower_voids: list[float] = []
    sparse_lower_counts: list[int] = []
    dense_lower_counts: list[int] = []
    per_view: list[dict[str, Any]] = []

    for img in sorted(rec.images.values(), key=lambda im: im.name):
        if not img.has_pose:
            continue
        cam = rec.camera(img.camera_id)
        w, h = float(cam.width), float(cam.height)

        uv_s, _ = project_points_to_image(sparse_xyz, cam, img)
        uv_d, _ = project_points_to_image(dense_xyz, cam, img)

        def grid_stats(uv: np.ndarray) -> tuple[float, int, float]:
            if len(uv) == 0:
                return 1.0, 0, 1.0
            gx = np.clip((uv[:, 0] / w * grid_nx).astype(int), 0, grid_nx - 1)
            gy = np.clip((uv[:, 1] / h * grid_ny).astype(int), 0, grid_ny - 1)
            grid = np.zeros((grid_ny, grid_nx), dtype=int)
            np.add.at(grid, (gy, gx), 1)
            lower = grid[grid_ny // 2 :, :]
            return float(np.mean(lower == 0)), int(np.sum(lower)), float(np.mean(grid == 0))

        s_lower_void, s_lower_cnt, s_all_void = grid_stats(uv_s)
        d_lower_void, d_lower_cnt, d_all_void = grid_stats(uv_d)

        sparse_lower_voids.append(s_lower_void)
        dense_lower_voids.append(d_lower_void)
        sparse_lower_counts.append(s_lower_cnt)
        dense_lower_counts.append(d_lower_cnt)

        per_view.append({
            "image": img.name,
            "sparse_projected_total": int(len(uv_s)),
            "dense_projected_total": int(len(uv_d)),
            "sparse_lower_half_points": s_lower_cnt,
            "dense_lower_half_points": d_lower_cnt,
            "sparse_lower_half_void_fraction": round(s_lower_void, 4),
            "dense_lower_half_void_fraction": round(d_lower_void, 4),
            "dense_all_cells_void_fraction": round(d_all_void, 4),
        })

    # Foreground (+X in [0.30, 2.50] m in robot-aligned frame)
    fg_stats: dict[str, Any] = {}
    if is_metric and len(sparse_xyz) > 0 and len(dense_xyz) > 0:
        s_fg = sparse_xyz[(sparse_xyz[:, 0] >= 0.30) & (sparse_xyz[:, 0] <= 2.50)]
        d_fg = dense_xyz[(dense_xyz[:, 0] >= 0.30) & (dense_xyz[:, 0] <= 2.50)]
        fg_stats = {
            "sparse_foreground_points_0p3_to_2p5m": int(len(s_fg)),
            "dense_foreground_points_0p3_to_2p5m": int(len(d_fg)),
            "foreground_density_multiplier": round(float(len(d_fg) / max(1, len(s_fg))), 1),
            "dense_foreground_bbox": bbox_summary(d_fg),
        }

    # Optional white-box local density check using metric_validation.json endpoints
    white_box_local: dict[str, Any] | None = None
    if is_metric and metric_validation_path and metric_validation_path.exists():
        mv = json.loads(metric_validation_path.read_text(encoding="utf-8"))
        for chk in mv.get("independent_checks", []):
            if "point_a_xyz" in chk and "point_b_xyz" in chk:
                pa = np.asarray(chk["point_a_xyz"], dtype=np.float64)
                pb = np.asarray(chk["point_b_xyz"], dtype=np.float64)
                center = 0.5 * (pa + pb)
                radius = 0.25
                s_near = int(np.sum(np.linalg.norm(sparse_xyz - center, axis=1) <= radius)) if len(sparse_xyz) else 0
                d_near = int(np.sum(np.linalg.norm(dense_xyz - center, axis=1) <= radius)) if len(dense_xyz) else 0
                white_box_local = {
                    "target_name": chk.get("name", "reference_span"),
                    "center_xyz_m": [round(float(v), 4) for v in center],
                    "radius_m": radius,
                    "sparse_points_within_radius": s_near,
                    "dense_points_within_radius": d_near,
                    "density_multiplier": round(float(d_near / max(1, s_near)), 1),
                }
                break

    mean_s_void = float(np.mean(sparse_lower_voids)) if sparse_lower_voids else 1.0
    mean_d_void = float(np.mean(dense_lower_voids)) if dense_lower_voids else 1.0
    mean_s_lower = float(np.mean(sparse_lower_counts)) if sparse_lower_counts else 0.0
    mean_d_lower = float(np.mean(dense_lower_counts)) if dense_lower_counts else 0.0

    return {
        "mean_sparse_lower_half_void_fraction": round(mean_s_void, 4),
        "mean_dense_lower_half_void_fraction": round(mean_d_void, 4),
        "lower_half_void_reduction_abs": round(mean_s_void - mean_d_void, 4),
        "mean_sparse_lower_half_points_per_view": round(mean_s_lower, 1),
        "mean_dense_lower_half_points_per_view": round(mean_d_lower, 1),
        "lower_half_density_multiplier": round(mean_d_lower / max(1.0, mean_s_lower), 1),
        "foreground": fg_stats,
        "reference_object_local_density": white_box_local,
        "per_view": per_view,
    }


def render_projection_comparison(
    rec: pycolmap.Reconstruction,
    images_dir: Path,
    sparse_xyz: np.ndarray,
    dense_xyz: np.ndarray,
    out_path: Path,
) -> str | None:
    """
    Render a side-by-side comparison (left: sparse points, right: dense points)
    projected onto the nominal start view (or first registered view) for visual inspection.
    """
    ref_img = next((im for im in rec.images.values() if im.has_pose and "nominal_start" in im.name), None)
    if ref_img is None:
        ref_img = next((im for im in sorted(rec.images.values(), key=lambda x: x.name) if im.has_pose), None)
    if ref_img is None:
        return None
    img_path = images_dir / ref_img.name
    if not img_path.exists():
        return None
    bgr = cv2.imread(str(img_path))
    if bgr is None:
        return None

    cam = rec.camera(ref_img.camera_id)
    uv_s, mask_s = project_points_to_image(sparse_xyz, cam, ref_img)
    uv_d, mask_d = project_points_to_image(dense_xyz, cam, ref_img)

    # Darken background slightly so projected points pop clearly
    left = (bgr.astype(np.float32) * 0.55).astype(np.uint8)
    right = (bgr.astype(np.float32) * 0.55).astype(np.uint8)

    # Color by forward depth (+X) in [0.4, 2.5] m using TURBO colormap
    def depth_colors(xyz_sub: np.ndarray) -> np.ndarray:
        if len(xyz_sub) == 0:
            return np.empty((0, 3), dtype=np.uint8)
        d_norm = np.clip((xyz_sub[:, 0] - 0.4) / (2.5 - 0.4), 0.0, 1.0)
        gray = (d_norm * 255.0).astype(np.uint8).reshape(-1, 1)
        return cv2.applyColorMap(gray, cv2.COLORMAP_TURBO).reshape(-1, 3)

    cols_s = depth_colors(sparse_xyz[mask_s])
    for (u, v), c in zip(uv_s.astype(int), cols_s):
        cv2.circle(left, (int(u), int(v)), 3, (int(c[0]), int(c[1]), int(c[2])), -1)

    cols_d = depth_colors(dense_xyz[mask_d])
    # Draw dense points directly onto pixel buffer for speed
    if len(uv_d) > 0:
        # Sort far-to-near so nearer points draw on top
        order = np.argsort(-dense_xyz[mask_d][:, 0])
        u_d = uv_d[order, 0].astype(int)
        v_d = uv_d[order, 1].astype(int)
        c_d = cols_d[order]
        right[v_d, u_d] = c_d

    # Draw horizontal midline indicating lower-half obstacle zone
    mid_y = bgr.shape[0] // 2
    cv2.line(left, (0, mid_y), (bgr.shape[1] - 1, mid_y), (220, 220, 220), 1, cv2.LINE_AA)
    cv2.line(right, (0, mid_y), (bgr.shape[1] - 1, mid_y), (220, 220, 220), 1, cv2.LINE_AA)

    cv2.putText(
        left,
        f"Stage 2 Sparse: {len(uv_s):,} pts ({ref_img.name})",
        (24, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        right,
        f"Stage 3 Dense: {len(uv_d):,} pts ({ref_img.name})",
        (24, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    # Downscale each half to 960x540 so side-by-side is 1920x540
    left_s = cv2.resize(left, (960, 540), interpolation=cv2.INTER_AREA)
    right_s = cv2.resize(right, (960, 540), interpolation=cv2.INTER_AREA)
    combined = np.hstack([left_s, right_s])
    cv2.imwrite(str(out_path), combined)
    return ref_img.name


def write_dense_markdown_report(path: Path, report: dict[str, Any]) -> None:
    rt = report["runtimes_seconds"]
    geo = report["geometry"]
    cov = report["coverage_vs_sparse"]
    fg = cov.get("foreground", {})
    obj = cov.get("reference_object_local_density")
    bb = geo["dense_pointcloud_bbox_m"]
    mbb = geo["mesh_bbox_m"]

    lines = [
        "# D1 Stage 3 Dense Reconstruction Report (OpenMVS)",
        "",
        f"- **Generated (UTC)**: `{report['generated_at_utc']}`",
        f"- **Sweep directory**: `{report['sweep_dir']}`",
        f"- **Input sparse model**: `{report['sparse_model_dir']}` (`metric_scaled={report['is_metric_scaled']}`)",
        f"- **Dense output directory**: `{report['dense_dir']}`",
        f"- **OpenMVS settings**: `resolution_level={report['openmvs_options']['resolution_level']}`, `gpu_device={report['openmvs_options']['gpu_device']}`, `number_views={report['openmvs_options']['number_views']}`, `number_views_fuse={report['openmvs_options']['number_views_fuse']}`",
        "",
        "## 1. Runtime Summary",
        f"- **COLMAP `image_undistorter`**: `{rt['colmap_image_undistorter_s']:.2f} s`",
        f"- **OpenMVS `InterfaceCOLMAP`**: `{rt['interface_colmap_s']:.2f} s`",
        f"- **OpenMVS `DensifyPointCloud`**: `{rt['densify_point_cloud_s']:.2f} s`",
        f"- **OpenMVS `ReconstructMesh`**: `{rt['reconstruct_mesh_s']:.2f} s`",
    ]
    if rt.get("refine_mesh_s") is not None:
        lines.append(f"- **OpenMVS `RefineMesh`**: `{rt['refine_mesh_s']:.2f} s`")
    lines.extend([
        f"- **Total Stage 3 runtime**: **`{rt['total_s']:.2f} s`**",
        "",
        "## 2. Geometry & Metric Bounding Box",
        f"- **Sparse 3D points**: `{geo['sparse_point_count']:,}`",
        f"- **Dense 3D points (`scene_dense.ply`)**: **`{geo['dense_point_count']:,}`** (`{geo['dense_to_sparse_ratio']:.1f}x` sparse)",
        f"- **Mesh (`scene_dense_mesh.ply`)**: **`{geo['mesh_vertex_count']:,}` vertices**, **`{geo['mesh_face_count']:,}` faces**",
        f"- **Dense point cloud bounding box (m)**: min `{bb['min_m']}`, max `{bb['max_m']}`, extent `{bb['extent_m']}`",
        f"- **Dense point cloud robust P02–P98 extent (m)**: `{bb['p02_m']}` to `{bb['p98_m']}` (span `{bb['robust_extent_m']}`)",
        f"- **Mesh bounding box (m)**: min `{mbb['min_m']}`, max `{mbb['max_m']}`, extent `{mbb['extent_m']}`",
        "",
        "## 3. Lower-Half & Foreground Coverage vs Sparse",
        f"- **Lower-half (12x4 cells) void fraction**: sparse `{cov['mean_sparse_lower_half_void_fraction'] * 100:.1f}%` -> dense **`{cov['mean_dense_lower_half_void_fraction'] * 100:.1f}%`** (reduction `{cov['lower_half_void_reduction_abs'] * 100:+.1f}` percentage points)",
        f"- **Mean lower-half projected points / view**: sparse `{cov['mean_sparse_lower_half_points_per_view']:,.1f}` -> dense **`{cov['mean_dense_lower_half_points_per_view']:,.1f}`** (`{cov['lower_half_density_multiplier']:.1f}x`)",
    ])
    if fg:
        lines.extend([
            f"- **Foreground (0.30–2.50 m forward +X) points**: sparse `{fg['sparse_foreground_points_0p3_to_2p5m']:,}` -> dense **`{fg['dense_foreground_points_0p3_to_2p5m']:,}`** (`{fg['foreground_density_multiplier']:.1f}x`)",
        ])
    if obj:
        lines.extend([
            f"- **Local density near `{obj['target_name']}` (r={obj['radius_m']} m around `{obj['center_xyz_m']}`)**: sparse `{obj['sparse_points_within_radius']:,}` -> dense **`{obj['dense_points_within_radius']:,}`** (`{obj['density_multiplier']:.1f}x`)",
        ])
    lines.extend([
        "",
        "## 4. Visual & Obstacle-Zone Notes",
        f"- **Projection comparison image**: `{report.get('projection_check_image')}` (left: Stage 2 sparse, right: Stage 3 dense, colored by forward depth +X in 0.4–2.5 m).",
        "- Inspect `dense_projection_check.png` and `scene_dense.ply` / `scene_dense_mesh.ply` to verify fine obstacle fidelity (chair legs, white box, equipment case) and remember that textureless/specular/occluded regions still require conservative clearance margins.",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Stage 3 Dense Reconstruction (OpenMVS) for AgiBot D1 photogrammetry sweeps."
    )
    parser.add_argument(
        "sweep_dir",
        type=Path,
        help="Path to a validated Stage 2 sweep directory (e.g. d1-observations/sweep-20261212-160543).",
    )
    parser.add_argument(
        "--openmvs-bin-dir",
        type=Path,
        default=DEFAULT_OPENMVS_BIN_DIR,
        help=f"Directory containing OpenMVS binaries (default: {DEFAULT_OPENMVS_BIN_DIR}).",
    )
    parser.add_argument(
        "--colmap-bin",
        type=str,
        default=None,
        help="Path to COLMAP binary (default: auto-detect /opt/homebrew/bin/colmap or PATH).",
    )
    parser.add_argument(
        "--resolution-level",
        type=int,
        default=1,
        help="OpenMVS DensifyPointCloud --resolution-level (0=full 1920x1080, 1=half 960x540; default: 1).",
    )
    parser.add_argument(
        "--number-views",
        type=int,
        default=5,
        help="OpenMVS DensifyPointCloud --number-views (default: 5).",
    )
    parser.add_argument(
        "--number-views-fuse",
        type=int,
        default=2,
        help="OpenMVS DensifyPointCloud --number-views-fuse (default: 2).",
    )
    parser.add_argument(
        "--gpu-device",
        type=str,
        default="-1",
        help="OpenMVS DensifyPointCloud --gpu-device (-1=best GPU/Metal, -2=CPU; default: -1).",
    )
    parser.add_argument(
        "--max-threads",
        type=int,
        default=0,
        help="Max threads for OpenMVS tools (0=all cores; default: 0).",
    )
    parser.add_argument(
        "--refine",
        action="store_true",
        help="Also run OpenMVS RefineMesh after ReconstructMesh.",
    )
    parser.add_argument(
        "--keep-dmaps",
        action="store_true",
        help="Keep intermediate .dmap depth map files (by default removed after fusion to save disk).",
    )
    args = parser.parse_args()

    sweep_dir = args.sweep_dir.resolve()
    images_dir = sweep_dir / "images"
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Missing images directory: {images_dir}")

    sparse_aligned = sweep_dir / "sparse_aligned"
    sparse_fallback = sweep_dir / "sparse" / "0"
    if sparse_aligned.is_dir():
        sparse_model_dir = sparse_aligned
        is_metric_scaled = True
    elif sparse_fallback.is_dir():
        sparse_model_dir = sparse_fallback
        is_metric_scaled = False
        print(
            "[Stage 3] WARNING: `sparse_aligned/` not found; falling back to unscaled `sparse/0`.",
            file=sys.stderr,
        )
    else:
        raise FileNotFoundError(
            f"Neither `{sparse_aligned}` nor `{sparse_fallback}` exists in {sweep_dir}."
        )

    colmap_bin = find_colmap_bin(args.colmap_bin)
    bin_dir = args.openmvs_bin_dir.resolve()
    iface_bin = find_openmvs_bin("InterfaceCOLMAP", bin_dir)
    densify_bin = find_openmvs_bin("DensifyPointCloud", bin_dir)
    reconstruct_bin = find_openmvs_bin("ReconstructMesh", bin_dir)
    refine_bin = find_openmvs_bin("RefineMesh", bin_dir) if args.refine else None

    dense_dir = sweep_dir / "dense"
    undist_dir = dense_dir / "colmap_undistorted"
    logs_dir = dense_dir / "logs"
    dense_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    if undist_dir.exists():
        shutil.rmtree(undist_dir)
    undist_dir.mkdir(parents=True, exist_ok=True)

    # Ensure OpenMVS shared libraries next to binaries are discoverable
    env = os.environ.copy()
    existing_dyld = env.get("DYLD_LIBRARY_PATH", "")
    env["DYLD_LIBRARY_PATH"] = f"{bin_dir}:{existing_dyld}" if existing_dyld else str(bin_dir)

    t_total_start = time.perf_counter()

    # Step 0.5: Filter near-duplicate views (< 5 mm baseline) in a temporary copy for MVS.
    # Near-zero-baseline pairs (e.g. soft-limit repeats ~0.25 mm apart) can trigger extreme
    # relative-scale estimates in OpenMVS CPU PatchMatch (>10,000x image resize OOM).
    mvs_sparse_dir = dense_dir / "sparse_for_mvs"
    if mvs_sparse_dir.exists():
        shutil.rmtree(mvs_sparse_dir)
    mvs_sparse_dir.mkdir(parents=True, exist_ok=True)
    rec_mvs = pycolmap.Reconstruction(str(sparse_model_dir))
    kept_centers: list[np.ndarray] = []
    dropped_names: list[str] = []
    for img_id in sorted(rec_mvs.images.keys(), key=lambda i: rec_mvs.images[i].name):
        img = rec_mvs.images[img_id]
        if not img.has_pose:
            continue
        c = np.asarray(img.projection_center(), dtype=np.float64)
        if any(float(np.linalg.norm(c - kc)) < 0.005 for kc in kept_centers):
            rec_mvs.deregister_frame(img.frame_id)
            dropped_names.append(img.name)
        else:
            kept_centers.append(c)
    if dropped_names:
        print(f"[Stage 3] Filtered {len(dropped_names)} near-duplicate view(s) (<5 mm baseline) for MVS: {dropped_names}")
    rec_mvs.write_binary(str(mvs_sparse_dir))

    # Clear any stale .dmap files from prior runs before densifying
    for stale_dmap in dense_dir.glob("*.dmap"):
        stale_dmap.unlink(missing_ok=True)

    # Step 1: COLMAP image_undistorter (FULL_OPENCV -> PINHOLE)
    t_undist = run_step(
        "COLMAP image_undistorter",
        [
            colmap_bin,
            "image_undistorter",
            "--image_path",
            str(images_dir),
            "--input_path",
            str(mvs_sparse_dir),
            "--output_path",
            str(undist_dir),
            "--output_type",
            "COLMAP",
        ],
        log_path=logs_dir / "01_colmap_image_undistorter.log",
        env=env,
    )

    # Step 2: OpenMVS InterfaceCOLMAP
    scene_mvs = dense_dir / "scene.mvs"
    t_iface = run_step(
        "OpenMVS InterfaceCOLMAP",
        [
            iface_bin,
            "-w",
            str(dense_dir),
            "-i",
            str(undist_dir),
            "--image-folder",
            str(undist_dir / "images"),
            "-o",
            str(scene_mvs),
            "--max-threads",
            str(args.max_threads),
        ],
        log_path=logs_dir / "02_interface_colmap.log",
        cwd=dense_dir,
        env=env,
    )

    # Step 3: OpenMVS DensifyPointCloud
    scene_dense_mvs = dense_dir / "scene_dense.mvs"
    scene_dense_ply = dense_dir / "scene_dense.ply"
    densify_cmd = [
        densify_bin,
        "-w",
        str(dense_dir),
        "-i",
        str(scene_mvs),
        "-o",
        str(scene_dense_mvs),
        "--resolution-level",
        str(args.resolution_level),
        "--number-views",
        str(args.number_views),
        "--number-views-fuse",
        str(args.number_views_fuse),
        "--gpu-device",
        str(args.gpu_device),
        "--tower-mode",
        "0",
        "--estimate-roi",
        "0",
        "--crop-to-roi",
        "0",
        "--remove-dmaps",
        "0" if args.keep_dmaps else "1",
        "--max-threads",
        str(args.max_threads),
    ]
    t_densify = run_step(
        "OpenMVS DensifyPointCloud",
        densify_cmd,
        log_path=logs_dir / "03_densify_point_cloud.log",
        cwd=dense_dir,
        env=env,
    )
    if not scene_dense_ply.exists():
        raise FileNotFoundError(f"Expected dense point cloud not produced: {scene_dense_ply}")

    # Step 4: OpenMVS ReconstructMesh
    scene_mesh_ply = dense_dir / "scene_dense_mesh.ply"
    t_mesh = run_step(
        "OpenMVS ReconstructMesh",
        [
            reconstruct_bin,
            "-w",
            str(dense_dir),
            "-i",
            str(scene_dense_mvs),
            "-o",
            str(scene_mesh_ply),
            "--crop-to-roi",
            "0",
            "--max-threads",
            str(args.max_threads),
        ],
        log_path=logs_dir / "04_reconstruct_mesh.log",
        cwd=dense_dir,
        env=env,
    )
    if not scene_mesh_ply.exists():
        raise FileNotFoundError(f"Expected dense mesh not produced: {scene_mesh_ply}")

    # Optional Step 5: OpenMVS RefineMesh
    t_refine: float | None = None
    scene_refined_ply = dense_dir / "scene_dense_mesh_refine.ply"
    if refine_bin is not None:
        t_refine = run_step(
            "OpenMVS RefineMesh",
            [
                refine_bin,
                "-w",
                str(dense_dir),
                "-i",
                str(dense_dir / "scene_dense_mesh.mvs"),
                "-m",
                str(scene_mesh_ply),
                "-o",
                str(scene_refined_ply),
                "--resolution-level",
                str(args.resolution_level),
                "--max-threads",
                str(args.max_threads),
            ],
            log_path=logs_dir / "05_refine_mesh.log",
            cwd=dense_dir,
            env=env,
        )

    t_total = time.perf_counter() - t_total_start

    # Compute Stage 3 quality metrics & coverage comparison
    print("[Stage 3] Computing dense geometry & coverage diagnostics...", flush=True)
    rec = pycolmap.Reconstruction(str(sparse_model_dir))
    sparse_xyz = np.asarray([pt.xyz for pt in rec.points3D.values()], dtype=np.float64)
    if sparse_xyz.ndim != 2:
        sparse_xyz = np.empty((0, 3), dtype=np.float64)

    dense_pc = read_ply_geometry(scene_dense_ply)
    mesh_geo = read_ply_geometry(scene_mesh_ply)

    metric_val_path = sweep_dir / "metric_validation.json"
    coverage = compute_coverage_diagnostics(
        rec=rec,
        dense_xyz=dense_pc["xyz"],
        sparse_xyz=sparse_xyz,
        is_metric=is_metric_scaled,
        metric_validation_path=metric_val_path if metric_val_path.exists() else None,
    )

    proj_check_path = dense_dir / "dense_projection_check.png"
    ref_view_used = render_projection_comparison(
        rec=rec,
        images_dir=images_dir,
        sparse_xyz=sparse_xyz,
        dense_xyz=dense_pc["xyz"],
        out_path=proj_check_path,
    )

    report: dict[str, Any] = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "sweep_dir": str(sweep_dir),
        "sparse_model_dir": str(sparse_model_dir),
        "dense_dir": str(dense_dir),
        "is_metric_scaled": is_metric_scaled,
        "outputs": {
            "scene_mvs": str(scene_mvs),
            "scene_dense_mvs": str(scene_dense_mvs),
            "scene_dense_ply": str(scene_dense_ply),
            "scene_dense_mesh_ply": str(scene_mesh_ply),
            "scene_dense_mesh_refine_ply": str(scene_refined_ply) if t_refine is not None else None,
            "projection_check_png": str(proj_check_path) if ref_view_used else None,
        },
        "projection_check_image": str(proj_check_path) if ref_view_used else None,
        "openmvs_options": {
            "openmvs_bin_dir": str(bin_dir),
            "resolution_level": args.resolution_level,
            "number_views": args.number_views,
            "number_views_fuse": args.number_views_fuse,
            "gpu_device": args.gpu_device,
            "max_threads": args.max_threads,
            "refine_mesh": bool(args.refine),
        },
        "runtimes_seconds": {
            "colmap_image_undistorter_s": round(t_undist, 3),
            "interface_colmap_s": round(t_iface, 3),
            "densify_point_cloud_s": round(t_densify, 3),
            "reconstruct_mesh_s": round(t_mesh, 3),
            "refine_mesh_s": round(t_refine, 3) if t_refine is not None else None,
            "total_s": round(t_total, 3),
        },
        "geometry": {
            "sparse_point_count": int(len(sparse_xyz)),
            "dense_point_count": dense_pc["num_vertices"],
            "dense_to_sparse_ratio": round(float(dense_pc["num_vertices"] / max(1, len(sparse_xyz))), 2),
            "mesh_vertex_count": mesh_geo["num_vertices"],
            "mesh_face_count": mesh_geo["num_faces"],
            "dense_pointcloud_bbox_m": bbox_summary(dense_pc["xyz"]),
            "mesh_bbox_m": bbox_summary(mesh_geo["xyz"]),
        },
        "coverage_vs_sparse": coverage,
    }

    report_json_path = dense_dir / "dense_report.json"
    report_md_path = dense_dir / "dense_report.md"
    report_json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_dense_markdown_report(report_md_path, report)

    print(
        f"[Stage 3] DONE in {t_total:.2f}s | "
        f"Dense points: {dense_pc['num_vertices']:,} ({report['geometry']['dense_to_sparse_ratio']:.1f}x sparse) | "
        f"Mesh: {mesh_geo['num_vertices']:,} verts, {mesh_geo['num_faces']:,} faces | "
        f"Lower-half void: {coverage['mean_sparse_lower_half_void_fraction']*100:.1f}% -> "
        f"{coverage['mean_dense_lower_half_void_fraction']*100:.1f}%",
        flush=True,
    )
    print(f"[Stage 3] Report: {report_md_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
