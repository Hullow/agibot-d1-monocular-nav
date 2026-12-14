#!/Users/francis/Robotics/Mobile-robotics/Agibot-d1-ultra-w/.venv/bin/python
"""Interactive 2-view pixel picker (or CLI coordinate writer) for metric reference / check spans.

Interactive GUI example:
  .venv/bin/python scripts/d1_measure_span.py d1-observations/sweep-YYYYMMDD-HHMMSS \
      --name case_width --measured-m 0.620

Non-interactive CLI example:
  .venv/bin/python scripts/d1_measure_span.py d1-observations/sweep-YYYYMMDD-HHMMSS \
      --name case_width --measured-m 0.620 \
      --coords pose_00_nominal_start.png:412.5,734.0:1188.2,731.5 \
               pose_04_down_04.png:408.1,762.4:1194.0,759.8
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import cv2


def pick_two_points(img_path: Path, span_name: str) -> tuple[list[float], list[float]]:
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Could not read {img_path}")

    points: list[list[float]] = []
    win = f"Click Point A then Point B for '{span_name}' in {img_path.name} (r=reset, Enter=confirm)"

    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 2:
            points.append([float(x), float(y)])

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)
    try:
        while True:
            vis = img.copy()
            labels = ("A", "B")
            for idx, (px, py) in enumerate(points):
                cv2.circle(vis, (int(px), int(py)), 7, (0, 255, 0), 2, cv2.LINE_AA)
                cv2.drawMarker(vis, (int(px), int(py)), (0, 0, 255), cv2.MARKER_CROSS, 18, 2)
                cv2.putText(
                    vis,
                    labels[idx],
                    (int(px) + 12, int(py) - 12),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 255, 0),
                    2,
                )
            if len(points) == 2:
                cv2.line(
                    vis,
                    (int(points[0][0]), int(points[0][1])),
                    (int(points[1][0]), int(points[1][1])),
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
            prompt = (
                "Click endpoint A" if len(points) == 0
                else ("Click endpoint B" if len(points) == 1 else "Press ENTER to save or 'r' to re-pick")
            )
            cv2.putText(vis, prompt, (30, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 230, 255), 2)
            cv2.imshow(win, vis)
            key = cv2.waitKey(20) & 0xFF
            if key == ord("r"):
                points.clear()
            elif key in (13, 10, 32) and len(points) == 2:
                return points[0], points[1]
            elif key in (27, ord("q")):
                raise RuntimeError("Span selection cancelled by user")
    finally:
        cv2.destroyWindow(win)


def parse_coord_spec(spec: str, images_dir: Path) -> tuple[str, list[float], list[float]]:
    parts = spec.split(":")
    if len(parts) != 3:
        raise ValueError(f"Expected <image_name>:<ax>,<ay>:<bx>,<by>, got {spec!r}")
    img_name, a_str, b_str = parts
    img_path = images_dir / img_name
    if not img_path.is_file():
        raise FileNotFoundError(f"Image {img_path} does not exist")
    ax, ay = [float(v) for v in a_str.split(",")]
    bx, by = [float(v) for v in b_str.split(",")]
    return img_name, [ax, ay], [bx, by]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("project_dir", type=Path, help="Sweep directory containing images/")
    parser.add_argument("--name", required=True, help="Short label, e.g. case_width or chair_front_legs")
    parser.add_argument("--measured-m", required=True, type=float, help="Tape-measured physical distance in meters")
    parser.add_argument(
        "--images",
        nargs="*",
        default=None,
        help="Specific image filenames inside images/ for GUI picking (default: first & middle)",
    )
    parser.add_argument(
        "--coords",
        nargs="+",
        default=None,
        help="Non-interactive per-image endpoint pixels: <image>:<ax>,<ay>:<bx>,<by> (>=2 images)",
    )
    parser.add_argument("--out", type=Path, default=None, help="Output JSON path (default: <project_dir>/check_<name>.json)")
    args = parser.parse_args()

    if not 0.02 <= args.measured_m <= 10.0:
        raise ValueError("--measured-m must be in meters (e.g., 0.620 for 62.0 cm)")

    images_dir = args.project_dir / "images"
    all_imgs = sorted([p for p in images_dir.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")])
    if len(all_imgs) < 2:
        raise RuntimeError(f"Need at least 2 images in {images_dir}")

    point_a: dict[str, list[float]] = {}
    point_b: dict[str, list[float]] = {}

    if args.coords:
        if len(args.coords) < 2:
            raise ValueError("--coords requires observations in at least 2 distinct images")
        for spec in args.coords:
            im_name, pa, pb = parse_coord_spec(spec, images_dir)
            point_a[im_name] = pa
            point_b[im_name] = pb
    else:
        if args.images:
            chosen = [images_dir / name for name in args.images]
        else:
            chosen = [all_imgs[0], all_imgs[len(all_imgs) // 2]]
        for img_path in chosen:
            pa, pb = pick_two_points(img_path, args.name)
            point_a[img_path.name] = pa
            point_b[img_path.name] = pb

    out_path = args.out or (args.project_dir / f"check_{args.name}.json")
    payload = {
        "name": args.name,
        "measured_m": args.measured_m,
        "point_a": point_a,
        "point_b": point_b,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Saved visual span -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
