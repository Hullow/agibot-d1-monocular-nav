#!/Users/francis/Robotics/Mobile-robotics/Agibot-d1-ultra-w/.venv/bin/python
"""Generate a ready-to-print A4 ChArUco calibration board PDF + spec JSON,
or register an existing measured rigid physical ChArUco board specification.

Default A4 sheet uses 254.0 DPI (exactly 10.0 pixels/mm) so every chessboard square
(36.0 mm = 360 px), every 5x5+border ArUco marker (28.0 mm = 280 px = 7 * 40 px),
the 100.0 mm verification ruler (1000 px), and the ISO A4 landscape page
(297.0 mm x 210.0 mm = 2970 x 2100 px) have zero subpixel rounding or resampling error.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = ROOT / "d1-observations" / "calibration"

# Exact integer-pixel geometry at 254.0 DPI (10 px / mm)
DPI = 254.0
PX_PER_MM = DPI / 25.4  # 10.0 exact
A4_WIDTH_MM = 297.0
A4_HEIGHT_MM = 210.0

DICT_NAME = "DICT_5X5_100"
SQUARES_X = 7
SQUARES_Y = 5
SQUARE_LENGTH_MM = 36.0
MARKER_LENGTH_MM = 28.0
SCALE_BAR_MM = 100.0


def validate_board_params(
    dict_name: str,
    squares_x: int,
    squares_y: int,
    square_length_m: float,
    marker_length_m: float,
) -> int:
    if not hasattr(cv2.aruco, dict_name) or not dict_name.startswith("DICT_"):
        valid = sorted(k for k in dir(cv2.aruco) if k.startswith("DICT_"))
        raise ValueError(f"Unknown OpenCV ArUco dictionary {dict_name!r}. Valid options: {', '.join(valid)}")
    if squares_x < 3 or squares_y < 3:
        raise ValueError(f"ChArUco board requires squares_x >= 3 and squares_y >= 3 (got {squares_x}x{squares_y})")
    if not (0.005 <= square_length_m <= 0.500):
        raise ValueError(f"square_length_m={square_length_m} outside plausible range [0.005, 0.500] m")
    if not (0.003 <= marker_length_m < square_length_m):
        raise ValueError(
            f"marker_length_m ({marker_length_m}) must be positive and strictly smaller than "
            f"square_length_m ({square_length_m})"
        )
    return int(getattr(cv2.aruco, dict_name))


def build_board(
    dict_name: str = DICT_NAME,
    squares_x: int = SQUARES_X,
    squares_y: int = SQUARES_Y,
    square_length_m: float = SQUARE_LENGTH_MM / 1000.0,
    marker_length_m: float = MARKER_LENGTH_MM / 1000.0,
) -> tuple[cv2.aruco.Dictionary, cv2.aruco.CharucoBoard]:
    dict_id = validate_board_params(dict_name, squares_x, squares_y, square_length_m, marker_length_m)
    dictionary = cv2.aruco.getPredefinedDictionary(dict_id)
    board = cv2.aruco.CharucoBoard(
        (int(squares_x), int(squares_y)),
        float(square_length_m),
        float(marker_length_m),
        dictionary,
    )
    return dictionary, board


def write_custom_board_spec(
    out_dir: Path,
    dict_name: str,
    squares_x: int,
    squares_y: int,
    square_length_m: float,
    marker_length_m: float,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    validate_board_params(dict_name, squares_x, squares_y, square_length_m, marker_length_m)
    spec = {
        "dictionary": dict_name,
        "squares_x": int(squares_x),
        "squares_y": int(squares_y),
        "interior_corners_count": (int(squares_x) - 1) * (int(squares_y) - 1),
        "square_length_m": float(square_length_m),
        "marker_length_m": float(marker_length_m),
        "nominal_square_mm": round(float(square_length_m) * 1000.0, 4),
        "nominal_marker_mm": round(float(marker_length_m) * 1000.0, 4),
        "source": "custom_measured_board",
    }
    spec_path = out_dir / "board_spec.json"
    spec_path.write_text(json.dumps(spec, indent=2) + "\n")
    return spec


def generate_a4_sheet(
    out_dir: Path,
    dict_name: str = DICT_NAME,
    squares_x: int = SQUARES_X,
    squares_y: int = SQUARES_Y,
    square_length_mm: float = SQUARE_LENGTH_MM,
    marker_length_mm: float = MARKER_LENGTH_MM,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    _, board = build_board(
        dict_name=dict_name,
        squares_x=squares_x,
        squares_y=squares_y,
        square_length_m=square_length_mm / 1000.0,
        marker_length_m=marker_length_mm / 1000.0,
    )

    page_w = round(A4_WIDTH_MM * PX_PER_MM)   # 2970 px
    page_h = round(A4_HEIGHT_MM * PX_PER_MM)  # 2100 px
    board_w = round(squares_x * square_length_mm * PX_PER_MM)
    board_h = round(squares_y * square_length_mm * PX_PER_MM)
    if board_w > page_w - 160 or board_h > page_h - 240:
        raise ValueError(
            f"Board {squares_x * square_length_mm:.1f}x{squares_y * square_length_mm:.1f} mm "
            f"exceeds printable A4 landscape area with ruler margins; use --spec-only for large physical boards."
        )

    canvas = np.full((page_h, page_w), 255, dtype=np.uint8)
    board_img = board.generateImage((board_w, board_h), marginSize=0, borderBits=1)
    x0 = (page_w - board_w) // 2
    y0 = 100
    canvas[y0 : y0 + board_h, x0 : x0 + board_w] = board_img

    cv2.rectangle(canvas, (x0 - 30, y0 - 30), (x0 + board_w + 30, y0 + board_h + 30), 180, 2)

    bar_px = round(SCALE_BAR_MM * PX_PER_MM)
    bar_x0 = x0
    bar_y = y0 + board_h + 95
    cv2.line(canvas, (bar_x0, bar_y), (bar_x0 + bar_px, bar_y), 0, 4)
    for mm in range(0, 101, 10):
        tx = bar_x0 + round(mm * PX_PER_MM)
        tick_h = 22 if mm in (0, 50, 100) else 12
        thick = 3 if mm in (0, 50, 100) else 2
        cv2.line(canvas, (tx, bar_y - tick_h), (tx, bar_y + tick_h), 0, thick)

    cv2.putText(canvas, "0", (bar_x0 - 8, bar_y + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.75, 0, 2, cv2.LINE_AA)
    cv2.putText(canvas, "50 mm", (bar_x0 + 465, bar_y + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.75, 0, 2, cv2.LINE_AA)
    cv2.putText(
        canvas,
        "100.0 mm CHECK BAR",
        (bar_x0 + bar_px - 90, bar_y + 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        0,
        2,
        cv2.LINE_AA,
    )

    label_x = bar_x0 + bar_px + 220
    cv2.putText(
        canvas,
        f"D1 ChArUco {squares_x}x{squares_y} | {dict_name} | Square={square_length_mm:.1f}mm Marker={marker_length_mm:.1f}mm",
        (label_x, bar_y - 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        0,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "Print A4 Landscape at 100% / Actual Size (NO Fit-to-Page). Mount flat on rigid backing.",
        (label_x, bar_y + 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        40,
        2,
        cv2.LINE_AA,
    )

    pdf_path = out_dir / "charuco_board_a4.pdf"
    png_path = out_dir / "charuco_board_a4.png"
    spec_path = out_dir / "board_spec.json"

    pil_img = Image.fromarray(canvas, mode="L")
    pil_img.save(png_path, format="PNG", dpi=(DPI, DPI))
    pil_img.save(pdf_path, format="PDF", resolution=DPI)

    spec = {
        "dictionary": dict_name,
        "squares_x": int(squares_x),
        "squares_y": int(squares_y),
        "interior_corners_count": (int(squares_x) - 1) * (int(squares_y) - 1),
        "square_length_m": float(square_length_mm) / 1000.0,
        "marker_length_m": float(marker_length_mm) / 1000.0,
        "nominal_square_mm": float(square_length_mm),
        "nominal_marker_mm": float(marker_length_mm),
        "nominal_scale_bar_mm": SCALE_BAR_MM,
        "page_format": "ISO A4 Landscape (297.0 mm x 210.0 mm)",
        "dpi": DPI,
        "pdf_path": str(pdf_path),
        "png_path": str(png_path),
        "source": "generated_a4_sheet",
    }
    spec_path.write_text(json.dumps(spec, indent=2) + "\n")
    return spec


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory")
    parser.add_argument("--dictionary", default=DICT_NAME, help=f"OpenCV ArUco dictionary (default: {DICT_NAME})")
    parser.add_argument("--squares-x", type=int, default=SQUARES_X, help=f"Squares along X (default: {SQUARES_X})")
    parser.add_argument("--squares-y", type=int, default=SQUARES_Y, help=f"Squares along Y (default: {SQUARES_Y})")
    parser.add_argument(
        "--square-length-m",
        type=float,
        default=SQUARE_LENGTH_MM / 1000.0,
        help=f"Exact square side length in meters (default: {SQUARE_LENGTH_MM / 1000.0:.4f})",
    )
    parser.add_argument(
        "--marker-length-m",
        type=float,
        default=MARKER_LENGTH_MM / 1000.0,
        help=f"Exact ArUco marker side length in meters (default: {MARKER_LENGTH_MM / 1000.0:.4f})",
    )
    parser.add_argument(
        "--spec-only",
        action="store_true",
        help="Write board_spec.json for an existing physical rigid board without generating A4 PDF/PNG",
    )
    args = parser.parse_args()

    if args.spec_only:
        spec = write_custom_board_spec(
            out_dir=args.out_dir,
            dict_name=args.dictionary,
            squares_x=args.squares_x,
            squares_y=args.squares_y,
            square_length_m=args.square_length_m,
            marker_length_m=args.marker_length_m,
        )
        print(f"Saved custom physical ChArUco board spec -> {args.out_dir / 'board_spec.json'}")
    else:
        spec = generate_a4_sheet(
            out_dir=args.out_dir,
            dict_name=args.dictionary,
            squares_x=args.squares_x,
            squares_y=args.squares_y,
            square_length_mm=args.square_length_m * 1000.0,
            marker_length_mm=args.marker_length_m * 1000.0,
        )
        print("Generated printable A4 ChArUco board:")
        print(f"  PDF:  {spec['pdf_path']}")
        print(f"  PNG:  {spec['png_path']}")
        print(f"  Spec: {args.out_dir / 'board_spec.json'}")
    print(
        f"  Layout: {spec['squares_x']}x{spec['squares_y']} ({spec['dictionary']}), "
        f"square={spec['square_length_m']:.5f} m, marker={spec['marker_length_m']:.5f} m"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
