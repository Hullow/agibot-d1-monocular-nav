#!/Users/francis/Robotics/Mobile-robotics/Agibot-d1-ultra-w/.venv/bin/python
"""Standalone D1 Ultra-W native-resolution camera capture utility (SDK closed).

Reuses the verified RTSP TCP transport (`rtsp://192.168.234.1:8554/test`) without
any downscaling (preserving full native 1920x1080 frames), probes stream codec and
timing metadata via ffprobe, verifies frame freshness when capturing >=2 frames, and
writes original frames plus `capture_metadata.json` (timestamps, durations, SHA-256).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import cv2

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_ROOT = ROOT / "d1-observations"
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


def probe_video_source(source: str) -> dict:
    ffprobe = find_bin("ffprobe")
    is_rtsp = source.startswith("rtsp://")
    transport = ["-rtsp_transport", "tcp", "-timeout", "4000000"] if is_rtsp else []
    cmd = [
        ffprobe,
        "-v", "error",
        *transport,
        "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,profile,width,height,pix_fmt,r_frame_rate,avg_frame_rate",
        "-of", "json",
        source,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=12)
    if res.returncode != 0:
        err = res.stderr.strip() or "ffprobe failed"
        raise RuntimeError(f"Could not probe video source {source}: {err}")
    payload = json.loads(res.stdout)
    streams = payload.get("streams") or []
    if not streams:
        raise RuntimeError(f"No video stream reported by ffprobe for {source}")
    s = streams[0]
    return {
        "source": source,
        "is_rtsp": is_rtsp,
        "probed_at_utc": datetime.now(timezone.utc).isoformat(),
        "codec_name": s.get("codec_name"),
        "profile": s.get("profile"),
        "width": int(s["width"]),
        "height": int(s["height"]),
        "pix_fmt": s.get("pix_fmt"),
        "r_frame_rate": s.get("r_frame_rate"),
        "avg_frame_rate": s.get("avg_frame_rate"),
    }


def capture_native_frame(source: str, dest: Path, seek_seconds: float | None = None) -> dict:
    """Capture a single unscaled native-resolution frame via FFmpeg and return frame metadata."""
    ffmpeg = find_bin("ffmpeg")
    is_rtsp = source.startswith("rtsp://")
    transport = [
        "-rtsp_transport", "tcp",
        "-timeout", "4000000",
        "-fflags", "nobuffer",
        "-flags", "low_delay",
    ] if is_rtsp else []
    seek_args = ["-ss", f"{seek_seconds:.3f}"] if (seek_seconds is not None and not is_rtsp) else []
    quality_args = ["-q:v", "1"] if dest.suffix.lower() in (".jpg", ".jpeg") else []

    cmd = [
        ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-loglevel", "error",
        "-y",
        *transport,
        *seek_args,
        "-i", source,
        "-map", "0:v:0",
        "-an",
        "-sn",
        "-frames:v", "1",
        *quality_args,
        "-f", "image2",
        "-update", "1",
        str(dest),
    ]
    t0_mono = time.monotonic()
    started_utc = datetime.now(timezone.utc).isoformat()
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=12)
    dt_s = time.monotonic() - t0_mono
    completed_utc = datetime.now(timezone.utc).isoformat()

    if res.returncode != 0 or not dest.is_file() or dest.stat().st_size == 0:
        dest.unlink(missing_ok=True)
        err = res.stderr.strip() or "No frame written by FFmpeg"
        raise RuntimeError(f"Native frame capture failed: {err}")

    raw_bytes = dest.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    img = cv2.imread(str(dest), cv2.IMREAD_COLOR)
    if img is None:
        dest.unlink(missing_ok=True)
        raise RuntimeError(f"Captured image {dest} could not be decoded by OpenCV")
    h, w = img.shape[:2]

    return {
        "file": dest.name,
        "width": int(w),
        "height": int(h),
        "size_bytes": len(raw_bytes),
        "sha256": sha256,
        "started_at_utc": started_utc,
        "captured_at_utc": completed_utc,
        "capture_duration_s": round(dt_s, 4),
        "ffmpeg_flags": cmd[1:-1],
    }


def capture_sequence(
    source: str,
    out_dir: Path,
    count: int = 2,
    interval_s: float = 0.5,
    fmt: str = "png",
    prefix: str = "frame",
    require_distinct: bool = True,
) -> dict:
    if count < 1:
        raise ValueError("--count must be >= 1")
    if fmt not in ("png", "jpg"):
        raise ValueError("--format must be 'png' or 'jpg'")

    stream_meta = probe_video_source(source)
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    frames_meta: list[dict] = []
    t_seq0 = time.monotonic()

    for idx in range(count):
        if idx > 0 and interval_s > 0 and stream_meta["is_rtsp"]:
            time.sleep(interval_s)
        dest = images_dir / f"{prefix}_{idx:03d}.{fmt}"
        seek_s = (idx * interval_s) if not stream_meta["is_rtsp"] else None
        rec = capture_native_frame(source, dest, seek_seconds=seek_s)
        rec["index"] = idx
        rec["sequence_elapsed_s"] = round(time.monotonic() - t_seq0, 4)
        if (rec["width"], rec["height"]) != (stream_meta["width"], stream_meta["height"]):
            raise RuntimeError(
                f"Frame resolution {rec['width']}x{rec['height']} does not match "
                f"probed native stream {stream_meta['width']}x{stream_meta['height']}"
            )
        frames_meta.append(rec)

    hashes = {f["sha256"] for f in frames_meta}
    distinct_ok = len(hashes) > 1 if count >= 2 else True
    if count >= 2 and require_distinct and not distinct_ok:
        raise RuntimeError(
            "Captured frames are byte-identical; stream freshness could not be established"
        )

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "sdk_connected": False,
        "native_unscaled": True,
        "stream": stream_meta,
        "requested_count": count,
        "interval_s": interval_s,
        "format": fmt,
        "freshness_verified": distinct_ok if count >= 2 else None,
        "frames": frames_meta,
    }
    meta_path = out_dir / "capture_metadata.json"
    meta_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        "--rtsp",
        dest="source",
        default=DEFAULT_RTSP,
        help=f"RTSP stream URL or video source (default: {DEFAULT_RTSP})",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output session directory (default: d1-observations/native-YYYYMMDD-HHMMSS)",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=2,
        help="Number of native-resolution frames to capture (default: 2)",
    )
    parser.add_argument(
        "--interval-s",
        type=float,
        default=0.5,
        help="Interval in seconds between frames (default: 0.5)",
    )
    parser.add_argument(
        "--format",
        choices=("png", "jpg"),
        default="png",
        help="Saved image format without scaling (default: png lossless)",
    )
    parser.add_argument(
        "--prefix",
        default="frame",
        help="Filename prefix inside <out-dir>/images/ (default: frame)",
    )
    parser.add_argument(
        "--allow-identical",
        action="store_true",
        help="Do not fail if consecutive frames are byte-identical (e.g. static file test)",
    )
    args = parser.parse_args()

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = (args.out_dir or (DEFAULT_OUT_ROOT / f"native-{stamp}")).resolve()

    manifest = capture_sequence(
        source=args.source,
        out_dir=out_dir,
        count=args.count,
        interval_s=args.interval_s,
        fmt=args.format,
        prefix=args.prefix,
        require_distinct=not args.allow_identical,
    )
    s = manifest["stream"]
    print(
        f"Captured {len(manifest['frames'])} native frame(s) at "
        f"{s['width']}x{s['height']} ({s.get('codec_name')}, {s.get('r_frame_rate')} fps):"
    )
    for rec in manifest["frames"]:
        print(f"  {out_dir / 'images' / rec['file']} ({rec['capture_duration_s']:.2f} s)")
    print(f"Metadata: {out_dir / 'capture_metadata.json'}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as exc:
        print(f"Capture ended: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(2)
