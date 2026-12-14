#!/usr/bin/env python3
"""Save one JPEG from the D1 robot camera in the current directory."""

from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys
import tempfile

CAMERA = "rtsp://192.168.234.1:8554/test"


def main():
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    try:
        fd, filename = tempfile.mkstemp(prefix=f"d1-{stamp}-", suffix=".jpg", dir=Path.cwd())
    except OSError as exc:
        print(f"Could not create photo in the current directory: {exc}", file=sys.stderr)
        return 1
    os.close(fd)
    photo = Path(filename)
    saved = False
    try:
        result = subprocess.run(
            ["ffmpeg", "-nostdin", "-loglevel", "error", "-y",
             "-rtsp_transport", "tcp", "-timeout", "3000000", "-i", CAMERA,
             "-map", "0:v:0", "-frames:v", "1", "-f", "image2", "-update", "1", str(photo)],
            capture_output=True, text=True, timeout=12,
        )
        if result.returncode != 0 or photo.stat().st_size == 0:
            raise RuntimeError(result.stderr.strip() or "No JPEG frame was captured")
        saved = True
    except FileNotFoundError as exc:
        print(f"Capture failed: {exc}", file=sys.stderr)
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
        print(f"Capture failed: {exc}", file=sys.stderr)
    finally:
        if not saved:
            photo.unlink(missing_ok=True)
    if saved:
        print(photo)
    return 0 if saved else 1


if __name__ == "__main__":
    sys.exit(main())
