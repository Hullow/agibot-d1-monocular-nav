#!/usr/bin/env python3
"""Mac entry point for a supervised D1 agent. Read d1_mobile_robotics_handoff.md before driving."""

import argparse
import fcntl
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

import d1_slow_demo_no_check as demo
from d1_supervised import camera


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "d1-observations"


def target_name(value):
    value = value.strip()
    if not 1 <= len(value) <= 200:
        raise argparse.ArgumentTypeError("provide a target name of 1 to 200 characters")
    return value


def drive(target):
    # Reuse the camera protocol and the exact VM controller from this checkout.
    source = Path(demo.__file__).read_text()
    remote = "exec python3.10 -u -c " + shlex.quote(source) + " --scan-worker"
    command = [
        "ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
        "-o", "IdentitiesOnly=yes", "-i", str(Path.home() / ".ssh/d1_nav2"),
        "-o", "ConnectTimeout=5", "-o", "ServerAliveInterval=3",
        "-o", "ServerAliveCountMax=2", demo.VM, remote,
    ]
    with (EVIDENCE / ".drive.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise demo.Hold("Another agent drive is already running") from None
        return demo.launch_scan(command, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action")
    actions.add_parser("camera", help="save two fresh forward frames and print their paths")
    observe = actions.add_parser("observe", help="assess the named target and floor with the SDK closed")
    observe.add_argument("target", type=target_name)
    live = actions.add_parser("drive", help="live stand, bounded target scan, and one forward pulse")
    live.add_argument("target", type=target_name)
    args = parser.parse_args()
    if args.action is None:
        parser.print_help()
        return 0
    EVIDENCE.mkdir(exist_ok=True)
    if args.action == "camera":
        directory = Path(tempfile.mkdtemp(prefix="camera-", dir=EVIDENCE))
        for frame in camera(directory):
            print(frame)
        return 0
    if args.action == "observe":
        demo.preflight(args.target, EVIDENCE)
        return 0
    return drive(args.target)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RuntimeError, OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        print(f"Run ended: {exc}", file=sys.stderr, flush=True)
        sys.exit(2)
    except KeyboardInterrupt:
        sys.exit(130)
