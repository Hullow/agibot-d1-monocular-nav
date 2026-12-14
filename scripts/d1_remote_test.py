#!/usr/bin/env python3
"""Stationary test: does the handheld remote still work while the SDK is connected?

Launch from the Mac (it runs the SDK part inside the Ubuntu VM over SSH):

    python3 scripts/d1_remote_test.py            # connect only, robot is not commanded
    python3 scripts/d1_remote_test.py --stand    # also stand the robot up in place

The script never drives the robot. It connects the wheeled SDK, optionally sends one
standUp(), then only reads telemetry and prints every change of control mode so you
can see what the handheld does. Ctrl-C ends it at any time.

Things to try on the handheld while it runs (say which ones worked):
  1. Normal use: a stand / sit button, or a small stick movement.
  2. L1+R1 (the stop you used before).
  3. Long-press L2+R2+A for about 3 seconds. This is Agibot's documented way to move
     control authority from the SDK back to the remote. Watch the tail light:
     solid green = SDK has control, solid blue = remote has control.
  4. After step 3, try step 1 again.
"""

import argparse
import fcntl
import importlib
import ipaddress
import json
import math
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time

VM = "francis@192.168.64.18"
ROBOT = "192.168.234.1"
PORT = 43988
PERIOD = 0.1
MODES = {0: "damping (limp)", 1: "standing", 3: "wheeled move", 18: "moving", 21: "attitude control"}


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def mode_name(mode):
    return f"{mode} = {MODES.get(mode, 'unknown')}"


def connect():
    for directory, dirs, files in os.walk(Path.home()):
        dirs[:] = [name for name in dirs if not name.startswith(".")]
        if directory.endswith("/lib/zsl-1w/aarch64") and any(
            name.startswith("mc_sdk_zsl_1w_py") and name.endswith(".so") for name in files
        ):
            sys.path.insert(0, directory)
            break
    module = importlib.import_module("mc_sdk_zsl_1w_py")

    route = json.loads(subprocess.check_output(["ip", "-4", "-j", "route", "get", ROBOT]))[0]
    bind = route.get("prefsrc") or route.get("src")
    if not bind or route.get("gateway") or ipaddress.ip_address(bind) not in ipaddress.ip_network(
        "192.168.234.0/24"
    ):
        raise RuntimeError(f"No direct Ubuntu route to {ROBOT}: {route}")
    log(f"Connecting SDK from {bind}:{PORT} to {ROBOT} ...")
    robot = module.HighLevel()
    robot.initRobot(bind, PORT, ROBOT)
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if robot.checkConnect() and robot.getBatteryPower() > 0:
            return robot
        time.sleep(PERIOD)
    raise RuntimeError("SDK did not connect within 5 s (is the robot on and the VM on its Wi-Fi?)")


def read(robot):
    connected = bool(robot.checkConnect())
    mode = robot.getCurrentCtrlmode()
    vx, vy, _ = robot.getBodyVelocity()
    wz = robot.getBodyGyro()[2]
    moving = math.hypot(vx, vy) > 0.03 or abs(wz) > 0.06
    return connected, mode, moving


def worker(stand, seconds):
    def interrupt(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGHUP, interrupt)

    robot = connect()
    battery = robot.getBatteryPower()
    connected, mode, _ = read(robot)
    log(f"SDK CONNECTED. Battery {battery}%, mode {mode_name(mode)}.")
    if battery < 20:
        log("Battery is under 20%: the robot refuses SDK control and gives authority to the remote.")
    log("Look at the tail light now: solid green = SDK has control, solid blue = remote.")

    stood_up = False
    try:
        if stand:
            if mode == 0:
                log("Sending standUp(). Stay clear, the robot rises in place.")
                rc = robot.standUp()
                log(f"standUp() returned 0x{rc:x} ({'accepted' if rc == 0 else 'REJECTED'}).")
                stood_up = rc == 0
            else:
                log(f"Not sending standUp(): robot is already in mode {mode_name(mode)}.")
        else:
            log("Connect-only run: no command is sent to the robot.")

        log(f"Watching for {seconds} s. Try the handheld now: (1) normal buttons/stick, (2) L1+R1,")
        log("(3) long-press L2+R2+A about 3 s and watch the tail light, (4) normal buttons again.")
        log("Ctrl-C to finish early.")

        last = None
        last_print = 0.0
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            state = read(robot)
            now = time.monotonic()
            if state != last:
                connected, mode, moving = state
                log(
                    f"CHANGE: mode {mode_name(mode)}, "
                    f"{'robot MOVING' if moving else 'robot still'}, "
                    f"SDK link {'up' if connected else 'DOWN'}"
                )
                last, last_print = state, now
            elif now - last_print >= 10:
                log(f"... no change (mode {mode_name(state[1])}), {int(end - now)} s left")
                last_print = now
            time.sleep(PERIOD)
        log("Time is up.")
    except KeyboardInterrupt:
        log("Stopping on request.")
    finally:
        # Only put the robot down if this script stood it up and it is still standing still.
        try:
            connected, mode, moving = read(robot)
            if stood_up and connected and mode == 1 and not moving:
                rc = robot.lieDown()
                log(f"lieDown() returned 0x{rc:x} ({'accepted: SDK still had control' if rc == 0 else 'REJECTED: SDK no longer has control'}).")
                time.sleep(3)
            else:
                log(f"Leaving the robot as it is (mode {mode_name(mode)}); no command sent on exit.")
        except Exception as exc:  # report, never hide, a failed cleanup
            log(f"Could not read or lower the robot on exit: {exc}. Use the handheld.")
        log("SDK script finished. Without SDK data the robot goes limp and lies down after about 3 s.")
        log("Now check once more whether the handheld works with the script closed.")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stand", action="store_true", help="stand the robot up in place (otherwise no command is sent)")
    parser.add_argument("--seconds", type=int, default=90, help="how long to watch (default 90, max 600)")
    parser.add_argument("--vm", action="store_true", help="run directly inside the Ubuntu VM")
    args = parser.parse_args()
    if not 5 <= args.seconds <= 600:
        parser.error("--seconds must be between 5 and 600")

    if args.vm:
        try:
            return worker(args.stand, args.seconds)
        except (RuntimeError, ImportError, OSError, subprocess.SubprocessError) as exc:
            log(f"Test could not run: {exc}")
            return 2

    # On the Mac: make sure no other D1 controller script is running, then run the worker in the VM.
    lock_path = Path(__file__).resolve().parents[1] / "d1-observations" / ".drive.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Another D1 controller script is running (.drive.lock is held). Close it first.")
            return 2
        code = Path(__file__).read_text()
        remote = "exec python3.10 -u -c " + shlex.quote(code) + f" --vm --seconds {args.seconds}"
        if args.stand:
            remote += " --stand"
        command = [
            "ssh", "-tt", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
            "-o", "IdentitiesOnly=yes", "-i", str(Path.home() / ".ssh" / "d1_nav2"),
            "-o", "ConnectTimeout=5", "-o", "ServerAliveInterval=3",
            "-o", "ServerAliveCountMax=2", "-o", "LogLevel=ERROR", VM, remote,
        ]
        try:
            return subprocess.call(command)
        except KeyboardInterrupt:
            return 130


if __name__ == "__main__":
    sys.exit(main())
