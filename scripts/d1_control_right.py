#!/usr/bin/env python3
"""
d1_control_right.py: a no-motion test of remote/SDK control switching on the
AgiBot D1 Ultra-W. It runs on the Mac with plain Python 3 (standard library only).

It speaks the zsibot JSON-over-UDP protocol that dog_task listens to on UDP 8081
(see github.com/zsibot/genisom_l1_sdk docs/protocol/protocol.md). This is NOT the
mc_sdk_zsl_1w path (UDP 43988) your other scripts use.

The only commands this tool ever sends:
  CMD_SDK_CONTROL_RIGHT    0xB3  (ask for SDK control)
  CMD_REMOTE_CONTROL_RIGHT 0xAA  (give control back to the handheld remote)
plus heartbeats. It never sends motion, stand, sit, mode or speed commands.

Usage:
  python3 d1_control_right.py listen            # heartbeat + print robot feedback, sends no command
  python3 d1_control_right.py handover          # take SDK control, hold 10 s, give it back
  python3 d1_control_right.py handover --hold 20
  python3 d1_control_right.py release           # only send "give control back to remote"

Before running: robot standing still or lying down on the floor, other SDK
scripts stopped, handheld on and in your hand. Ctrl+C at any time sends the
give-back command before exiting.
"""
import argparse
import json
import socket
import sys
import threading
import time

ROBOT_IP = "192.168.234.1"
SEND_PORT = 8081          # robot listens here
RECV_PORT = 8080          # robot answers here
CMD_REMOTE_CONTROL_RIGHT = 0xAA
CMD_SDK_CONTROL_RIGHT = 0xB3

FUNCTION_MODE = {0: "NULL", 1: "REMOTE", 2: "TRACE", 3: "SDK", 4: "GENERAL_SDK", 5: "ROAMER"}
CONTROL_MODE = {0: "NULL", 1: "STAND_UP", 2: "SIT_DOWN", 3: "LOCK", 4: "EMERGENCY_STOP",
                5: "MOVE", 6: "BALANCE_STAND", 7: "INIT"}
MODEL = {0: "XG (legged)", 1: "XGW (wheeled)", 2: "XGWHSPD (high-speed wheeled)"}


def find_key(obj, names):
    """Return the first value whose key matches one of names, searching nested dicts."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k.lower() in names:
                return v
        for v in obj.values():
            r = find_key(v, names)
            if r is not None:
                return r
    return None


class Link:
    def __init__(self, robot_ip, verbose):
        self.robot = (robot_ip, SEND_PORT)
        self.verbose = verbose
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            self.sock.bind(("0.0.0.0", RECV_PORT))
        except OSError as e:
            sys.exit(f"Cannot bind UDP {RECV_PORT} on this Mac ({e}). Is another copy running?")
        self.sock.settimeout(0.2)
        self.stop = threading.Event()
        self.last_rx = 0.0
        self.seen_types = set()
        self.function_mode = None
        self.control_mode = None
        self.lock = threading.Lock()

    def send(self, msg):
        self.sock.sendto(json.dumps(msg).encode(), self.robot)

    def cmd(self, code):
        self.send({"type": "cmd", "role": "sdk", "cmd": code})

    def heartbeat_loop(self):
        while not self.stop.is_set():
            try:
                self.send({"type": "heartbeat", "role": "sdk"})
            except OSError as e:
                print(f"[send error] {e}")
            time.sleep(0.05)

    def recv_loop(self):
        while not self.stop.is_set():
            try:
                data, addr = self.sock.recvfrom(65535)
            except socket.timeout:
                continue
            except OSError:
                break
            self.last_rx = time.time()
            try:
                msg = json.loads(data.decode(errors="replace"))
            except ValueError:
                if self.verbose:
                    print(f"[non-JSON {len(data)} bytes from {addr}]")
                continue
            t = msg.get("type", "?") if isinstance(msg, dict) else "?"
            if t not in self.seen_types:
                self.seen_types.add(t)
                if t in ("dog_state", "version", "feedback") or self.verbose:
                    print(f"[first '{t}' from {addr[0]}] {json.dumps(msg, ensure_ascii=False)[:600]}")
            if t == "feedback":
                fm = find_key(msg, {"function_mode", "functionmode", "func_mode"})
                cm = find_key(msg, {"control_mode", "controlmode", "ctrl_mode"})
                with self.lock:
                    if fm != self.function_mode:
                        print(f"  -> function mode: {fm} ({FUNCTION_MODE.get(fm, '?')})")
                        self.function_mode = fm
                    if cm != self.control_mode:
                        print(f"  -> control mode:  {cm} ({CONTROL_MODE.get(cm, '?')})")
                        self.control_mode = cm

    def start(self):
        for f in (self.heartbeat_loop, self.recv_loop):
            threading.Thread(target=f, daemon=True).start()

    def connected(self):
        return time.time() - self.last_rx < 2.0

    def wait_mode(self, want, timeout):
        end = time.time() + timeout
        while time.time() < end:
            if self.function_mode == want:
                return True
            time.sleep(0.05)
        return False

    def give_back(self):
        print(">> sending CMD_REMOTE_CONTROL_RIGHT (0xAA): give control back to the handheld")
        for _ in range(5):
            self.cmd(CMD_REMOTE_CONTROL_RIGHT)
            time.sleep(0.1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["listen", "handover", "release"])
    ap.add_argument("--robot", default=ROBOT_IP)
    ap.add_argument("--hold", type=float, default=10.0, help="seconds to hold SDK control (handover)")
    ap.add_argument("--listen-time", type=float, default=15.0, help="seconds to listen (listen)")
    ap.add_argument("-v", "--verbose", action="store_true", help="print every new message type")
    a = ap.parse_args()

    link = Link(a.robot, a.verbose)
    link.start()
    took_control = False
    try:
        print(f"Talking to {a.robot}:{SEND_PORT}, listening on UDP {RECV_PORT} ...")
        t0 = time.time()
        while not link.connected() and time.time() - t0 < 5:
            time.sleep(0.1)
        if not link.connected():
            print("No reply from the robot in 5 s (check Wi-Fi, and the macOS firewall for incoming UDP 8080).")
            if a.action != "release":
                return 2
        else:
            print("Robot is answering.")
            time.sleep(1.0)

        if a.action == "listen":
            print(f"Listening {a.listen_time:.0f} s; no command is sent. Try long-press L2+R2+A now and watch the mode.")
            time.sleep(a.listen_time)

        elif a.action == "release":
            link.give_back()
            ok = link.wait_mode(1, 3)
            print("Function mode is REMOTE." if ok else f"Function mode now: {link.function_mode}")

        elif a.action == "handover":
            print(f"Start: function mode {link.function_mode} ({FUNCTION_MODE.get(link.function_mode, '?')})")
            print(">> sending CMD_SDK_CONTROL_RIGHT (0xB3): ask for SDK control. Tail light should turn green.")
            took_control = True
            for _ in range(5):
                link.cmd(CMD_SDK_CONTROL_RIGHT)
                time.sleep(0.1)
            if link.wait_mode(3, 3):
                print("Robot reports SDK mode.")
            else:
                print(f"Robot did not report SDK mode within 3 s (function mode: {link.function_mode}).")
            print(f"Holding for {a.hold:.0f} s. Sticks on the handheld should do nothing now.")
            print("You can also try long-press L2+R2+A to take control back from the handheld.")
            end = time.time() + a.hold
            while time.time() < end:
                time.sleep(0.2)
            link.give_back()
            took_control = False
            if link.wait_mode(1, 3):
                print("Robot reports REMOTE mode. The handheld should work again (tail light blue).")
            else:
                print(f"Robot did not report REMOTE mode within 3 s (function mode: {link.function_mode}).")
        return 0
    except KeyboardInterrupt:
        print("\nCtrl+C")
        return 130
    finally:
        if took_control:
            link.give_back()
        time.sleep(0.3)
        link.stop.set()
        print(f"Message types seen: {sorted(link.seen_types) or 'none'}")


if __name__ == "__main__":
    sys.exit(main())
