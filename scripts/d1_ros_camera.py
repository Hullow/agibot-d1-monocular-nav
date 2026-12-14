#!/usr/bin/env python3
"""Publish the D1 camera from Mac FFmpeg to ROS 2 Humble over the VM's SSH link."""
import argparse
from pathlib import Path
import shlex
import subprocess
import sys

WIDTH, HEIGHT = 640, 360
FRAME_BYTES = WIDTH * HEIGHT * 3
TOPIC = "/d1/camera/image_raw"


def publish(check):
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image

    rclpy.init(args=[])
    node = rclpy.create_node("d1_camera_bridge")
    publisher = node.create_publisher(Image, TOPIC, qos_profile_sensor_data)
    received = False

    def observed(message):
        nonlocal received
        received = (message.header.frame_id == "d1_camera_optical_frame"
                    and message.encoding == "rgb8" and len(message.data) == FRAME_BYTES)

    if check:
        node.create_subscription(Image, TOPIC, observed, qos_profile_sensor_data)
    count = 0
    try:
        while rclpy.ok():
            frame = sys.stdin.buffer.read(FRAME_BYTES)
            if len(frame) != FRAME_BYTES:
                raise RuntimeError(f"Camera pipe ended after {count} complete frames")
            msg = Image()
            # This timestamps arrival at Ubuntu. Camera exposure time is unavailable over this pipe.
            msg.header.stamp = node.get_clock().now().to_msg()
            msg.header.frame_id = "d1_camera_optical_frame"
            msg.width, msg.height, msg.step = WIDTH, HEIGHT, WIDTH * 3
            msg.encoding = "rgb8"
            msg.data = frame
            publisher.publish(msg)
            count += 1
            if count == 1:
                print(f"Publishing {WIDTH}x{HEIGHT} RGB on {TOPIC}", flush=True)
            rclpy.spin_once(node, timeout_sec=0.02)
            if check and received:
                print(f"ROS subscription received a complete image on {TOPIC}.", flush=True)
                return
    finally:
        node.destroy_node()
        rclpy.shutdown()


def relay(args):
    camera = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-rtsp_transport", "tcp",
              "-timeout", "5000000", "-i", "rtsp://192.168.234.1:8554/test", "-an",
              "-vf", f"fps=5,scale={WIDTH}:{HEIGHT}", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"]
    code = shlex.quote(Path(__file__).read_text())
    mode = "stream" if args.stream else "check"
    remote = f". /opt/ros/humble/setup.sh && exec /usr/bin/python3 -c {code} --worker {mode}"
    ssh = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
           "-o", "ConnectTimeout=5", "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=2"]
    key = Path.home() / ".ssh/d1_nav2"
    if key.is_file():
        ssh.extend(["-o", "IdentitiesOnly=yes", "-i", str(key)])
    print(f"Connecting RTSP to {args.vm} ({mode}).", flush=True)
    with subprocess.Popen(camera, stdout=subprocess.PIPE) as capture:
        try:
            with subprocess.Popen([*ssh, args.vm, remote], stdin=capture.stdout) as worker:
                capture.stdout.close()
                try:
                    return worker.wait(timeout=None if args.stream else 25)
                finally:
                    if worker.poll() is None:
                        worker.kill()
        finally:
            if capture.poll() is None:
                capture.kill()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stream", action="store_true", help="keep publishing until Ctrl+C")
    parser.add_argument("--vm", default="francis@192.168.64.18", help="Ubuntu SSH target")
    parser.add_argument("--worker", choices=("stream", "check"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        publish(args.worker == "check")
        return 0
    return relay(args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, RuntimeError, subprocess.TimeoutExpired, ImportError) as exc:
        sys.exit(str(exc))
