#!/usr/bin/env python3
"""Teach named approach poses and preview routes using a running ROS 2 Nav2 map.

Use one --places directory per map. From a localized, stationary approach pose:
  python3 d1_nav2.py --places lab teach chair
  python3 d1_nav2.py --places lab plan "go to the chair"
"""

import argparse
import json
import math
from pathlib import Path
import re
import sys
import time


def place_name(text):
    name = text.strip().lower().rstrip(".!?").strip()
    name = re.sub(r"^(?:please\s+)?(?:go to|navigate to|approach)\s+(?:the\s+)?", "", name)
    if not re.fullmatch(r"[a-z0-9][a-z0-9 -]{0,79}", name):
        raise ValueError("Use a named place, for example 'go to the chair'.")
    return name


def stored_pose(path):
    if not path.exists():
        raise ValueError(f"No taught approach pose in {path}. Teach the destination on this map first.")
    values = json.loads(path.read_text())
    if not isinstance(values, list) or len(values) != 3 or not all(
        type(v) in (float, int) and math.isfinite(v) for v in values
    ):
        raise ValueError(f"Invalid [x, y, yaw] in {path}")
    return values


def run(args):
    name = place_name(args.destination)
    path = args.places / (name + ".json")
    values = stored_pose(path) if args.command == "plan" else None

    import rclpy
    from geometry_msgs.msg import PoseStamped
    from nav2_simple_commander.robot_navigator import BasicNavigator
    from tf2_ros import Buffer, TransformException, TransformListener

    rclpy.init(args=[])
    node = BasicNavigator()
    try:
        if args.command == "teach":
            buf = Buffer()
            listener = TransformListener(buf, node)
            deadline = time.monotonic() + 8
            while time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=.2)
                try:
                    stamped = buf.lookup_transform("map", args.base_frame, rclpy.time.Time())
                except TransformException:
                    continue
                stamp = rclpy.time.Time.from_msg(stamped.header.stamp)
                if not 0 <= (node.get_clock().now() - stamp).nanoseconds <= 1_000_000_000:
                    continue
                tf = stamped.transform
                q = tf.rotation
                yaw = math.atan2(2 * (q.w*q.z + q.x*q.y), 1 - 2 * (q.y*q.y + q.z*q.z))
                payload = json.dumps([tf.translation.x, tf.translation.y, yaw], allow_nan=False)
                args.places.mkdir(parents=True, exist_ok=True)
                with path.open("x") as dest:
                    dest.write(payload + "\n")
                print(f"Taught {name!r} at map pose {payload}.")
                return
            raise RuntimeError(f"No fresh map -> {args.base_frame} transform within 8 seconds")
        goal = PoseStamped()
        goal.header.frame_id = "map"
        goal.header.stamp = node.get_clock().now().to_msg()
        x, y, yaw = values
        goal.pose.position.x, goal.pose.position.y = float(x), float(y)
        goal.pose.orientation.z, goal.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        if not node.compute_path_to_pose_client.wait_for_server(timeout_sec=5):
            raise RuntimeError("Nav2 compute_path_to_pose action is unavailable")
        # use_start=False asks Nav2 to use the current localized robot pose.
        route = node.getPath(PoseStamped(), goal, use_start=False)
        if route is None or not route.poses:
            raise RuntimeError(f"Nav2 found no route to the approach pose for {name!r}")
        points = [(p.pose.position.x, p.pose.position.y) for p in route.poses]
        length = sum(math.dist(a, b) for a, b in zip(points, points[1:]))
        print(f"Plan to {name!r}: {length:.2f} m, {len(points)} poses, map goal ({x:.2f}, {y:.2f}).")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--places", required=True, type=Path, help="directory of taught poses for the current map")
    parser.add_argument("--base-frame", default="base_link", help="robot frame to use when teaching")
    parser.add_argument("command", choices=("teach", "plan"))
    parser.add_argument("destination")
    try:
        run(parser.parse_args())
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        sys.exit(str(exc))
