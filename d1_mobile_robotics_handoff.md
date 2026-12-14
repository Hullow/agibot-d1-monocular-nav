# Driving the AGIBOT D1 Ultra-W from an agent

Run commands on Francis's Mac in `/Users/francis/Robotics/Mobile-robotics/Agibot-d1-ultra-w`. The entry point is `python3 scripts/d1_agent.py`. With no arguments it prints help. For a request to check obstacles, use the camera and ROS checks below. A request to inspect or prepare a handoff is observation-only.

## Inspect the scene

1. Run `python3 scripts/d1_agent.py camera`. Open both JPEGs at the printed paths. Identify the target, floor, obstacles on either side, and anything that extends into the wheel path. Capture again if the robot or scene changes.
2. Run `python3 scripts/d1_agent.py observe "black chair on the left"` with the operator's actual target description. This uses the Mac's FFmpeg and local Ollama model `gemma3:4b`. It saves the full frames in `d1-observations/` even when the floor assessment ends in a hold. Read the reported bearing as well as the floor result. A clear floor with an unknown target can return status 0.
3. For an image-transport check, run `python3 scripts/d1_ros_camera.py` on the Mac. This checks that a ROS subscriber in the Ubuntu VM receives a camera image. The robot's navigation graph runs separately on its onboard computer.

## Read the onboard obstacle sensors

Use the established development login for `firefly@192.168.234.1`. Keep credentials in the local SSH setup or Terminal. Run the following in a Bash shell **on the D1**. These commands only inspect the navigation system.

```bash
source /opt/ros/humble/setup.bash
source /opt/robot/robot_nav/install/setup.bash
export ROS_DOMAIN_ID=24 RMW_IMPLEMENTATION=rmw_zenoh_cpp ROS_LOG_DIR=/tmp
ros2 topic info --no-daemon --spin-time 3 /laser_scan -v
ros2 topic info --no-daemon --spin-time 3 /front_lidar -v
timeout 10s ros2 topic echo /laser_scan sensor_msgs/msg/LaserScan --once --qos-reliability best_effort
timeout 10s ros2 topic echo /navigo/ea/cmn/intf/nav_error_primary --once
```

A topic can exist solely because Nav2 subscribes to it. A timeout means that invocation received no sample. For a maneuver relying on lidar, verify successive fresh scans, valid ranges, sensor frame and coverage of the planned path. The local occupancy grid is `/navigo/lc/cmn/vis/costmap`.

**Last live observation, December 6.** Two camera frames showed the black chair close on the front-left and a low equipment case on the front-right. The robot reported “Laser scan data missing.” Both lidar topics had zero publishers, and the 8 m × 8 m grid marked all 25,600 cells free. The width of the gap and clearance behind the robot were unresolved. Recheck before using these observations for a new task.

## Execute one supervised movement

For an authorized physical run, the operator supervises with the handheld in the cordoned area. The operator reported a successful independent handheld stop test under SDK control after an earlier unsuccessful attempt. Use one controller at a time. Verify the space for standing, the turning body and the short forward movement. A pair of forward images alone cannot establish rear clearance. If the route or sweep is unresolved, hold and report the specific obstacle or blind area.

From the Mac, for a target with verified clearance:

```bash
python3 -u scripts/d1_agent.py drive "black chair on the left"
```

The Mac does a fresh camera preflight. It connects noninteractively to `francis@192.168.64.18` with `~/.ssh/d1_nav2` and a known host key. The Ubuntu worker uses Python 3.10 and the wheeled SDK over its direct robot-network route (previously `192.168.234.14`) to `192.168.234.1:43988`. The script sends the current worker over SSH. No installation on the D1 is needed.

SDK connection can change posture. The worker can stand the robot from damping, check stationary telemetry, request fresh images, and scan within ±15° of its starting heading. A centered target and clear floor permit one forward pulse at 0.05 m/s, limited to two seconds or 0.10 m of estimated displacement. The live command does not consume lidar or a Nav2 plan. Use the existing speed, time and displacement limits.

Read the logs through the worker's exit. Record measured displacement, mode, and the stationary confirmation. The worker checks speed ≤0.02 m/s and absolute yaw rate ≤0.04 rad/s for half a second to confirm a stop. Capture another camera pair after the run. If a guard trips, report the reason and inspect the new pose before considering another command. On an unconfirmed stop or loss of control, alert the onsite operator to use the handheld stop immediately. A closed SSH session or interrupted Mac process is insufficient evidence of a physical stop.

**Mission limits.** A prior live pivot began and stopped on a motion guard. The full chair approach and 180° turnaround have not been demonstrated. A successful pulse only establishes the displacement in that run. The 180° controller in `scripts/d1_supervised.py --simulate` uses synthetic clearance observations. Do not chain small pivots to emulate a turnaround with an unobserved sweep.

## Reproduce a check offline

Run `python3 scripts/d1_agent.py --help` to inspect the interface. Run `python3 scripts/d1_supervised.py --simulate chair` for the simulated approach and turnaround, or add `--fault turn-clearance` to exercise a simulated hold. Preserve local changes to the controller when comparing it with older exported copies.
