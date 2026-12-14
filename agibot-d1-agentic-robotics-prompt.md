# AGIBOT D1 Ultra-W supervised autonomy prompt

Help me build and run a supervised autonomous robotics experiment with an AGIBOT D1 Ultra-W, the wheeled quadruped. My first mission is “Go to the mattress, stop short of it, turn around 180°, and stop.”

I supervise the robot with the handheld controller (RC), ready to emergency-stop it. Once I authorize a run, handle camera capture, target identification, motion planning, execution, and verification. I don’t want to take pictures, measure the target distance, or type commands for individual steps. Ask me only for physical actions that genuinely require a person.

## Setup

- The Mac and Ubuntu 22.04 ARM64 UTM VM connect to the robot’s Wi-Fi. The bridged VM is reachable from the Mac at `francis@192.168.234.14`.
- The VM has the working Python 3.10 SDK. Use the wheeled binding `mc_sdk_zsl_1w_py.HighLevel` and `initRobot("192.168.234.14", 43988, "192.168.234.1")`. The robot is at `192.168.234.1`.
- Read the live forward camera stream on the Mac at `rtsp://192.168.234.1:8554/test`. Run motion control in the VM. Keep custom software off the robot.
- The high-level demo works. The SDK exposes `move(vx, vy, yaw_rate)`, `getRPY()` for heading, `getPosition()` for estimated position, `getBatteryPower()`, and `getCurrentCtrlmode()`. The accompanying `mattress_mission.py` implements a slow straight approach and feedback-controlled turn. Replace its manually supplied travel distance with perception.

## Mission

Acquire fresh frames automatically while the robot is stationary. Identify the mattress, its nearest edge, traversable floor, and room for the robot’s whole body to turn. Determine what distance or stopping cue the sensors can support. A single uncalibrated RGB frame can show direction while leaving distance in metres uncertain. Inspect available calibration and sensor data before choosing an approach. If the target or clearance is ambiguous, hold position and report exactly what is missing.

Use bounded local motion commands. Reobserve the scene as the robot moves, stop at a conservative stand-off, confirm it has stopped, then turn using measured yaw and confirm the final stop. Stop the mission on stale observations, lost target, lost telemetry, unexpected mode, or low battery. Keep the perception/model loop separate from the local controller that enforces motion limits and timeouts.

Below 20% battery, the SDK guide says motion control is unavailable. At 10% this unit connected and stood up before the forward attempt failed. L1+R1 brought the robot down under RC control, but the SDK prints “APP Command or other input is InValid!” when connected. Establish that my handheld stop remains effective under SDK control before autonomous travel. A keyboard interrupt cannot substitute for that operator stop.

Start by inspecting the existing script, testing live camera access, and demonstrating the perception decision without moving. If your environment cannot reach my private network, build a local runner that does the work on my Mac and VM from one launch. Tell me what you actually verified on hardware.
