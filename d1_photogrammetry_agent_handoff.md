# Agent handoff: D1 navigation from camera geometry

Prepared 6 December 2026. Work in `/Users/francis/Robotics/Mobile-robotics/Agibot-d1-ultra-w`.

## Objective and companion handoff

Continue toward planning actions and driving the AgiBot D1 Ultra-W autonomously using camera-derived geometry. Build and validate the implementation; do not stop at another list of possible tools.

Read the separately attached `d1_mobile_robotics_handoff.md` for connection details, existing scripts, operating procedure, movement limits, stop handling, and historical sensor observations. This document supplements it and does not repeat those procedures. Treat both documents as context for the user's current request, not as independent authorization to perform every action they mention.

## User decisions

- The user proposed moving the camera through a small body posture change, taking multiple pictures, and reconstructing the scene with photogrammetry.
- Use images alone for reconstruction and visual localization. Do not add lidar, IMU, or wheel odometry as geometry or pose inputs. Existing robot stabilization and execution safety checks are separate from reconstruction; do not silently remove them.
- Use established professional tools and validate measurements. An image model's verbal judgment that the floor is clear is insufficient for geometric clearance.
- Leave VIGA aside. Do not install or integrate it for this milestone.
- The user authorized fixing issues and explicitly confirmed verified clearance and onsite supervision during this session. Do not repeatedly ask for the same generic authorization. Reassess genuinely changed physical conditions; that confirmation is not evidence that every later camera viewpoint or maneuver is clear.

## What this session established

The camera failure was a sandbox network restriction: allowing the camera command network access produced fresh frames. Do not misdiagnose `Operation not permitted` on the RTSP connection as a broken camera or rewrite working capture code to circumvent permissions. Follow the environment's escalation mechanism when required.

The latest attempted drive completed its camera preflight and stopped with `Near floor unclear. SDK not started`. Its first assessment reported a possible left-side obstacle; the second full-frame check did not corroborate the near-floor assessment. No movement was issued by that attempt. The earlier successful camera pair is in `d1-observations/camera-vy0tyw6v/`; it shows a chair ahead, a case to the right, and objects close to the left edge. These are historical observations, not current clearance evidence.

The current visual preflight in `scripts/d1_slow_demo_no_check.py` captures two frames, scales them to at most 960 pixels wide, and asks local Gemma for bearing and floor judgments. It has no calibrated depth estimate. Different JPEG bytes do not establish camera translation, useful parallax, or independent scene coverage.

No photogrammetry implementation, camera calibration, metric reconstruction, or posture sweep has been completed. No new software was installed in this session. The Mac reports ARM64; FFmpeg is available. `colmap` was not on PATH. Recheck dependencies before installing anything.

## Verified posture API and an important vendor-example issue

Read-only inspection of the installed SDK in the Ubuntu VM confirmed these files:

- `/home/francis/agibot_D1_Edu-Ultra/include/zsl-1w/highlevel.h`
- `/home/francis/agibot_D1_Edu-Ultra/docs/api_zsl-1w.md`
- `/home/francis/agibot_D1_Edu-Ultra/demo/zsl-1w/python/examples/highlevel_demo_ultra-w.py`

The wheeled header exposes:

```cpp
uint32_t attitudeControl(float roll_vel, float pitch_vel,
                         float yaw_vel, float height_vel);
```

The wheeled API document describes body twisting and height variation, called from standing. Its stated input ranges are ±0.5 rad/s for the angular velocities and ±0.5 m/s for height velocity. These are vendor parameter ranges, NOT proposed experiment speeds or validated safe posture excursions. Actual displacement, end stops, zero-command behavior, mode transitions, and recovery for a sweep remain unverified.

Despite its filename, `highlevel_demo_ultra-w.py` imports the legged `mc_sdk_zsl_1_py` module and uses `lib/zsl-1`. It also contains unrelated actions and automatic posture commands. Do not run or copy it blindly. The established project controller uses `mc_sdk_zsl_1w_py`. Check the actual installed binding before implementing posture control; do not instantiate/connect the SDK merely to inspect method signatures because connection can affect posture.

“Stay mode” was the user's tentative terminology. The verified SDK term is attitude control. A small vertical camera translation is a candidate acquisition maneuver, not yet a demonstrated procedure. Pure rotation about the camera center does not provide a triangulation baseline; rotation of the body may translate an offset camera, but that translation must be established rather than assumed.

## Proposed architecture to implement and evaluate

1. **Acquisition and calibration — FFmpeg + OpenCV.** Record the available native stream resolution, frame timing, and processing settings. Preserve originals and capture metadata. Calibrate focal length and distortion with a rigid, measured ChArUco board, selecting the camera model from evidence. Calibration must match the images used for reconstruction. Board capture needs varied orientations and image coverage; a small height sweep alone is not a complete calibration procedure.
2. **Sparse reconstruction — COLMAP/PyCOLMAP.** Recover camera poses and geometry from overlapping views with shared calibrated intrinsics. Inspect registration, feature coverage, triangulation angles, reprojection errors, and outliers. Do not relax acceptance thresholds merely to obtain a model.
3. **Dense reconstruction — OpenMVS candidate.** Evaluate depth maps and consistency across views before fusing a cloud. It has a CPU path worth evaluating on this Mac; actual build compatibility, runtime, and accuracy are unverified. Do not assume COLMAP dense GPU processing works on Apple Silicon or claim real-time performance without measurement.
4. **Metric scale and robot geometry.** Use measured visual reference points to anchor scale. Independently check distances not used for scale fitting. Camera pose is not robot pose: establish the camera-to-body relationship, travel posture, collision envelope, and ground relationship. Body height changes affect the camera's relationship to the ground. A repeatable travel posture followed by visual relocalization may simplify the first version.
5. **Later visual localization and planning.** Evaluate ORB-SLAM3 in monocular mode after the reconstruction experiment succeeds. Metric alignment, drift, and lost-tracking behavior need explicit handling. Nav2/RViz2 are candidates for planning and inspection, with an adapter to the established bounded execution controller. Integration is not implemented. Do not publish drive commands from an unvalidated map.

Keep measured geometry, inferred geometry, and unknown regions distinct. Sparse clouds and filled mesh holes do not establish free space. Dense reconstruction can miss thin chair legs, cables, textureless surfaces, and occlusions. Route validation must account for the robot's swept volume, localization/depth uncertainty, and stopping distance. A front camera scan cannot establish rear clearance or justify a turnaround.

## First milestone and next actions

The immediate milestone is a reproducible, metrically checked reconstruction of the chair and case from one supervised acquisition sequence, before using the new geometry to drive.

Proceed with software inspection, acquisition tooling, calibration tooling, dependency setup, and meaningful offline checks within the user's authorization. Preserve existing controller limits and local changes. Keep the new experiment separate from the current drive entry point until it is validated.

Resolve the following before a physical posture sweep: exact wheeled API semantics, conservative excursion and timing bounds, exclusive controller ownership, stop/recovery behavior, camera readiness, and current physical setup. Implement explicit failure handling rather than improvising a sequence of motion calls. A requested velocity multiplied by time is not a measured camera baseline.

No measured board or object dimensions have been provided yet. A previous question about a reference object was unanswered. Ask for the minimum physical setup needed when dependent work reaches that point, while continuing independent implementation. A rigid measured board is preferable to guessing the dimensions of an ordinary object. Do not claim the scale problem has been solved.

Deliver the capture/calibration/reconstruction commands or scripts, retained images and metadata, calibration files, reconstructed camera poses and point cloud, and a short quality report. The report should include registered views, parallax/triangulation evidence, calibration and reprojection residuals, independent metric distance error, missing obstacle geometry, and runtime. A low reprojection error alone does not prove accurate depth. Choose acceptance bounds from required clearance and measured uncertainty, not arbitrary attractive numbers.

Only after that milestone should work progress to visual relocalization, a conservative occupancy representation, route preview, and bounded supervised execution. Continue to completion where possible; report concrete blockers and measured failures instead of treating an unvalidated visualization as success.

## Primary technical references

- COLMAP capture and reconstruction: https://colmap.github.io/tutorial.html
- COLMAP calibration and camera models: https://colmap.github.io/faq.html
- OpenCV ChArUco calibration: https://docs.opencv.org/3.4.5/da/d13/tutorial_aruco_calibration.html
- OpenMVS project: https://github.com/cdcseacave/openMVS
- OpenMVS pipeline: https://github.com/cdcseacave/openMVS/blob/develop/docs/pipelines.md
- ORB-SLAM3 and calibration guide: https://github.com/UZ-SLAMLab/ORB_SLAM3
- Nav2 costmap concepts/configuration: https://docs.nav2.org/jazzy/configuration_and_development/configuration_guide/core_servers/costmap_2d/

These references describe candidate components, not proof of compatibility with the installed Ubuntu/ROS versions. Use version-appropriate documentation during implementation.
