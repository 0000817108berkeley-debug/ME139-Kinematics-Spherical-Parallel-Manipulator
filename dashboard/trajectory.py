"""Wall-time FK animation inside the actuator cube, with a C1 entry ramp.

The three independent signals exercise roll, pitch and yaw. Ramp interpolation
is convex, so even an initial actuator-limit pose stays within [0, 30] degrees.
The ramp blends toward the *moving* loop, matching its velocity when it ends.
"""
import math

PERIOD_SECONDS = 18.0
RAMP_SECONDS = 2.4
CENTER_DEG = (15.0, 15.0, 15.0)
AMPLITUDES_DEG = (9.0, 11.0, 8.0)
PHASES_RAD = (0.0, math.pi / 2.0, math.pi)


def animation_angles(elapsed_seconds, start_angles=CENTER_DEG):
    """Return three joint angles using elapsed monotonic seconds since play.

    Callers must use elapsed clock time, not callback counts: skipping a slow
    render then skips to the current trajectory time without changing speed.
    """
    elapsed = float(elapsed_seconds)
    if not math.isfinite(elapsed):
        raise ValueError("Animation elapsed time must be finite")
    start = tuple(float(value) for value in start_angles)
    if len(start) != 3 or not all(math.isfinite(value) and 0.0 <= value <= 30.0
                                  for value in start):
        raise ValueError("Animation start must contain three joint angles in [0, 30]")
    elapsed = max(0.0, elapsed)
    phase = 2.0 * math.pi * ((elapsed - RAMP_SECONDS) % PERIOD_SECONDS) / PERIOD_SECONDS
    loop = tuple(center + amplitude * math.sin(phase + offset)
                 for center, amplitude, offset in zip(CENTER_DEG, AMPLITUDES_DEG, PHASES_RAD))
    if elapsed >= RAMP_SECONDS:
        return loop
    progress = elapsed / RAMP_SECONDS
    blend = progress * progress * (3.0 - 2.0 * progress)
    return tuple(origin + blend * (target - origin) for origin, target in zip(start, loop))


def validate_trajectory(sample_count=361):
    """Sample one full cycle and compare against fine home-branch continuation."""
    import numpy as np
    from dashboard.model import forward_pose
    from kinematics.home import home_branch_pose

    times = RAMP_SECONDS + np.linspace(0.0, PERIOD_SECONDS, sample_count)
    joints = np.array([animation_angles(time) for time in times])
    poses = [forward_pose(*angles) for angles in joints]
    eulers = np.rad2deg(np.unwrap(np.deg2rad([
        pose["euler_xyz_deg"] for pose in poses
    ]), axis=0))
    passive = np.array([pose["passive_angles_deg"] for pose in poses])
    max_fine_error = 0.0
    max_transform_error = 0.0
    # Every cycle sample is compared, not just endpoints or selected frames.
    for angles, pose in zip(joints, poses):
        reference = home_branch_pose(*angles, step_degrees=2.0)
        max_fine_error = max(max_fine_error, float(np.max(np.abs(
            pose["passive_angles_deg"] - reference["passive_angles_deg"]))))
        for key, frame in pose["frames"].items():
            if frame is not None:
                max_transform_error = max(max_transform_error, float(np.max(np.abs(
                    frame.matrix - reference["frames"][key].matrix))))
    return {
        "samples": sample_count, "period_seconds": PERIOD_SECONDS,
        "ramp_seconds": RAMP_SECONDS,
        "joint_min_deg": joints.min(axis=0).tolist(),
        "joint_max_deg": joints.max(axis=0).tolist(),
        "euler_min_unwrapped_deg": eulers.min(axis=0).tolist(),
        "euler_max_unwrapped_deg": eulers.max(axis=0).tolist(),
        "euler_excursion_deg": np.ptp(eulers, axis=0).tolist(),
        "max_adjacent_passive_step_deg": float(np.max(np.abs(np.diff(passive, axis=0)))),
        "max_attachment_error_mm": max(float(pose["max_attachment_error_mm"]) for pose in poses),
        "max_fine_passive_difference_deg": max_fine_error,
        "max_fine_frame_element_difference": max_transform_error,
    }


if __name__ == "__main__":
    import json
    print(json.dumps(validate_trajectory(), indent=2))
