"""Six independent-angle frame chain and attachment-distance diagnostics.

The public geometry names are re-exported for existing fk.<frame> callers.
Closure and branch tracking remain explicit, separate solver operations.
"""
import numpy as np
from . import geometry as _geometry
from .geometry import *  # Re-export the established geometry API.
from .transforms import RigidTransform


def __getattr__(name):
    # Preserve inspection of the legacy geometry module's private diagnostics.
    return getattr(_geometry, name)


def calculate_frames(theta1=0.0, theta2=0.0, theta3=0.0,
                     theta4=0.0, theta5=0.0, theta6=0.0):
    """Return world poses for six independent joint angles, in degrees.

    theta1/2/3 rotate top/middle/bottom drums about world +z.
    theta4/5/6 rotate the corresponding intermediate joints about their moving
    local +z. Positive is CCW viewed from the positive axis toward the origin.
    All defaults are home (zero); this does NOT solve parallel-loop closure.

    Result keys are g_S, g_<level>_drum, g_<level>_joint, g_h1/2/3, g_hip.
    g_hip is a least-squares rigid fit of the home attachment triangle to the
    current H origins, for visualization only. It is None if they are collinear.
    H frames remain attached to their arc links, irrespective of the hip fit.
    """
    angles = np.asarray([theta1, theta2, theta3, theta4, theta5, theta6], dtype=float)
    if angles.shape != (6,) or not np.isfinite(angles).all():
        raise ValueError("Provide six finite scalar angles in degrees")
    if np.any(angles[:3] < DRUM_ANGLE_LIMITS_DEG[0]) or np.any(angles[:3] > DRUM_ANGLE_LIMITS_DEG[1]):
        raise ValueError("theta1, theta2, theta3 must each lie in [0, 30] degrees (CCW)")
    frames = {"g_S": g_S}
    for i, level in enumerate(("top", "middle", "bottom")):
        drum_home = globals()[f"home_g_{level}_drum"]
        joint_home = globals()[f"home_g_{level}_joint"]
        h_home = globals()[f"home_g_h{i + 1}"]
        # Preserve fixed geometry using relative HOME transforms.
        drum_to_joint = drum_home.inverse() @ joint_home
        joint_to_h = joint_home.inverse() @ h_home
        # Premultiply for world rotation; postmultiply for joint-local rotation.
        drum = RigidTransform(rotation=rotation_z(angles[i])) @ drum_home
        joint = drum @ drum_to_joint @ RigidTransform(rotation=rotation_z(angles[i + 3]))
        frames[f"g_{level}_drum"] = drum
        frames[f"g_{level}_joint"] = joint
        frames[f"g_h{i + 1}"] = joint @ joint_to_h

    current_points = np.array([frames[f"g_h{i}"].translation for i in (1, 2, 3)])
    center = current_points.mean(axis=0)
    centered = current_points - center
    if np.linalg.matrix_rank(centered) < 2:
        frames["g_hip"] = None  # Three collinear points cannot determine a plane.
    else:
        # Kabsch fit: one proper rigid displacement of the home triangle.
        # Propagating the original hip offset also preserves its home centering;
        # moving poses are never clamped to the world z-axis.
        covariance = (home_h_positions - home_hip_measured_centroid).T @ centered
        u, _, vt = np.linalg.svd(covariance)
        sign = np.linalg.det(vt.T @ u.T)
        rotation = vt.T @ np.diag([1.0, 1.0, sign]) @ u.T
        displacement = RigidTransform(
            rotation=rotation,
            translation=center - rotation @ home_hip_measured_centroid,
        )
        frames["g_hip"] = displacement @ home_g_hip
    return frames


def h_distance_changes(frames):
    """H-pair distance changes from home in mm; diagnostic, not enforced constraints."""
    return {
        f"h{i}-h{j}": float(
            np.linalg.norm(frames[f"g_h{i}"].translation - frames[f"g_h{j}"].translation)
            - np.linalg.norm(home_h_positions[i - 1] - home_h_positions[j - 1])
        )
        for i, j in ((1, 2), (2, 3), (3, 1))
    }
