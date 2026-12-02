"""Single-valued numerical maps on the home-connected assembly branch.

The branch is defined by continuation along the straight input path from zero
to q. This is an implicit numerical function, not a symbolic closed form.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from .closure import solve_constrained_frames
from .constants import DRUM_ANGLE_LIMITS_DEG


def home_branch_pose(theta1, theta2, theta3, step_degrees=2.):
    """Return solved frames and angles, tracking from home; angles in degrees.

    Raise on failed closure or a large branch jump rather than substituting a
    different assembly. Continuation is local; near singularities it may fail.
    """
    q = np.asarray([theta1, theta2, theta3], dtype=float)
    if q.shape != (3,) or not np.isfinite(q).all() or np.any(q < DRUM_ANGLE_LIMITS_DEG[0]) or np.any(q > DRUM_ANGLE_LIMITS_DEG[1]):
        raise ValueError('Drum inputs must lie in [0,30] degrees')
    if not np.isfinite(step_degrees) or step_degrees <= 0:
        raise ValueError('step_degrees must be positive')
    count = max(1, int(np.ceil(np.max(q)/step_degrees)))
    passive = np.zeros(3)
    for fraction in np.linspace(0, 1, count+1)[1:]:
        result = solve_constrained_frames(*(fraction*q), passive_guess_deg=passive, multistart=False)
        if not result['solutions']:
            raise RuntimeError(f'Home-branch continuation failed at {fraction*q}')
        solution = result['solutions'][0]
        delta = (solution['passive_angles_deg']-passive+180)%360-180
        if np.max(np.abs(delta)) > 30:
            raise RuntimeError('Large passive-angle jump; reduce continuation step')
        passive = passive+delta
    solution = dict(solution)
    solution['passive_angles_deg'] = passive
    solution['euler_xyz_deg'] = Rotation.from_matrix(solution['frames']['g_hip'].rotation).as_euler('xyz',degrees=True)
    return solution


def passive_angles(theta1, theta2, theta3):
    """(theta4,theta5,theta6) = f(theta1,theta2,theta3), home branch, degrees."""
    return home_branch_pose(theta1,theta2,theta3)['passive_angles_deg']


def hip_angles(theta1, theta2, theta3):
    """(alpha,beta,gamma) = h(theta1,theta2,theta3), world XYZ Euler degrees."""
    return home_branch_pose(theta1,theta2,theta3)['euler_xyz_deg']
