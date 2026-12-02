"""World-expressed geometric Jacobian at the fixed hip origin.

For each attachment p_i, rigid-platform velocity is omega cross (p_i - c).
The serial leg gives the same velocity as u_i*qdot_i + v_i*betadot_i,
where u_i and v_i are its active and passive revolute-axis moment arms.
Solving these nine linear equations differentiates the already solved
closure; it does not run perturbed FK solves or differentiate Euler angles.
"""
import numpy as np


# Inverting beyond this ratio would amplify measurement/roundoff errors by
# eight decimal orders. Display the forward matrix but withhold that inverse.
MAX_INVERSE_CONDITION = 1e8


def _cross_matrix(vector):
    x, y, z = vector
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def manipulator_jacobian(frames):
    """Return 6x3 J with rows [v_x,v_y,v_z,omega_x,omega_y,omega_z].

    Input rates are radians/second. Output linear rates are mm/second and
    angular rates radians/second, all in world S. This is point velocity
    at the hip center, not the translational part of a spatial screw twist.
    The top three rows vanish because the source model fixes that center.
    """
    center = frames['g_hip'].translation
    closure = np.zeros((9, 6))
    drive = np.zeros((9, 3))
    for i, level in enumerate(('top', 'middle', 'bottom')):
        drum, joint = frames[f'g_{level}_drum'], frames[f'g_{level}_joint']
        point = frames[f'g_h{i+1}'].translation
        rows = slice(3*i, 3*i+3)
        closure[rows, :3] = -_cross_matrix(point - center)
        closure[rows, 3+i] = -np.cross(joint.rotation[:, 2], point - joint.translation)
        drive[rows, i] = np.cross(drum.rotation[:, 2], point - drum.translation)
    rates, _, rank, singular_values = np.linalg.lstsq(closure, drive, rcond=1e-10)
    if rank < 6 or singular_values[-1] <= 1e-10 * singular_values[0]:
        raise ValueError('Closure is singular: no unique forward velocity Jacobian')
    if not np.allclose(closure @ rates, drive, atol=1e-7, rtol=1e-9):
        raise ValueError('Velocity closure is inconsistent at this configuration')
    return np.vstack((np.zeros((3, 3)), rates[:3]))


def _matrix_text(matrix):
    return '\n'.join('[' + '  '.join(f'{value: .6f}' for value in row) + ']'
                     for row in matrix)


def _inverse_angular_with_condition(jacobian):
    matrix = np.asarray(jacobian, dtype=float)
    if matrix.shape != (6, 3) or not np.isfinite(matrix).all():
        raise ValueError('Expected a finite 6x3 geometric Jacobian')
    angular = matrix[3:]
    singular_values = np.linalg.svd(angular, compute_uv=False)
    if singular_values[0] == 0 or singular_values[-1] <= (
        3 * np.finfo(float).eps * singular_values[0]
    ):
        raise ValueError('Angular Jacobian is rank deficient: no unique inverse')
    condition = float(singular_values[0] / singular_values[-1])
    if condition > MAX_INVERSE_CONDITION:
        raise ValueError(
            f'Angular Jacobian is ill-conditioned (condition number {condition:.3g} '
            f'> {MAX_INVERSE_CONDITION:.0e}); inverse withheld'
        )
    return np.linalg.solve(angular, np.eye(3)), condition


def inverse_angular_jacobian(jacobian):
    """Invert the 3x3 angular block of a supplied 6x3 geometric Jacobian.

    The full 6x3 matrix has no square inverse. The hip center is fixed, so
    its angular block alone maps drum rates to platform angular velocity.
    This inverse maps world omega (rad/s) to drum rates (rad/s); it is not
    an Euler-angle-rate Jacobian or a pseudoinverse of the geometric matrix.
    Raise on rank deficiency or excessive conditioning instead of silently
    returning a least-squares substitute.
    """
    return _inverse_angular_with_condition(jacobian)[0]


def jacobian_outputs(frames):
    """Format both Jacobians from one set of solved linkage frames, without FK.

    Return ``jacobian``, ``inverse_jacobian`` and ``status`` display strings.
    An unavailable inverse does not hide an otherwise valid forward matrix.
    """
    units = (
        'World S: J maps drum rates [rad/s] to hip-center v [mm/s] and '
        'omega [rad/s]. The hip center is fixed. The 6x3 J is rectangular; '
        'the displayed inverse is only its 3x3 angular block, mapping world '
        'omega [rad/s] to drum rates [rad/s].'
    )
    try:
        matrix = manipulator_jacobian(frames)
    except (ValueError, np.linalg.LinAlgError) as error:
        return {
            'jacobian': f'Jacobian unavailable: {error}',
            'inverse_jacobian': f'Inverse angular Jacobian unavailable: {error}',
            'status': units,
        }
    try:
        inverse, condition = _inverse_angular_with_condition(matrix)
        inverse_text = _matrix_text(inverse)
        status = units + f' Angular condition number: {condition:.4g}.'
    except (ValueError, np.linalg.LinAlgError) as error:
        inverse_text = f'Inverse angular Jacobian unavailable: {error}'
        status = units + ' No pseudoinverse is substituted.'
    return {'jacobian': _matrix_text(matrix), 'inverse_jacobian': inverse_text, 'status': status}


def jacobian_text(frames):
    """Backward-compatible 6x3 display, with the original singularity reporting."""
    try:
        matrix = manipulator_jacobian(frames)
    except (ValueError, np.linalg.LinAlgError) as error:
        return f'Jacobian unavailable: {error}'
    return _matrix_text(matrix)
