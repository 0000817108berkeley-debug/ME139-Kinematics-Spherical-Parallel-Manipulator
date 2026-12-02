"""Numerical fixed-center platform closure for concurrent-axis spherical chains."""
import argparse
from itertools import product
import numpy as np
from scipy.optimize import least_squares
from . import forward as fk
from .transforms import RigidTransform


def solve_constrained_frames(theta1=0., theta2=0., theta3=0., *, tolerance_mm=1e-5, passive_guess_deg=None, multistart=True):
    """Find valid branches (not exhaustive), with all external angles in degrees.

    Sphere radius is automatic for the corrected geometry. Solve triangle
    spacing and centroid constraints. Empty solutions means none found, not
    proof of infeasibility. Pass the previous passive angles for branch tracking.
    Joint limits, collisions and H-axis/platform orientation closure are omitted.
    """
    drums = np.asarray([theta1, theta2, theta3], dtype=float)
    guess = np.zeros(3) if passive_guess_deg is None else np.asarray(passive_guess_deg, dtype=float)
    if drums.shape != (3,) or guess.shape != (3,) or not np.isfinite(np.r_[drums, guess]).all():
        raise ValueError('Provide three finite drum angles and three finite passive guesses')
    if not np.isfinite(tolerance_mm) or tolerance_mm <= 0:
        raise ValueError('tolerance_mm must be positive and finite')
    if np.any(drums < fk.DRUM_ANGLE_LIMITS_DEG[0]) or np.any(drums > fk.DRUM_ANGLE_LIMITS_DEG[1]):
        raise ValueError('theta1, theta2, theta3 must each lie in [0, 30] degrees (CCW)')
    center, radius = fk.HIP_CENTER, fk.PLATFORM_RADIUS
    levels = ('top', 'middle', 'bottom')
    drum_rotations = np.array([fk.rotation_z(angle) for angle in drums])
    home_joints = [getattr(fk, f'home_g_{level}_joint') for level in levels]
    rotations = np.array([R @ J.rotation for R, J in zip(drum_rotations, home_joints)])
    origins = np.array([R @ J.translation for R, J in zip(drum_rotations, home_joints)])
    arcs = np.array([getattr(fk, f'{level}_arc_link') for level in levels])
    pairs = ((0, 1), (1, 2), (2, 0))
    first, second = np.array(pairs).T

    # Rz(theta) @ T_home_drum @ inv(T_home_drum) @ T_home_joint
    # simplifies to Rz(theta) @ T_home_joint. The passive Rz(beta) then
    # rotates only the arc's xy components. Precompute its exact sine/cosine
    # coefficients; this avoids building and validating every frame for
    # each residual evaluation. Final accepted frames still use the public FK.
    offset = origins + rotations[:, :, 2] * arcs[:, 2, None]
    cosine = rotations[:, :, 0] * arcs[:, 0, None] + rotations[:, :, 1] * arcs[:, 1, None]
    sine = rotations[:, :, 1] * arcs[:, 0, None] - rotations[:, :, 0] * arcs[:, 1, None]
    side_length = radius * np.sqrt(3)

    def points(beta):
        return offset + np.cos(beta)[:, None] * cosine + np.sin(beta)[:, None] * sine

    def residual(beta):
        P = points(beta) - center
        # All residuals in mm. Center closure removes spurious translation.
        return np.r_[P.mean(axis=0), np.linalg.norm(P[first]-P[second], axis=1)-side_length]

    def jacobian(beta):
        # Exact derivatives of the same centroid and pair-distance equations,
        # with respect to radians (the optimizer's existing internal units).
        derivative = -np.sin(beta)[:, None] * cosine + np.cos(beta)[:, None] * sine
        P = points(beta)
        edges = P[first] - P[second]
        lengths = np.linalg.norm(edges, axis=1)
        directions = np.divide(edges, lengths[:, None], out=np.zeros_like(edges),
                               where=lengths[:, None] > 0)
        jac = np.zeros((6, 3))
        jac[:3] = derivative.T / 3.0
        jac[np.arange(3) + 3, first] = np.sum(directions * derivative[first], axis=1)
        jac[np.arange(3) + 3, second] = -np.sum(directions * derivative[second], axis=1)
        return jac

    target = (fk.home_g_hip.rotation.T @ (fk.home_h_positions-center).T).T
    seeds = [np.deg2rad(guess)]
    if multistart:
        seeds += [np.array(s) for s in product((0., np.pi), repeat=3)]
    solutions, best = [], None
    for seed in seeds:
        fit = least_squares(residual, seed, jac=jacobian,
                            xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=500)
        beta = (fit.x + np.pi) % (2*np.pi) - np.pi
        passive = np.rad2deg(beta)
        P = points(beta)
        U, _, Vt = np.linalg.svd(target.T @ (P-center))
        R = Vt.T @ np.diag([1., 1., np.linalg.det(Vt.T @ U.T)]) @ U.T
        error = float(np.linalg.norm(P-(target @ R.T + center), axis=1).max())
        diagnostic = {'passive_angles_deg': passive, 'max_attachment_error_mm': error,
                      'pair_distance_errors_mm': np.array([
                          np.linalg.norm(P[i]-P[j])-radius*np.sqrt(3) for i, j in pairs])}
        if best is None or error < best['max_attachment_error_mm']:
            best = diagnostic
        if error <= tolerance_mm and not any(
                np.linalg.norm((passive-s['passive_angles_deg']+180)%360-180) < 1e-3 for s in solutions):
            frames = fk.calculate_frames(*drums, *passive)
            frames['g_hip'] = RigidTransform(R, center)
            solutions.append({**diagnostic, 'frames': frames})
    solutions.sort(key=lambda s: np.linalg.norm((s['passive_angles_deg']-guess+180)%360-180))
    return {'solutions': solutions, 'best_candidate': best, 'search_exhaustive': False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--thetas', nargs=3, type=float, default=[0., 0., 0.])
    args = parser.parse_args(argv)
    result = solve_constrained_frames(*args.thetas)
    print('Valid branches found:', len(result['solutions']))
    print('Best numerical candidate:', result['best_candidate'])


if __name__ == '__main__':
    main()
