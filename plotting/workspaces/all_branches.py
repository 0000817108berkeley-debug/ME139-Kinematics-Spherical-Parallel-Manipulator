"""Sample drum space, passive space and world-XYZ hip orientation workspace."""
from plotting.paths import PLOTS_DIR
import argparse
from itertools import product
from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation

from kinematics.closure import solve_constrained_frames
from kinematics.forward import HIP_CENTER


def plot_workspaces(samples_per_axis=5):
    """Sample all branches found at a regular grid; do not claim exhaustive reachability.

    Angles in degrees. Passive angles use [-180,180). Euler convention is
    extrinsic (fixed-world) xyz: R = Rz(gamma) Ry(beta) Rx(alpha).
    Joint limits for passive angles and collision constraints are not modeled.
    """
    if samples_per_axis < 2:
        raise ValueError('samples_per_axis must be at least 2')
    grid = np.linspace(0., 30., samples_per_axis)
    inputs = np.array(list(product(grid, repeat=3)))
    counts, rows, singular = [], [], 0
    for n, q in enumerate(inputs):
        result = solve_constrained_frames(*q)
        counts.append(len(result['solutions']))
        for solution in result['solutions']:
            pose = solution['frames']['g_hip']
            np.testing.assert_allclose(pose.translation, HIP_CENTER, atol=1e-10)
            with warnings.catch_warnings(record=True) as messages:
                warnings.simplefilter('always')
                angles = Rotation.from_matrix(pose.rotation).as_euler('xyz', degrees=True)
            singular += bool(messages)
            np.testing.assert_allclose(Rotation.from_euler('xyz', angles, degrees=True).as_matrix(),
                                       pose.rotation, atol=1e-8)
            rows.append(np.r_[q, solution['passive_angles_deg'], angles,
                              solution['max_attachment_error_mm']])
        if (n+1) % 25 == 0 or n+1 == len(inputs):
            print(f'Solved {n+1}/{len(inputs)} inputs; {len(rows)} valid branch samples', flush=True)
    data = np.array(rows).reshape(-1, 10)
    counts = np.array(counts)
    fig = plt.figure(figsize=(21, 8), constrained_layout=True)
    axes = [fig.add_subplot(1, 3, i+1, projection='3d') for i in range(3)]
    fig.suptitle('Sampled kinematic workspaces | drum limits: 0 to 30 degrees CCW\n'
                 f'{len(inputs)} grid inputs; {np.count_nonzero(counts)} with solutions; '
                 f'{len(data)} assembly-branch samples (all branches found)', fontsize=17)
    good = counts > 0
    axes[0].scatter(*inputs[good].T, color='#176B9B', s=22, alpha=.75, label='Closure found')
    if (~good).any():
        axes[0].scatter(*inputs[~good].T, color='firebrick', marker='x', label='No solution found')
    axes[0].set_title('Actuated joint space', fontsize=14)
    axes[0].legend(loc='upper left', fontsize=9)
    for setter in (axes[0].set_xlim, axes[0].set_ylim, axes[0].set_zlim):
        setter(0, 30)
    if len(data):
        for ax, cols in ((axes[1], slice(3, 6)), (axes[2], slice(6, 9))):
            points = ax.scatter(*data[:, cols].T, c=data[:, 0], vmin=0, vmax=30,
                                cmap='viridis', s=12, alpha=.7)
        fig.colorbar(points, ax=axes[1:], shrink=.65, pad=.05, label='Input theta1 (degrees)')
    axes[1].set_title('Reachable passive angles (sampled)', fontsize=14)
    axes[2].set_title('Hip orientation workspace (sampled)', fontsize=14)
    for setter in (axes[1].set_xlim, axes[1].set_ylim, axes[1].set_zlim):
        setter(-180, 180)
    axes[2].set_xlim(-180, 180); axes[2].set_ylim(-90, 90); axes[2].set_zlim(-180, 180)
    labels = [('theta1', 'theta2', 'theta3'), ('theta4', 'theta5', 'theta6'), ('alpha', 'beta', 'gamma')]
    for ax, names in zip(axes, labels):
        ax.set_xlabel(names[0]+' (deg)'); ax.set_ylabel(names[1]+' (deg)'); ax.set_zlabel(names[2]+' (deg)')
        ax.set_box_aspect((1, 1, 1)); ax.view_init(elev=23, azim=35)
    fig.supxlabel('World XYZ Euler angles: R = Rz(gamma) Ry(beta) Rx(alpha). '
                  'Angle wrapping creates seams; Euler angles are nonunique at beta = +/-90 degrees.\n'
                  'Finite sampling; branch search is not exhaustive. Passive limits and collisions are not imposed. '
                  'Disconnected branches need not be accessible from home.', fontsize=11)
    output = PLOTS_DIR
    output.mkdir(exist_ok=True)
    path = output/'joint_and_orientation_workspaces.png'
    fig.savefig(path, dpi=180)
    np.savetxt(output/'workspace_samples.csv', data, delimiter=',', comments='',
               header='theta1_deg,theta2_deg,theta3_deg,theta4_deg,theta5_deg,theta6_deg,alpha_deg,beta_deg,gamma_deg,max_error_mm')
    np.savetxt(output/'workspace_inputs.csv', np.column_stack((inputs,counts)), delimiter=',', comments='',
               header='theta1_deg,theta2_deg,theta3_deg,branches_found')
    print(f'Saved {path}; Euler singularity warnings: {singular}', flush=True)
    return fig, data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples-per-axis', type=int, default=5)
    parser.add_argument('--show', action='store_true')
    args = parser.parse_args(argv)
    fig, _ = plot_workspaces(args.samples_per_axis)
    if args.show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()
