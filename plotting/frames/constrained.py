"""Plot six three-angle inputs using the fixed-center constrained solver.

Infeasible inputs show the best numerical candidate as a clearly
marked diagnostic, not a valid rigid-platform pose. No geometry is modified.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import kinematics.forward as fk
from kinematics.closure import solve_constrained_frames
from plotting.frames.home import PLOTS_DIR, plot_home_frames


def plot_constrained_frames(joint_vectors=None, seed=139, angle_min=0., angle_max=30.):
    """Return figure, 2x3 axes, six input vectors, and solver results (degrees)."""
    if joint_vectors is None:
        if not np.isfinite([angle_min, angle_max]).all() or not 0 <= angle_min < angle_max <= 30:
            raise ValueError("Require 0 <= angle_min < angle_max <= 30 degrees")
        joint_vectors = np.vstack((np.zeros(3),
            np.random.default_rng(seed).uniform(angle_min, angle_max, (5, 3))))
    vectors = np.asarray(joint_vectors, dtype=float)
    if vectors.shape != (6, 3) or not np.isfinite(vectors).all():
        raise ValueError("joint_vectors must be a finite 6x3 array in degrees")
    fig, axes = plt.subplots(2, 3, figsize=(19, 13), constrained_layout=True,
                             subplot_kw={"projection": "3d"})
    fig.suptitle("Fixed hip center | 60 mm radius | 120-degree attachment spacing\n"
                 "Inputs: theta1, theta2, theta3 (degrees). Red panels are diagnostic only.", fontsize=15)
    results, plotted = [], []
    for index, (ax, vector) in enumerate(zip(axes.flat, vectors), 1):
        result = solve_constrained_frames(*vector)
        results.append(result)
        title = f"Sample {index}: " + np.array2string(vector, precision=1)
        valid = bool(result["solutions"])
        if valid:
            # Prefer the branch nearest zero passive angles; no continuity implied.
            selected = min(result["solutions"], key=lambda s: np.linalg.norm(s["passive_angles_deg"]))
            frames = selected["frames"]
            status = f"VALID ({len(result['solutions'])} branches); error {selected['max_attachment_error_mm']:.2g} mm"
        elif result["best_candidate"] is not None:
            selected = result["best_candidate"]
            frames = fk.calculate_frames(*vector, *selected["passive_angles_deg"])
            frames["g_hip"] = None  # Do not show an unconstrained hip fit as physical.
            status = f"NO SOLUTION FOUND: best error {selected['max_attachment_error_mm']:.3f} mm"
        else:
            ax.set_title(title, fontsize=11)
            ax.text2D(.05, .5, "NO SOLUTION\nNumerical search found no valid closure.\nThis does not prove infeasibility.",
                      color="firebrick", transform=ax.transAxes)
            continue
        plot_home_frames(12., frames, title, ax=ax, show_labels=False, show_legend=False)
        ax.title.set_fontsize(11)
        ax.text2D(.02, .95, status, color="darkgreen" if valid else "firebrick", fontsize=9,
                  transform=ax.transAxes)
        passive_text = np.array2string(selected["passive_angles_deg"], precision=2)
        ax.text2D(.02, .90, f"theta4-6: {passive_text}" + ("" if valid else " (candidate only)"),
                  fontsize=8, transform=ax.transAxes)
        center = fk.home_g_hip.translation
        ax.scatter(*center, marker="x", color="black", s=45)
        if valid:
            t = np.linspace(0, 2*np.pi, 150)
            circle = np.column_stack((60*np.cos(t), 60*np.sin(t), np.zeros_like(t)))
            world_circle = circle @ frames["g_hip"].rotation.T + center
            ax.plot(*world_circle.T, color="teal", linewidth=1)
        else:
            ax.set_facecolor("#fff5f5")
            ax.text2D(.02, .04, "Shown: best candidate chains; closure not achieved.",
                      fontsize=8, color="firebrick", transform=ax.transAxes)
        plotted.append(ax)
    if plotted:
        limits = np.array([[ax.get_xlim(), ax.get_ylim(), ax.get_zlim()] for ax in plotted])
        low, high = limits[:, :, 0].min(axis=0), limits[:, :, 1].max(axis=0)
        mid, half = (low+high)/2, (high-low).max()/2
        for ax in plotted:
            for setter, value in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), mid):
                setter(value-half, value+half)
    return fig, axes, vectors, results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=139)
    parser.add_argument("--angle-min", type=float, default=0.)
    parser.add_argument("--angle-max", type=float, default=30.)
    parser.add_argument("--save", metavar="FILENAME", help="Save in plots/ instead of opening a window")
    args = parser.parse_args(argv)
    fig, _, vectors, results = plot_constrained_frames(seed=args.seed, angle_min=args.angle_min,
                                                       angle_max=args.angle_max)
    for vector, result in zip(vectors, results):
        print(vector, 'valid branches:', len(result['solutions']), 'best:', result['best_candidate'])
    if args.save:
        PLOTS_DIR.mkdir(exist_ok=True)
        output = PLOTS_DIR / Path(args.save).name
        fig.savefig(output, dpi=180)
        plt.close(fig)
        print(f"Saved {output}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
