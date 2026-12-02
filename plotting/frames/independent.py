"""Plot six random six-angle configurations without rigid-platform constraints."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from kinematics.forward import calculate_frames, h_distance_changes
from plotting.frames.home import PLOTS_DIR, plot_home_frames
from plotting.equations.frame_transforms import save_equation_sheet


def plot_independent_frames(angle_min=-45.0, angle_max=45.0, seed=None, axis_length=15.0):
    """Return (figure, 2x3 axes, 6x6 degree vectors), sampled independently.

    Drums are sampled in [0, 30] degrees. angle_min/max apply only to passive joints.
    A fixed seed reproduces the same configurations.
    """
    if not np.isfinite([angle_min, angle_max]).all() or angle_min >= angle_max:
        raise ValueError("Angle bounds must be finite with min < max")
    rng = np.random.default_rng(seed)
    vectors = rng.uniform(angle_min, angle_max, size=(6, 6))
    vectors[:, :3] = rng.uniform(0.0, 30.0, size=(6, 3))
    figure, axes = plt.subplots(2, 3, figsize=(19, 13),
                               subplot_kw={"projection": "3d"}, constrained_layout=True)
    figure.suptitle("Independent frames: six random joint vectors\n"
                   "Angles in degrees; no constraints between H origins; hip is a visualization fit",
                   fontsize=15)
    for index, (ax, angles) in enumerate(zip(axes.flat, vectors), 1):
        poses = calculate_frames(*angles)
        changes = h_distance_changes(poses)
        angle_text = ", ".join(f"{angle:.1f}" for angle in angles)
        plot_home_frames(axis_length, poses, f"Sample {index}: [{angle_text}]",
                         hip_label="hip (fit)", ax=ax, show_labels=False, show_legend=False)
        ax.title.set_fontsize(10)
        ax.tick_params(labelsize=8)
        distance_text = ", ".join(f"{delta:+.1f}" for delta in changes.values())
        ax.text2D(0.02, 0.96, f"H distance changes (12, 23, 31), mm: {distance_text}",
                  transform=ax.transAxes, fontsize=8)
        if poses["g_hip"] is None:
            ax.text2D(0.02, 0.07, "Hip fit undefined: collinear H origins", transform=ax.transAxes)

    # Identical limits and equal xyz scaling make the six panels comparable.
    lower = np.min([[ax.get_xlim()[0], ax.get_ylim()[0], ax.get_zlim()[0]]
                    for ax in axes.flat], axis=0)
    upper = np.max([[ax.get_xlim()[1], ax.get_ylim()[1], ax.get_zlim()[1]]
                    for ax in axes.flat], axis=0)
    center = (lower + upper) / 2
    half_span = (upper - lower).max() / 2
    for ax in axes.flat:
        for setter, midpoint in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), center):
            setter(midpoint - half_span, midpoint + half_span)
    axes[0, 0].legend(handles=[
        Line2D([0], [0], color=color, label=f"Local {axis}")
        for axis, color in zip("xyz", ("tab:red", "tab:green", "tab:blue"))
    ] + [Line2D([0], [0], color="0.45", label="Links"),
         Line2D([0], [0], color="tab:purple", linestyle="--", label="H triangle")],
         loc="upper left", fontsize=7)
    return figure, axes, vectors


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--angle-min", type=float, default=-45.0, help="Minimum passive-joint sampled angle (degrees)")
    parser.add_argument("--angle-max", type=float, default=45.0, help="Maximum passive-joint sampled angle (degrees)")
    parser.add_argument("--seed", type=int, help="Random seed for reproducible samples")
    parser.add_argument("--axis-length", type=float, default=15.0)
    parser.add_argument("--save", metavar="FILENAME", help="Save into plots/ instead of opening a window")
    args = parser.parse_args(argv)
    print(f"Saved equations to {save_equation_sheet()}")
    fig, _, vectors = plot_independent_frames(args.angle_min, args.angle_max, args.seed, args.axis_length)
    print("Rows: samples 1-6; columns: theta1 through theta6 (degrees)")
    print(np.array2string(vectors, precision=3))
    if args.save:
        PLOTS_DIR.mkdir(parents=True, exist_ok=True)
        output = PLOTS_DIR / Path(args.save).name
        fig.savefig(output, dpi=180)
        print(f"Saved plot to {output}")
        plt.close(fig)
    else:
        plt.show()


if __name__ == "__main__":
    main()
