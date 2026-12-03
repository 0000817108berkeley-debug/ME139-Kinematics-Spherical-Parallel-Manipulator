"""Coordinate-frame plotting: home, independent, and constrained views.

Run ``python -m plotting.frames --help`` for the shared command entry point.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

import kinematics.forward as fk
from kinematics.forward import calculate_frames, h_distance_changes
from kinematics.closure import solve_constrained_frames
from plotting import PLOTS_DIR


# Plot home coordinate frames. Run directly, or use --save home_frames.png.


def plot_home_frames(axis_length=15.0, poses=None, title="Robot home coordinate frames",
                     hip_label="hip", ax=None, show_labels=True, show_legend=True):
    """Return a figure and 3D axes; all origins and axes are expressed in world mm."""
    if not np.isfinite(axis_length) or axis_length <= 0:
        raise ValueError("axis_length must be positive and finite")

    if poses is None:
        poses = {"g_S": fk.g_S}
        for level in ("top", "middle", "bottom"):
            for part in ("drum", "joint"):
                key = f"g_{level}_{part}"
                poses[key] = getattr(fk, "home_" + key)
        for part in ("h1", "h2", "h3", "hip"):
            poses[f"g_{part}"] = getattr(fk, f"home_g_{part}")

    frames = [("S (world)", poses["g_S"])]
    for level in ("top", "middle", "bottom"):
        frames.extend([
            (f"{level} drum", poses[f"g_{level}_drum"]),
            (f"{level} joint", poses[f"g_{level}_joint"]),
        ])
    frames.extend([
        ("h1 (top)", poses["g_h1"]),
        ("h2 (middle)", poses["g_h2"]),
        ("h3 (bottom)", poses["g_h3"]),
    ])
    if poses["g_hip"] is not None:
        frames.append((hip_label, poses["g_hip"]))

    if ax is None:
        fig = plt.figure(figsize=(11, 9), constrained_layout=True)
        ax = fig.add_subplot(111, projection="3d")
    else:
        fig = ax.figure
    colors = ("tab:red", "tab:green", "tab:blue")
    bounds = []
    for label, pose in frames:
        origin = pose.translation
        bounds.append(origin)
        ax.scatter(*origin, color="black", s=18)
        for direction, color in zip(pose.rotation.T, colors):
            arrow = axis_length * direction
            ax.quiver(*origin, *arrow, color=color, arrow_length_ratio=0.2)
            bounds.append(origin + arrow)
        if show_labels or label.startswith("h"):
            ax.text(*(origin + np.array([2.0, 2.0, 2.0])), label, fontsize=8)

    # Lines show endpoint connectivity, not the physical curved shape of the links.
    for index, level in enumerate(("top", "middle", "bottom"), start=1):
        points = np.array([
            poses[f"g_{level}_drum"].translation,
            poses[f"g_{level}_joint"].translation,
            poses[f"g_h{index}"].translation,
        ])
        ax.plot(*points.T, color="0.45", linewidth=1.5)

    triangle = np.array([
        poses["g_h1"].translation, poses["g_h2"].translation,
        poses["g_h3"].translation, poses["g_h1"].translation,
    ])
    ax.plot(*triangle.T, color="tab:purple", linestyle="--", linewidth=1.2)
    # Hip-relative attachment transforms describe these same H frames, so they
    # are not plotted again as if their local translations were world positions.

    bounds = np.array(bounds)
    center = (bounds.min(axis=0) + bounds.max(axis=0)) / 2
    half_span = 0.55 * np.ptp(bounds, axis=0).max()
    for setter, midpoint in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), center):
        setter(midpoint - half_span, midpoint + half_span)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel("World X (mm)")
    ax.set_ylabel("World Y (mm)")
    ax.set_zlabel("World Z (mm)")
    ax.set_title(title)
    ax.view_init(elev=24, azim=35)
    legend_handles = [
        Line2D([0], [0], color=color, label=f"Local {axis}")
        for axis, color in zip("xyz", colors)
    ] + [
        Line2D([0], [0], color="0.45", label="Link endpoints"),
        Line2D([0], [0], color="tab:purple", linestyle="--", label="H-frame triangle"),
    ]
    if show_legend:
        ax.legend(handles=legend_handles, loc="upper left")
    return fig, ax


# Plot six random six-angle configurations without rigid-platform constraints.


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


# Plot six three-angle inputs using the fixed-center constrained solver.
# 
# Infeasible inputs show the best numerical candidate as a clearly
# marked diagnostic, not a valid rigid-platform pose. No geometry is modified.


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


# Command-line entry point.

def _run_home(args):
    figure, _ = plot_home_frames(args.axis_length)
    if args.save:
        PLOTS_DIR.mkdir(parents=True, exist_ok=True)
        # Keep generated images in the ignored directory, even if given a path.
        output_path = PLOTS_DIR / Path(args.save).name
        figure.savefig(output_path, dpi=180)
        print(f"Saved plot to {output_path}")
        plt.close(figure)
    else:
        plt.show()


def _run_independent(args):
    from plotting.equations import save_equation_sheet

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


def _run_constrained(args):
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    views = parser.add_subparsers(dest="view", required=True)

    home = views.add_parser("home", help="Plot the home coordinate frames")
    home.add_argument("--axis-length", type=float, default=15.0, help="Frame arrow length in mm")
    home.add_argument("--save", metavar="FILENAME", help="Save an image in plots/ instead of opening a window")
    home.set_defaults(run=_run_home)

    independent = views.add_parser("independent", help="Plot six independent six-angle configurations")
    independent.add_argument("--angle-min", type=float, default=-45.0, help="Minimum passive-joint sampled angle (degrees)")
    independent.add_argument("--angle-max", type=float, default=45.0, help="Maximum passive-joint sampled angle (degrees)")
    independent.add_argument("--seed", type=int, help="Random seed for reproducible samples")
    independent.add_argument("--axis-length", type=float, default=15.0)
    independent.add_argument("--save", metavar="FILENAME", help="Save into plots/ instead of opening a window")
    independent.set_defaults(run=_run_independent)

    constrained = views.add_parser("constrained", help="Plot six fixed-center constrained configurations")
    constrained.add_argument("--seed", type=int, default=139)
    constrained.add_argument("--angle-min", type=float, default=0.)
    constrained.add_argument("--angle-max", type=float, default=30.)
    constrained.add_argument("--save", metavar="FILENAME", help="Save in plots/ instead of opening a window")
    constrained.set_defaults(run=_run_constrained)

    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
