"""Plot home coordinate frames. Run directly, or use --save home_frames.png."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import forward_kinematics as fk

PLOTS_DIR = Path(__file__).resolve().parent / "plots"


def plot_home_frames(axis_length=15.0):
    """Return a figure and 3D axes; all origins and axes are expressed in world mm."""
    if not np.isfinite(axis_length) or axis_length <= 0:
        raise ValueError("axis_length must be positive and finite")

    frames = [("S (world)", fk.g_S)]
    for level in ("top", "middle", "bottom"):
        frames.extend([
            (f"{level} drum", getattr(fk, f"home_g_{level}_drum")),
            (f"{level} joint", getattr(fk, f"home_g_{level}_joint")),
        ])
    frames.extend([
        ("h1 (top)", fk.home_g_h1),
        ("h2 (middle)", fk.home_g_h2),
        ("h3 (bottom)", fk.home_g_h3),
        ("hip", fk.home_g_hip),
    ])

    fig = plt.figure(figsize=(11, 9), constrained_layout=True)
    ax = fig.add_subplot(111, projection="3d")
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
        ax.text(*(origin + np.array([2.0, 2.0, 2.0])), label, fontsize=8)

    # Lines show endpoint connectivity, not the physical curved shape of the links.
    for index, level in enumerate(("top", "middle", "bottom"), start=1):
        points = np.array([
            getattr(fk, f"home_g_{level}_drum").translation,
            getattr(fk, f"home_g_{level}_joint").translation,
            getattr(fk, f"home_g_h{index}").translation,
        ])
        ax.plot(*points.T, color="0.45", linewidth=1.5)

    triangle = np.array([
        fk.home_g_h1.translation, fk.home_g_h2.translation,
        fk.home_g_h3.translation, fk.home_g_h1.translation,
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
    ax.set_title("Robot home coordinate frames")
    ax.view_init(elev=24, azim=35)
    ax.legend(handles=[
        Line2D([0], [0], color=color, label=f"Local {axis}")
        for axis, color in zip("xyz", colors)
    ] + [
        Line2D([0], [0], color="0.45", label="Link endpoints"),
        Line2D([0], [0], color="tab:purple", linestyle="--", label="H-frame triangle"),
    ], loc="upper left")
    return fig, ax


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--axis-length", type=float, default=15.0, help="Frame arrow length in mm")
    parser.add_argument("--save", metavar="FILENAME", help="Save an image in plots/ instead of opening a window")
    args = parser.parse_args()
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
