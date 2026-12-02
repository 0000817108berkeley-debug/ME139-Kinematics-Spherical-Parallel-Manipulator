"""Sweep the platform circle over sampled home-branch orientations.

For each world azimuth, a circle with normal n intersects the sphere at
latitude atan2(-(nx*cos(phi)+ny*sin(phi)), nz). The connected orientation
domain fills the interval between the minimum and maximum latitude.
This constructs a spherical surface, not a convex hull or a filled volume.
The sampled extrema approximate the continuous-domain boundary.
"""
import argparse
import json
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.spatial.transform import Rotation

import kinematics.forward as fk
from plotting.frames.home import PLOTS_DIR, plot_home_frames


def clip_home_artists(ax, low, high):
    """Clip home links and frame arrows before adding the close-up surface."""
    def clip(a, b):
        direction = b-a
        start, stop = 0., 1.
        for j in range(3):
            if abs(direction[j]) < 1e-12:
                if not low[j] <= a[j] <= high[j]:
                    return None
            else:
                t = sorted(((low[j]-a[j])/direction[j], (high[j]-a[j])/direction[j]))
                start, stop = max(start, t[0]), min(stop, t[1])
        return np.array([a+start*direction, a+stop*direction]) if start <= stop else None
    for line in ax.lines:
        points = np.array(line.get_data_3d()).T
        pieces = [clip(a, b) for a, b in zip(points[:-1], points[1:])]
        points = np.vstack([np.vstack((p, [np.nan]*3)) for p in pieces if p is not None]) if any(p is not None for p in pieces) else np.empty((0, 3))
        line.set_data_3d(*points.T)
    for collection in ax.collections:
        if hasattr(collection, '_segments3d'):
            pieces = [clip(np.asarray(a), np.asarray(b)) for a, b in collection._segments3d]
            collection.set_segments([p for p in pieces if p is not None])
        elif hasattr(collection, '_offsets3d'):
            points = np.array(collection._offsets3d).T
            keep = np.all((points >= low) & (points <= high), axis=1)
            collection._offsets3d = tuple(points[keep].T)


def swept_surface(samples, azimuth_samples=721, latitude_samples=61):
    q = samples[:, :3]
    if not np.isfinite(samples).all() or np.any(q < 0) or np.any(q > 30):
        raise ValueError('Expected finite samples with drum inputs in [0,30].')
    normals = Rotation.from_euler('xyz', samples[:, 6:9], degrees=True).as_matrix()[:, :, 2]
    if np.any(normals[:, 2] <= 0):
        raise ValueError('Latitude envelope requires upward platform normals.')
    phi = np.linspace(0, 2*np.pi, azimuth_samples)
    latitudes = np.arctan2(-normals[:, 0, None]*np.cos(phi)
                          -normals[:, 1, None]*np.sin(phi), normals[:, 2, None])
    lower, upper = latitudes.min(axis=0), latitudes.max(axis=0)
    latitude = lower + np.linspace(0, 1, latitude_samples)[:, None]*(upper-lower)
    radius = fk.PLATFORM_RADIUS
    xyz = np.stack(np.broadcast_arrays(radius*np.cos(latitude)*np.cos(phi),
                   radius*np.cos(latitude)*np.sin(phi), radius*np.sin(latitude)), axis=-1)
    assert np.max(np.abs(np.linalg.norm(xyz, axis=-1)-radius)) < 1e-10
    assert np.all(lower <= 1e-10) and np.all(upper >= -1e-10)
    return xyz+fk.HIP_CENTER, lower, upper


def plot_reachable_workspaces():
    samples = np.loadtxt(PLOTS_DIR/'home_branch_workspace_samples.csv', delimiter=',', skiprows=1)
    surface, lower, upper = swept_surface(samples)
    fig, axes = plt.subplots(2, 3, figsize=(19, 13), constrained_layout=True,
                             subplot_kw={'projection': '3d'})
    fig.suptitle('reachable_workspaces\n60 mm platform-circle sweep over the robot home pose',
                 fontsize=19, fontweight='bold')
    phase = np.linspace(0, 2*np.pi, 361)
    circle = np.column_stack((fk.PLATFORM_RADIUS*np.cos(phase),
                             fk.PLATFORM_RADIUS*np.sin(phase), np.zeros_like(phase)))
    circle = circle @ fk.home_g_hip.rotation.T + fk.HIP_CENTER
    views = [(24, 35), (18, 125), (68, 235)]
    for row in range(2):
        for col, (elev, azim) in enumerate(views):
            ax = axes[row, col]
            plot_home_frames(12., ax=ax, show_labels=False, show_legend=False,
                             title=('Home pose + swept surface' if row == 0 else 'Platform close-up'))
            if row == 1:
                clip_home_artists(ax, fk.HIP_CENTER-72, fk.HIP_CENTER+72)
            ax.plot_surface(*np.moveaxis(surface, -1, 0), color='#46b99b', alpha=.30,
                            linewidth=0, antialiased=True, rcount=61, ccount=361)
            for boundary in (surface[0], surface[-1]):
                ax.plot(*boundary.T, color='#006b53', linewidth=1.8)
            ax.plot(*circle.T, color='teal', linewidth=2.2)
            ax.scatter(*fk.HIP_CENTER, marker='x', color='black', s=50)
            ax.view_init(elev=elev, azim=azim)
            if row == 1:
                for setter, center in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), fk.HIP_CENTER):
                    setter(center-72, center+72)
                # Hide labels attached to origins outside the close-up.
                for label in ax.texts:
                    if label.get_text() not in ('hip', 'h1 (top)', 'h2 (middle)', 'h3 (bottom)'):
                        label.set_visible(False)
            ax.tick_params(labelsize=8)
    handles = [Patch(facecolor='#46b99b', alpha=.4, label='Swept circle surface'),
               Line2D([], [], color='#006b53', lw=2, label='Sampled reach boundary'),
               Line2D([], [], color='teal', lw=2, label='Home platform circle'),
               Line2D([], [], color='0.45', lw=1.5, label='Home links'),
               Line2D([], [], color='tab:purple', ls='--', label='Home H-frame triangle')]
    axes[0, 0].legend(handles=handles, loc='upper left', fontsize=8)
    fig.supxlabel('θ₁, θ₂, θ₃ ∈ [0, 30] degrees · home-connected branch · '
                  f'{len(samples):,} sampled orientations · boundary is a numerical approximation', fontsize=11)
    output = PLOTS_DIR/'reachable_workspaces.png'
    fig.savefig(output, dpi=200)
    plt.close(fig)
    report = {'orientation_samples': len(samples), 'radius_mm': float(fk.PLATFORM_RADIUS),
              'center_mm': fk.HIP_CENTER.tolist(),
              'latitude_range_deg': np.rad2deg([lower.min(), upper.max()]).tolist(),
              'boundary': 'sampled envelope on home-connected branch; not certified exact'}
    (PLOTS_DIR/'reachable_workspaces.json').write_text(json.dumps(report, indent=2))
    print(output)
    print(json.dumps(report, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    plot_reachable_workspaces()


if __name__ == "__main__":
    main()
