"""Piecewise-linear solid envelopes from the sampled workspace CSVs.

Connect only adjacent input tetrahedra with locally matched passive branches.
Discard large jumps and coordinate-wrap crossings. These meshes approximate
sampled reachable sets, not certified continuous workspace boundaries.
"""
from plotting.paths import PLOTS_DIR
from collections import Counter
from itertools import combinations, product
from pathlib import Path
import argparse

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from scipy.spatial import Delaunay, ConvexHull


def boundary_faces(tetrahedra):
    counts = Counter(tuple(sorted(face)) for tet in tetrahedra for face in combinations(tet, 3))
    return np.array([face for face, n in counts.items() if n == 1], dtype=int).reshape(-1, 3)


def plot_workspace_solids():
    folder = PLOTS_DIR
    data = np.atleast_2d(np.loadtxt(folder/'workspace_samples.csv', delimiter=',', skiprows=1))
    inputs = np.atleast_2d(np.loadtxt(folder/'workspace_inputs.csv', delimiter=',', skiprows=1))[:, :3]
    lookup = {tuple(q): np.flatnonzero(np.all(data[:, :3] == q, axis=1)) for q in inputs}
    tetrahedra = []
    for tet in Delaunay(inputs).simplices:
        groups = [lookup[tuple(inputs[k])] for k in tet]
        if any(len(g) == 0 for g in groups):
            continue
        for anchor in groups[0]:
            chosen = [anchor]
            for group in groups[1:]:
                distances = np.linalg.norm(data[group, 3:6]-data[anchor, 3:6], axis=1)
                chosen.append(group[np.argmin(distances)])
            passive = data[chosen, 3:6]
            # Conservative local matching: retain only smooth small changes,
            # with no +/-180 seam crossing in the displayed chart.
            if max(np.linalg.norm(passive[a]-passive[b]) for a,b in combinations(range(4), 2)) > 60:
                continue
            # Require reciprocal nearest matches for all adjacent vertices.
            if any(groups[b][np.argmin(np.linalg.norm(data[groups[b],3:6]-data[chosen[a],3:6],axis=1))]
                   != chosen[b] for a in range(4) for b in range(4) if a != b):
                continue
            tetrahedra.append(tuple(sorted(chosen)))
    tetrahedra = sorted(set(tetrahedra))
    passive_faces = boundary_faces(tetrahedra)
    orientation_tets = [tet for tet in tetrahedra
                        if np.all(np.ptp(data[list(tet), 6:9], axis=0) < 90)]
    orientation_faces = boundary_faces(orientation_tets)
    if not len(passive_faces) or not len(orientation_faces):
        raise ValueError('Insufficient connected samples; regenerate workspace_samples.csv with a denser grid')
    fig = plt.figure(figsize=(21, 8), constrained_layout=True)
    axes = [fig.add_subplot(1,3,i+1,projection='3d') for i in range(3)]
    fig.suptitle('Solid workspace envelopes | drum limits: 0 to 30 degrees CCW\n'
                 'Exact input cube; passive and orientation surfaces interpolate locally matched solution branches', fontsize=17)
    cube = np.array(list(product((0.,30.), repeat=3)))
    axes[0].add_collection3d(Poly3DCollection(cube[ConvexHull(cube).simplices],
                             facecolor='#3182bd',edgecolor='#165786',linewidth=.6,alpha=.65))
    cmap = plt.get_cmap('viridis')
    for ax, cols, faces in ((axes[1],slice(3,6),passive_faces),
                           (axes[2],slice(6,9),orientation_faces)):
        vertices = data[:,cols]
        colors = cmap(data[faces,0].mean(axis=1)/30)
        ax.add_collection3d(Poly3DCollection(vertices[faces], facecolors=colors,
                                             edgecolors='none', alpha=.85))
    for setter in (axes[0].set_xlim, axes[0].set_ylim, axes[0].set_zlim): setter(0,30)
    for setter in (axes[1].set_xlim, axes[1].set_ylim, axes[1].set_zlim): setter(-180,180)
    axes[2].set_xlim(-180,180); axes[2].set_ylim(-90,90); axes[2].set_zlim(-180,180)
    titles = ['Allowed drum inputs','Passive-angle envelope (approximate)','Orientation envelope (approximate)']
    labels = [('theta1','theta2','theta3'),('theta4','theta5','theta6'),('alpha','beta','gamma')]
    for ax,title,names in zip(axes,titles,labels):
        ax.set_title(title,fontsize=14)
        ax.set_xlabel(names[0]+' (deg)'); ax.set_ylabel(names[1]+' (deg)'); ax.set_zlabel(names[2]+' (deg)')
        ax.set_box_aspect((1,1,1)); ax.view_init(elev=23,azim=35)
    fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0,30),cmap=cmap),ax=axes[1:],
                 shrink=.65,pad=.05,label='Input theta1 (degrees)')
    fig.supxlabel('World XYZ Euler convention: R = Rz(gamma) Ry(beta) Rx(alpha). Wrap seams and large jumps are not connected.\n'
                  'Interpolated interiors are not individually validated; gaps may reflect sampling or branch matching. '
                  'No collision or passive-angle limits.',fontsize=11)
    path = folder/'joint_and_orientation_workspace_solids.png'
    fig.savefig(path,dpi=180)
    print(f'Saved {path}\nPassive tetrahedra: {len(tetrahedra)}; orientation tetrahedra: {len(orientation_tets)}')
    return fig


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--show',action='store_true')
    args=parser.parse_args(argv)
    figure=plot_workspace_solids()
    if args.show: plt.show()
    else: plt.close(figure)


if __name__ == "__main__":
    main()
