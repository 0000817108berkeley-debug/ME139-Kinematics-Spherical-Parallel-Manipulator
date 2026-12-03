"""Workspace plots: branch samples, mapped boundaries, sweeps, solids, and slides.

Run ``python -m plotting.workspaces --help`` for the shared command entry point.
Each rendering method retains its distinct sampling and branch assumptions.
"""
import argparse
from collections import Counter
from itertools import combinations, product
import json
import warnings

import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Annotation
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from scipy.spatial import ConvexHull, Delaunay
from scipy.spatial.transform import Rotation

import kinematics.forward as fk
from kinematics.closure import solve_constrained_frames
from kinematics.forward import HIP_CENTER
from kinematics.home import home_branch_pose, passive_angles, hip_angles
from kinematics.workspace import (
    build_intermediate_surface, orientation_axis_limits, find_constant_yaw_chord,
)
from plotting import PLOTS_DIR
from plotting.frames import plot_home_frames


# Sample drum space, passive space and world-XYZ hip orientation workspace.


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


# Continuous home-branch images of the permitted input cube.


class EndpointLabel(Annotation):
    """A screen-offset label that follows its 3D endpoint when rotated."""
    def __init__(self, text, point, offset):
        super().__init__(text, xy=(0,0), xytext=offset, textcoords='offset points',
                         fontsize=11, fontweight='bold', color='#604900',
                         va='bottom' if offset[1]>0 else 'top',
                         bbox=dict(boxstyle='round,pad=.2',facecolor='#fff8db',
                                   edgecolor='#b69a44',alpha=.95),
                         arrowprops=dict(arrowstyle='-',color='#765e20',lw=.8),
                         annotation_clip=False,zorder=130)
        self.point=point

    def draw(self, renderer):
        x,y,_=proj3d.proj_transform(*self.point,self.axes.get_proj())
        self.xy=(x,y)
        super().draw(renderer)


def plot_home_branch_workspaces(n=13, reuse_samples=False):
    if n < 2:
        raise ValueError('n must be at least 2')
    q = np.array(list(product(np.linspace(0,30,n), repeat=3)))
    folder=PLOTS_DIR; folder.mkdir(exist_ok=True)
    cached = None
    if reuse_samples:
        cached = np.loadtxt(folder/'home_branch_workspace_samples.csv',delimiter=',',skiprows=1)
        if cached.shape != (len(q),9) or not np.allclose(cached[:,:3],q):
            raise ValueError('Saved samples do not match the requested grid')
        cached_error=json.loads((folder/'home_branch_geometry.json').read_text())['maximum_closure_error_mm']
    passive, euler, errors = [], [], []
    for i, angles in enumerate(q):
        result = home_branch_pose(*angles) if cached is None else {
            'passive_angles_deg':cached[i,3:6], 'euler_xyz_deg':cached[i,6:9],
            'max_attachment_error_mm':cached_error}
        passive.append(result['passive_angles_deg']); euler.append(result['euler_xyz_deg'])
        errors.append(result['max_attachment_error_mm'])
        if (i+1)%50 == 0 or i+1 == len(q):
            print(f'Home-branch samples: {i+1}/{len(q)}',flush=True)
    passive, euler = np.array(passive), np.array(euler)
    # Common drum rotation cancels from closure: passive angles depend on only
    # two relative inputs. Triangulate that 2D domain, not a fictitious 3D volume.
    geometry = build_intermediate_surface(np.column_stack((q, passive, euler)))
    unique = geometry['relative_inputs']
    indices = geometry['sample_indices']
    surface = geometry['passive_angles'][geometry['triangles']]
    # Orthogonal distances in angle-coordinate space, with equal degree units.
    p=passive[indices]; center=p.mean(axis=0)
    _,_,vh=np.linalg.svd(p-center,full_matrices=False)
    plane_dist=(p-center)@vh[-1]
    plane_rms=float(np.sqrt(np.mean(plane_dist**2)))
    # Map the six cube faces to Euler space. Do not connect any wrap seam.
    indices3 = np.arange(len(q)).reshape(n,n,n)
    triangles = []
    for dim in range(3):
        for side in (0,n-1):
            face=np.take(indices3,side,axis=dim)
            for a in range(n-1):
                for b in range(n-1):
                    triangles.extend([(face[a,b],face[a+1,b],face[a+1,b+1]),
                                      (face[a,b],face[a+1,b+1],face[a,b+1])])
    triangles=np.array(triangles)
    if np.any(np.ptp(euler[triangles],axis=1)>90):
        raise RuntimeError('Euler seam encountered: use another orientation chart before meshing')
    limits=orientation_axis_limits()
    (folder/'orientation_axis_limits.json').write_text(json.dumps(limits,indent=2))
    chord_path=folder/'constant_yaw_chord.json'
    if reuse_samples and chord_path.exists():
        chord=json.loads(chord_path.read_text())
    else:
        chord=find_constant_yaw_chord(q,euler)
        chord_path.write_text(json.dumps(chord,indent=2))
    fig=plt.figure(figsize=(39,33),constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=.45,h_pad=.18,wspace=.03,hspace=.04)
    grid=fig.add_gridspec(4,5,width_ratios=[1,1,.40,1,2.05],height_ratios=[1,1,1,.20])
    views=[(24,35), (18,125), (65,235)]
    for row,(elevation,azimuth) in enumerate(views):
        axes=[fig.add_subplot(grid[row,i],projection='3d') for i in (0,1,3,4)]
        arrow_ax=fig.add_subplot(grid[row,2])
        arrow_ax.set_axis_off()
        arrow_ax.annotate('',xy=(.94,.50),xytext=(.06,.50),
                          xycoords='axes fraction',textcoords='axes fraction',
                          arrowprops=dict(arrowstyle='simple,head_length=1.0,head_width=1.15,tail_width=.45',
                                          facecolor='#267347',edgecolor='none',mutation_scale=30))
        arrow_ax.text(.5,.56,'Impose rigidity constraint',transform=arrow_ax.transAxes,
                      ha='center',va='bottom',fontsize=10,fontweight='bold',color='#205d3a')
        cube=np.array(list(product((0.,30.),repeat=3)))
        free_cube=np.array(list(product((0.,360.),repeat=3)))
        meshes=[cube[ConvexHull(cube).simplices],free_cube[ConvexHull(free_cube).simplices],surface,euler[triangles]]
        colors=['#3182bd','#b5e6a2','#22a884','#6656a6']
        for ax,mesh,color in zip(axes,meshes,colors):
            normals = np.cross(mesh[:,1]-mesh[:,0], mesh[:,2]-mesh[:,0])
            normals /= np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-14)
            light = np.array([-.3,-.5,1.]); light /= np.linalg.norm(light)
            shades = .45 + .55*np.abs(normals@light)
            facecolors = shades[:,None]*np.array(to_rgb(color))
            is_cube=ax in axes[:2]
            ax.add_collection3d(Poly3DCollection(mesh,facecolors=facecolors,edgecolors='none',
                                                alpha=.32 if is_cube else 1.))
            if is_cube:
                # Draw the twelve edges through translucent faces, including
                # rear edges; avoid displaying triangulation diagonals.
                ax.computed_zorder=False
            flat=mesh.reshape(-1,3)
            ax.auto_scale_xyz(flat[:,0],flat[:,1],flat[:,2]); ax.set_box_aspect(np.maximum(np.ptp(flat,axis=0),1e-6))
            ax.view_init(elev=elevation,azim=azimuth)
            ax.tick_params(labelsize=9)
        # Draw the twelve physical input edges and their curved images.
        for dim in range(3):
            for sides in product((0,n-1),repeat=2):
                selector=[slice(None)]*3
                for other,side in zip([d for d in range(3) if d!=dim],sides): selector[other]=side
                ids=indices3[tuple(selector)]
                for ax,values in ((axes[0],q),(axes[3],euler)):
                    ax.plot(*values[ids].T,color='#202538',lw=2.5)
        for a in range(len(free_cube)):
            for b in range(a+1,len(free_cube)):
                if np.count_nonzero(free_cube[a]!=free_cube[b])==1:
                    axes[1].plot(*free_cube[[a,b]].T,color='#416d38',lw=2.5)
        axes[1].set_xticks([0,90,180,270,360])
        axes[1].set_yticks([0,90,180,270,360])
        axes[1].set_zticks([0,90,180,270,360])
        # Six boundary curves of the relative-input hexagon.
        vertices=unique[ConvexHull(unique).vertices]
        for a,b in zip(vertices,np.roll(vertices,-1,axis=0)):
            direction=b-a
            t=(unique-a)@direction/(direction@direction)
            mask=(np.linalg.norm(unique-a-t[:,None]*direction,axis=1)<1e-8)&(t>=-1e-8)&(t<=1+1e-8)
            ids=np.flatnonzero(mask); ids=ids[np.argsort(t[ids])]
            axes[2].plot(*passive[indices[ids]].T,color='#123c32',lw=3)
        # Sparse parameter lines reveal curvature without showing every triangle.
        for dim in range(3):
            for side in (0,n-1):
                face=np.take(indices3,side,axis=dim)
                for k in np.unique(np.linspace(0,n-1,5,dtype=int))[1:-1]:
                    for ids in (face[k,:],face[:,k]):
                        axes[3].plot(*euler[ids].T,color='#393050',lw=.65,alpha=.65)
        for value in np.linspace(-30,30,7):
            ids=np.flatnonzero(np.isclose(unique[:,0],value))
            ids=ids[np.argsort(unique[ids,1])]
            if len(ids)>1: axes[2].plot(*passive[indices[ids]].T,color='#185b4c',lw=.65)
        names=[('θ₁','θ₂','θ₃'),('θ₄','θ₅','θ₆'),('θ₄','θ₅','θ₆'),('α','β','γ')]
        titles=['Allowed inputs: 3D cube','Independent passive angles: 0–360° cube','Constrained passive angles: 2D surface','Hip orientation: mapped boundary']
        for ax,ns,title in zip(axes,names,titles):
            ax.set_title(title + f'\nView {row+1}: elevation {elevation}°, azimuth {azimuth}°',fontsize=14,fontweight='bold')
            for setter,symbol in zip((ax.set_xlabel,ax.set_ylabel,ax.set_zlabel),ns):
                setter(symbol,fontsize=28,fontweight='bold',labelpad=16)
        # The maximum-level set touches the surface at a point. These dashed
        # references stay in each constant-angle support plane; they are not
        # additional reachable curves on the surface.
        passive_ax=axes[2]
        passive_ax.computed_zorder=False
        for dim,(symbol,color) in enumerate(zip(names[2],('#d95f02','#4169d1','#ae3b9b'))):
            point=p[np.argmax(p[:,dim])]
            direction=np.cross(vh[-1],np.eye(3)[dim])
            direction/=np.linalg.norm(direction)
            segment=point+np.array([-9.,9.])[:,None]*direction
            passive_ax.plot(*segment.T,color=color,lw=3,ls='--',zorder=100,
                            label=f'{symbol} max = {point[dim]:.2f}°')
            passive_ax.scatter(*point,s=90,color=color,edgecolor='white',
                               linewidth=1.5,depthshade=False,zorder=101)
        passive_ax.legend(loc='upper center',bbox_to_anchor=(.5,-.12),fontsize=11,
                          title='Maximum-bound guides (not paths)',title_fontsize=10)
        bounds='\n'.join(f'{name}: min {lo:.2f}°  |  max {hi:.2f}°'
                         for name,lo,hi in zip(names[2],passive.min(axis=0),passive.max(axis=0)))
        axes[2].set_title(axes[2].get_title(),pad=105,fontsize=14,fontweight='bold')
        axes[2].text2D(.5,1.01,f'Best-fit plane: RMS error = {plane_rms:.3f}°\nSampled angle bounds\n'+bounds,
                       transform=axes[2].transAxes,ha='center',va='bottom',fontsize=12,
                       fontweight='bold',color='#164d3c',
                       bbox=dict(facecolor='white',edgecolor='#86b8a4',alpha=.95,pad=5))
        # High z-order deliberately keeps these reference ranges visible through
        # the opaque envelope. Zero-length ranges are markers, not false axes.
        ax=axes[3]
        ax.computed_zorder=False
        ax.tick_params(labelsize=11)
        ax.xaxis.label.set_size(32)
        ax.yaxis.label.set_size(32)
        ax.zaxis.label.set_size(32)
        gamma=chord['gamma_deg']
        endpoints=np.array(chord['endpoints_euler_deg'])
        amin,bmin=np.min(euler[:,:2],axis=0)
        amax,bmax=np.max(euler[:,:2],axis=0)
        plane=np.array([[amin,bmin,gamma],[amax,bmin,gamma],
                        [amax,bmax,gamma],[amin,bmax,gamma]])
        ax.add_collection3d(Poly3DCollection([plane],facecolor='#d6b8ef',
                                            edgecolor='#a87ac9',alpha=.28,linewidth=1.2,zorder=20))
        line,=ax.plot(*endpoints.T,color='#e83eab',lw=4,marker='o',markersize=6,
                      zorder=120,label=f'Fixed-γ segment: {chord["euler_segment_length_deg"]:.2f}°')
        line.set_path_effects([path_effects.Stroke(linewidth=6,foreground='white'),path_effects.Normal()])
        ax.scatter([0],[0],[gamma],color='white',edgecolor='#57247a',s=40,zorder=121)
        ax.set_title(ax.get_title()+f'\nSlice plane: γ = {gamma:.2f}° (constant)',
                     fontsize=16,fontweight='bold')
        for axis,(name,color,marker) in enumerate(zip(('alpha','beta','gamma'),
                                                     ('#e76f51','#22b573','#ffd43b'),('o','x','o'))):
            lo,hi=[entry['angle_deg'] for entry in limits[name]]
            if abs(lo)<1e-7: lo=0.
            if abs(hi)<1e-7: hi=0.
            points=np.zeros((2,3)); points[:,axis]=[lo,hi]
            symbol=('α','β','γ')[axis]
            label=f'{symbol}: {lo:g}° to {hi:g}°' if hi-lo>1e-7 else f'{symbol}: 0° only'
            if axis==2:
                yaw_line,=ax.plot(*points.T,color='#f6c945',lw=3.2,
                                 solid_capstyle='round',zorder=105,label=label)
                yaw_line.set_path_effects([path_effects.Stroke(linewidth=5.5,foreground='#765e20'),
                                          path_effects.Normal()])
                ax.scatter(*points.T,s=110,c='#ffe28a',edgecolors='#765e20',
                           linewidths=1.8,depthshade=False,zorder=125)
                for point,value,offset in zip(points,(lo,hi),((18,-18),(18,18))):
                    ax.add_artist(EndpointLabel(f'γ = {value:g}°',point,offset))
            else:
                ax.plot(*points.T,color=color,lw=3.5,marker=marker,markersize=7,
                        zorder=100+axis,label=label)
        ax.legend(loc='upper left',prop={'size':12,'weight':'bold'},title='Pure-axis ranges: other two = 0\nOverlays shown through surface',title_fontsize=11)
    legend_ax=fig.add_subplot(grid[3,:])
    legend_ax.set_axis_off()
    legend_ax.text(.5,.99,'Angle definitions',ha='center',va='top',fontsize=20,fontweight='bold')
    rows=[['θ₁','Top drum rotation','θ₄','Top linkage joint angle','α','Hip end-effector rotation about world x-axis'],
          ['θ₂','Middle drum rotation','θ₅','Middle linkage joint angle','β','Hip end-effector rotation about world y-axis'],
          ['θ₃','Bottom drum rotation','θ₆','Bottom linkage joint angle','γ','Hip end-effector rotation about world z-axis']]
    table=legend_ax.table(cellText=rows,
                         colLabels=['Angle','Drum input','Angle','Passive joint','Angle','Hip end-effector orientation'],
                         colWidths=[.05,.19,.05,.22,.05,.44],
                         cellLoc='left',colLoc='left',bbox=[.10,.02,.80,.77])
    table.auto_set_font_size(False)
    table.set_fontsize(14)
    for (r,c),cell in table.get_celld().items():
        cell.set_edgecolor('#c3ccd5'); cell.set_linewidth(.8); cell.PAD=.06
        if r==0:
            cell.set_facecolor('#e6edf3'); cell.get_text().set_weight('bold')
        else:
            cell.set_facecolor('#f7f9fb' if r%2 else 'white')
            if c in (0,2,4):
                cell.get_text().set_fontsize(20)
                cell.get_text().set_weight('bold')
                cell.get_text().set_ha('center')
    folder=PLOTS_DIR; folder.mkdir(exist_ok=True)
    fig.savefig(folder/'home_branch_workspaces.png',dpi=180,bbox_inches='tight',pad_inches=.3)
    # Quantify a plane approximation and a quadratic parametric surface.
    u,v=unique.T/30.
    design=np.column_stack((np.ones(len(u)),u,v,u*u,u*v,v*v))
    # Hold out some samples so approximation errors are not only training errors.
    train=np.arange(len(u))%5!=0
    coeff=np.linalg.lstsq(design[train],p[train],rcond=None)[0]
    fit_errors=np.linalg.norm(design[~train]@coeff-p[~train],axis=1)
    report={'input_samples':len(q),'relative_input_samples':len(unique),
            'maximum_closure_error_mm':float(max(errors)),
            'passive_best_plane_rms_deg':float(np.sqrt(np.mean(plane_dist**2))),
            'passive_best_plane_max_deg':float(np.max(np.abs(plane_dist))),
            'quadratic_holdout_rms_deg':float(np.sqrt(np.mean(fit_errors**2))),
            'quadratic_holdout_max_deg':float(max(fit_errors)),
            'quadratic_basis':['1','u','v','u^2','u*v','v^2'],
            'parameters':'u=(theta2-theta1)/30; v=(theta3-theta1)/30',
            'quadratic_coefficients_deg':coeff.tolist()}
    (folder/'home_branch_geometry.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)
    np.savetxt(folder/'home_branch_workspace_samples.csv',np.column_stack((q,passive,euler)),delimiter=',',comments='',
               header='theta1,theta2,theta3,theta4,theta5,theta6,alpha,beta,gamma')
    # Local rank check: passive space has two independent directions; rotation three.
    point=np.array([12.,15.,18.]); eps=0.001
    Jp=np.column_stack([(passive_angles(*(point+eps*np.eye(3)[i]))-passive_angles(*(point-eps*np.eye(3)[i])))/(2*eps) for i in range(3)])
    Je=np.column_stack([(hip_angles(*(point+eps*np.eye(3)[i]))-hip_angles(*(point-eps*np.eye(3)[i])))/(2*eps) for i in range(3)])
    print('Passive Jacobian singular values:',np.linalg.svd(Jp,compute_uv=False))
    print('Euler Jacobian singular values:',np.linalg.svd(Je,compute_uv=False))
    print('Saved',folder/'home_branch_workspaces.png')
    return fig


# Sweep the platform circle over sampled home-branch orientations.
# 
# For each world azimuth, a circle with normal n intersects the sphere at
# latitude atan2(-(nx*cos(phi)+ny*sin(phi)), nz). The connected orientation
# domain fills the interval between the minimum and maximum latitude.
# This constructs a spherical surface, not a convex hull or a filled volume.
# The sampled extrema approximate the continuous-domain boundary.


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


# Piecewise-linear solid envelopes from the sampled workspace CSVs.
# 
# Connect only adjacent input tetrahedra with locally matched passive branches.
# Discard large jumps and coordinate-wrap crossings. These meshes approximate
# sampled reachable sets, not certified continuous workspace boundaries.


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


# Render full and single-view workspace figures on exact 16:9 canvases.


def arrange_slide(fig, rows, legend_ax, single=False):
    fig.set_layout_engine(None)
    fig.set_size_inches(32,18)
    # Four geometry columns with a narrow dedicated space for the arrows.
    columns=[(.018,.205),(.240,.205),(.495,.205),(.723,.265)]
    for row,group in enumerate(rows):
        geometry=group[:4]; arrow=group[4]
        bottom,height=(.27,.66) if single else (.715-row*.285,.225)
        for col,(ax,(left,width)) in enumerate(zip(geometry,columns)):
            ax.set_position([left,bottom,width,height])
            # Use the panel area for geometry rather than repeated explanatory text.
            ax.set_box_aspect(ax.get_box_aspect().copy(),zoom=1.10 if single else 1.02)
            title=['Drum inputs','Independent passive angles','Constrained passive angles',
                   'Hip orientation'][col]
            if col==3:
                title+=' | γ = 16.06° slice'
            ax.set_title(title,fontsize=16 if single else 13,fontweight='bold',pad=5)
            ax.tick_params(labelsize=13 if single else 10,pad=0)
            for axis in (ax.xaxis,ax.yaxis,ax.zaxis):
                axis.label.set_fontsize(24 if single else 18)
                axis.labelpad=5
            if col==2:
                # Keep existing numerical bounds, but consolidate the repeated box.
                for text in list(ax.texts):
                    if text.get_text().startswith(('Best-fit plane:', 'θ₄, θ₅, θ₆:')):
                        text.remove()
                ax.set_title(title+'\nθ₄, θ₅, θ₆: −28.10° to +28.10° | RMS: 0.167°',
                             fontsize=14 if single else 10,fontweight='bold',pad=5)
                leg=ax.get_legend()
                if leg:
                    leg.remove()
                if single:
                    ax.legend(loc='lower center',bbox_to_anchor=(.5,-.10),
                              ncol=3,fontsize=9 if single else 7,
                              handlelength=1.5,columnspacing=.8,framealpha=.9)
            if col==3:
                leg=ax.get_legend()
                if leg: leg.remove()
                # Endpoint labels and slice remain on the geometry; put the
                # span in the title to avoid obscuring the enlarged object.
                ax.set_title(title+'\nFixed-γ segment: 34.05°',
                             fontsize=16 if single else 12,fontweight='bold',pad=5)
        arrow.set_position([.451,bottom,.036,height])
        for text in arrow.texts:
            if text.get_text():
                text.set_text('Impose\nrigidity\nconstraint')
                text.set_position((.5,.60)); text.set_fontsize(11 if single else 8)
        if not single:
            geometry[0].text2D(-.015,1.01,f'VIEW {row+1}',transform=geometry[0].transAxes,
                               fontsize=9,color='#526170',va='bottom')
    legend_ax.set_position([.015,.025,.97,.19 if single else .105])
    for text in legend_ax.texts:
        text.set_fontsize(15 if single else 12)
    for table in legend_ax.tables:
        for (r,c),cell in table.get_celld().items():
            cell.get_text().set_fontsize((16 if single else 12) if r>0 and c in (0,2,4)
                                        else (11 if single else 9))


def render_workspace_slides(reuse_samples=True):
    fig=plot_home_branch_workspaces(reuse_samples=reuse_samples)
    groups=[fig.axes[i:i+5] for i in (0,5,10)]
    legend_ax=fig.axes[-1]
    folder=PLOTS_DIR
    arrange_slide(fig,groups,legend_ax)
    # No tight bounding-box crop: both output files must remain exactly 16:9.
    fig.savefig(folder/'home_branch_workspaces.png',dpi=180)
    for group in groups[1:]:
        for ax in group: fig.delaxes(ax)
    for text in list(groups[0][0].texts):
        if text.get_text().startswith('VIEW '): text.remove()
    arrange_slide(fig,groups[:1],legend_ax,single=True)
    fig.savefig(folder/'home_branch_workspaces_top_row.png',dpi=180)
    plt.close(fig)
    print('Saved both 5760 x 3240 (16:9) workspace slides.')


# Command-line entry point.

def _run_all_branches(args):
    fig, _ = plot_workspaces(args.samples_per_axis)
    if args.show:
        plt.show()
    else:
        plt.close(fig)


def _run_home_branch(args):
    fig=plot_home_branch_workspaces(args.samples_per_axis,args.reuse_samples)
    if args.show: plt.show()
    else: plt.close(fig)


def _run_sphere_sweep(args):
    plot_reachable_workspaces()


def _run_solid_envelopes(args):
    figure=plot_workspace_solids()
    if args.show: plt.show()
    else: plt.close(figure)


def _run_slides(args):
    render_workspace_slides(reuse_samples=not args.recompute)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    views = parser.add_subparsers(dest="view", required=True)

    all_branches = views.add_parser("all-branches", help="Sample all closure branches found on a drum grid")
    all_branches.add_argument('--samples-per-axis', type=int, default=5)
    all_branches.add_argument('--show', action='store_true')
    all_branches.set_defaults(run=_run_all_branches)

    home_branch = views.add_parser("home-branch", help="Plot the home-connected workspace boundaries")
    home_branch.add_argument('--samples-per-axis', type=int, default=13)
    home_branch.add_argument('--show', action='store_true')
    home_branch.add_argument('--reuse-samples', action='store_true', help='Reuse saved grid for styling only; regenerate after kinematics changes')
    home_branch.set_defaults(run=_run_home_branch)

    sphere_sweep = views.add_parser("sphere-sweep", help="Sweep the platform circle over cached home-branch orientations")
    sphere_sweep.set_defaults(run=_run_sphere_sweep)

    solid_envelopes = views.add_parser("solid-envelopes", help="Build locally matched solid envelopes from cached samples")
    solid_envelopes.add_argument('--show', action='store_true')
    solid_envelopes.set_defaults(run=_run_solid_envelopes)

    slides = views.add_parser("slides", help="Render full and single-view 16:9 workspace slides")
    slides.add_argument('--recompute', action='store_true')
    slides.set_defaults(run=_run_slides)

    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
