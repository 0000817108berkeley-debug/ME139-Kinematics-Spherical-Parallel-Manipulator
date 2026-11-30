"""Continuous home-branch images of the permitted input cube."""
from itertools import product
from pathlib import Path
import argparse
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from scipy.spatial import Delaunay, ConvexHull
from matplotlib.colors import to_rgb
import json
from home_branch_kinematics import home_branch_pose, passive_angles, hip_angles
from orientation_axis_limits import orientation_axis_limits
from constant_yaw_chord import find_constant_yaw_chord
import matplotlib.patheffects as path_effects
from matplotlib.text import Annotation
from mpl_toolkits.mplot3d import proj3d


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
    folder=Path(__file__).resolve().parent/'plots'; folder.mkdir(exist_ok=True)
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
    differences = np.round(q[:,1:]-q[:,[0]],10)
    unique, indices = np.unique(differences,axis=0,return_index=True)
    for delta, idx in zip(unique,indices):
        np.testing.assert_allclose(passive[np.all(differences==delta,axis=1)],
                                   np.broadcast_to(passive[idx],passive[np.all(differences==delta,axis=1)].shape),atol=1e-7)
    surface = passive[indices][Delaunay(unique).simplices]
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
    folder=Path(__file__).resolve().parent/'plots'; folder.mkdir(exist_ok=True)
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


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples-per-axis',type=int,default=13)
    parser.add_argument('--show',action='store_true')
    parser.add_argument('--reuse-samples',action='store_true',help='Reuse saved grid for styling only; regenerate after kinematics changes')
    args=parser.parse_args()
    fig=plot_home_branch_workspaces(args.samples_per_axis,args.reuse_samples)
    if args.show: plt.show()
    else: plt.close(fig)
