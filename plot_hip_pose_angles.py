"""Centroid/triangle hip pose and repository XYZ Euler equations."""
from pathlib import Path
from itertools import product
import json
import numpy as np
import matplotlib.pyplot as plt
import forward_kinematics as fk
from home_branch_kinematics import home_branch_pose


def triangle_basis(points):
    center=points.mean(axis=0)
    u=points[0]-center; u/=np.linalg.norm(u)
    n=np.cross(points[1]-points[0],points[2]-points[0])
    n/=np.linalg.norm(n)
    if n[2]<0: n=-n
    return center,np.column_stack((u,np.cross(n,u),n))


def verify():
    _,E0=triangle_basis(fk.home_h_positions)
    cases=np.vstack((np.zeros(3),np.array(list(product((0,30),repeat=3))),
                     np.random.default_rng(139).uniform(0,30,(20,3))))
    errors=np.zeros(3)
    for q in cases:
        sol=home_branch_pose(*q)
        points=np.array([sol['frames'][f'g_h{i}'].translation for i in (1,2,3)])
        c,E=triangle_basis(points)
        R=E@E0.T@fk.home_g_hip.rotation
        euler=np.rad2deg([np.arctan2(R[2,1],R[2,2]),
                          np.arctan2(-R[2,0],np.hypot(R[0,0],R[1,0])),
                          np.arctan2(R[1,0],R[0,0])])
        reference=sol['frames']['g_hip']
        np.testing.assert_allclose(c,reference.translation,atol=1e-8,rtol=0)
        np.testing.assert_allclose(R,reference.rotation,atol=1e-8,rtol=0)
        np.testing.assert_allclose(euler,sol['euler_xyz_deg'],atol=1e-8,rtol=0)
        errors=np.maximum(errors,[abs(c-reference.translation).max(),
                                 abs(R-reference.rotation).max(),abs(euler-sol['euler_xyz_deg']).max()])
    return dict(configurations=len(cases),max_centroid_error_mm=errors[0],
                max_rotation_entry_error=errors[1],max_euler_error_deg=errors[2])


def render():
    report=verify()
    fig=plt.figure(figsize=(25,19),facecolor='white')
    ax=fig.add_axes([0,0,1,1]); ax.set(xlim=(0,1),ylim=(0,1)); ax.axis('off')
    def text(x,y,value,size=23,**kw):
        ax.text(x,y,value,fontsize=size,va='center',color='#15283f',**kw)
    def heading(x,y,value): text(x,y,value,25,fontweight='bold')
    text(.5,.956,'Hip pose and world-axis rotation angles',36,ha='center',fontweight='bold')
    text(.5,.914,r'$q=(\mathbf{\theta}_1,\mathbf{\theta}_2,\mathbf{\theta}_3)\in[0,30^\circ]^3$',29,ha='center')
    heading(.04,.862,'1   Attachment positions from constrained motion')
    text(.045,.818,r'$p_i(q)=\left[T(\mathbf{\theta}_i)\,T(f_i(q))\,B_i\right]_{1:3,\,4},\qquad i=1,2,3$',27)
    text(.045,.770,r'$f(q)=(\mathbf{\theta}_4,\mathbf{\theta}_5,\mathbf{\theta}_6):\quad '
         r'\sum_{i=1}^{3}p_i=3c_0,\quad \|p_i-p_j\|=60\sqrt{3}\ \ (i<j)$',25)
    text(.045,.725,'Numerical closure on the home-connected branch: f(0) = 0.  Positions in mm.',23)
    ax.plot([.04,.96],[.687,.687],color='#cedbe3',lw=2)
    heading(.04,.650,'2   Centroid and upward triangle normal')
    text(.045,.597,r'$c(q)=\frac{p_1+p_2+p_3}{3}=c_0=(0,\,0,\,243.175)^T$',25)
    text(.045,.537,r'$n=\frac{(p_2-p_1)\times(p_3-p_1)}{\|(p_2-p_1)\times(p_3-p_1)\|},\quad n_z>0$',25)
    text(.045,.475,r'$u=\frac{p_1-c}{\|p_1-c\|},\qquad v=n\times u,\qquad E=[\,u\ v\ n\,]$',25)
    text(.045,.415,r'$R(q)=E(q)E(0)^T R_{\mathrm{hip},0}=[r_{ab}(q)]$',25)
    text(.045,.371,'Home alignment preserves the repository’s x/y-axis convention.',21)
    heading(.56,.650,'3   World ← hip transform')
    text(.56,.503,r'$\mathbf{g}_{\mathbf{hip}}(q)=$',30)
    xs=[.775,.832,.889,.952]; ys=[.585,.535,.485,.435]
    entries=[[r'r_{11}',r'r_{12}',r'r_{13}','0'],[r'r_{21}',r'r_{22}',r'r_{23}','0'],
             [r'r_{31}',r'r_{32}',r'r_{33}','243.175'],['0','0','0','1']]
    for row,y in zip(entries,ys):
        for val,x in zip(row,xs): text(x,y,'$'+val+'$',24,ha='center')
    for x,d in ((.745,.009),(.989,-.009)):
        ax.plot([x+d,x,x,x+d],[.62,.62,.403,.403],color='#15283f',lw=2.8)
    ax.plot([.04,.96],[.331,.331],color='#cedbe3',lw=2)
    heading(.04,.294,'4   Hip rotation about world x, y, z — extrinsic XYZ')
    text(.5,.245,r'$R(q)=R_z(\mathbf{\gamma}(q))\,R_y(\mathbf{\beta}(q))\,R_x(\mathbf{\alpha}(q))$',29,ha='center')
    text(.055,.173,r'$\mathbf{\alpha}(q)=\operatorname{atan2}(r_{32},r_{33})$',27)
    text(.055,.105,r'$\mathbf{\beta}(q)=\operatorname{atan2}\!\left(-r_{31},\sqrt{r_{11}^{2}+r_{21}^{2}}\right)$',27)
    text(.59,.173,r'$\mathbf{\gamma}(q)=\operatorname{atan2}(r_{21},r_{11})$',27)
    text(.59,.105,'atan2 returns degrees here.',24,fontweight='bold')
    folder=Path(__file__).resolve().parent/'matrix equations'; folder.mkdir(exist_ok=True)
    output=folder/'hip_pose_and_euler_angles.png'
    fig.savefig(output,dpi=180); plt.close(fig)
    (folder/'hip_pose_and_euler_verification.json').write_text(json.dumps(report,indent=2))
    print(output); print(json.dumps(report,indent=2))


if __name__=='__main__': render()
