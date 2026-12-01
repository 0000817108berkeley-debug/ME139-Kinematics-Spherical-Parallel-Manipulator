"""Render equation-only algebraic hip FK and verify against the existing solver."""
from pathlib import Path
from itertools import product
import json
import numpy as np
import matplotlib.pyplot as plt
from exact_hip_kinematics import exact_hip_pose, closure
from home_branch_kinematics import home_branch_pose


def verify():
    cases=np.vstack((np.array(list(product(np.linspace(0,30,5),repeat=3))),
                     np.random.default_rng(139).uniform(0,30,(50,3))))
    err=np.zeros(3)
    for q in cases:
        g,angles,xyz=exact_hip_pose(*q)
        ref=home_branch_pose(*q)
        np.testing.assert_allclose(g,ref['frames']['g_hip'].matrix,atol=1e-9,rtol=0)
        np.testing.assert_allclose(angles,ref['euler_xyz_deg'],atol=1e-8,rtol=0)
        err=np.maximum(err,[abs(g-ref['frames']['g_hip'].matrix).max(),
                           abs(angles-ref['euler_xyz_deg']).max(),abs(closure(xyz,q)).max()])
    return dict(configurations=len(cases),max_matrix_error=err[0],max_euler_error_deg=err[1],max_polynomial_residual=err[2])


def render():
    report=verify()
    fig=plt.figure(figsize=(27,23),facecolor='white')
    ax=fig.add_axes([0,0,1,1]); ax.axis('off'); ax.set(xlim=(0,1),ylim=(0,1))
    def eq(y,s,size=27,x=.5):
        ax.text(x,y,'$'+s+'$',ha='center',va='center',fontsize=size,color='#132b40')
    eq(.958,r'q=(\mathbf{\theta}_1,\mathbf{\theta}_2,\mathbf{\theta}_3)\in[0,30^\circ]^3,\qquad (x,y,z)=(x(q),y(q),z(q))',30)
    eq(.910,r'c_i=\cos\!\left[\frac{\pi}{180}(\mathbf{\theta}_i+\phi_i)\right],\quad s_i=\sin\!\left[\frac{\pi}{180}(\mathbf{\theta}_i+\phi_i)\right],\quad (\phi_1,\phi_2,\phi_3)=(300,180,60)',25)
    eq(.855,r'F_1=c_1[\sqrt{3}(1+x^2-y^2-z^2)+2(xy-z)]+s_1[2\sqrt{3}(xy+z)+1-x^2+y^2-z^2]',25)
    eq(.819,r'\phantom{F_1=} -2\sqrt{3}(xz-y)-2(yz+x)=0',25)
    eq(.769,r'F_2=-2c_2(xy-z)-s_2(1-x^2+y^2-z^2)+2(yz+x)=0',27)
    eq(.719,r'F_3=c_3[-\sqrt{3}(1+x^2-y^2-z^2)+2(xy-z)]+s_3[-2\sqrt{3}(xy+z)+1-x^2+y^2-z^2]',25)
    eq(.683,r'\phantom{F_3=} +2\sqrt{3}(xz-y)-2(yz+x)=0',25)
    eq(.631,r'F(x(tq),y(tq),z(tq);tq)=0,\quad (x(0),y(0),z(0))=(0,0,0),\quad (x,y,z)\in C^0([0,1]),\quad 0\leq t\leq1',24)
    eq(.583,r'D(q)=1+x(q)^2+y(q)^2+z(q)^2',27)
    eq(.455,r'\mathbf{g}_{\mathbf{hip}}(\mathbf{\theta}_1,\mathbf{\theta}_2,\mathbf{\theta}_3)=',27,x=.185)
    rows=[[r'\frac{1+x^2-y^2-z^2}{D}',r'\frac{2(xy-z)}{D}',r'\frac{2(xz+y)}{D}','0'],
          [r'\frac{2(xy+z)}{D}',r'\frac{1-x^2+y^2-z^2}{D}',r'\frac{2(yz-x)}{D}','0'],
          [r'\frac{2(xz-y)}{D}',r'\frac{2(yz+x)}{D}',r'\frac{1-x^2-y^2+z^2}{D}','243.175'],['0','0','0','1']]
    for row,y in zip(rows,(.526,.471,.416,.361)):
        for s,x in zip(row,(.455,.615,.775,.91)): eq(y,s,27,x)
    for x,d in ((.36,.009),(.968,-.009)):
        ax.plot([x+d,x,x,x+d],[.555,.555,.337,.337],lw=3,color='#132b40')
    eq(.270,r'\mathbf{\alpha}(\mathbf{\theta}_1,\mathbf{\theta}_2,\mathbf{\theta}_3)=\frac{180}{\pi}\operatorname{atan2}\!\left(2(yz+x),\,1-x^2-y^2+z^2\right)',30)
    eq(.192,r'\mathbf{\beta}(\mathbf{\theta}_1,\mathbf{\theta}_2,\mathbf{\theta}_3)=\frac{180}{\pi}\operatorname{atan2}\!\left(2(y-xz),\,\sqrt{(1+x^2-y^2-z^2)^2+4(xy+z)^2}\right)',28)
    eq(.114,r'\mathbf{\gamma}(\mathbf{\theta}_1,\mathbf{\theta}_2,\mathbf{\theta}_3)=\frac{180}{\pi}\operatorname{atan2}\!\left(2(xy+z),\,1+x^2-y^2-z^2\right)',30)
    folder=Path(__file__).resolve().parent/'matrix equations'; folder.mkdir(exist_ok=True)
    output=folder/'exact_hip_pose_and_euler_angles.png'
    fig.savefig(output,dpi=180); plt.close(fig)
    (folder/'exact_hip_verification.json').write_text(json.dumps(report,indent=2))
    print(output); print(json.dumps(report,indent=2))


if __name__=='__main__': render()
