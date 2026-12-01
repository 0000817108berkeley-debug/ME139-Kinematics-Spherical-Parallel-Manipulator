"""Slide-ready exact drum IK candidates for the corrected robot geometry."""
from pathlib import Path
from itertools import product
import json
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation
from exact_hip_kinematics import exact_hip_pose


def inverse_candidates(alpha,beta,gamma):
    angles=np.array([alpha,beta,gamma],float)
    if not np.isfinite(angles).all():
        raise ValueError('Euler angles must be finite degrees.')
    R=Rotation.from_euler('xyz',angles,degrees=True).as_matrix()
    v=np.array([[-np.sqrt(3)/2,-.5,0],[0,1,0],[np.sqrt(3)/2,-.5,0]])
    points=v@R.T
    candidates=[]
    for (X,Y,Z),phi in zip(points,(300,180,60)):
        rho=np.hypot(X,Y)
        if rho<1e-14 or abs(Z)>rho+1e-12:
            return []
        delta=np.rad2deg(np.arctan2(Y,X))
        offset=np.rad2deg(np.arccos(np.clip(Z/rho,-1,1)))
        options=[]
        for sign in (-1,1):
            theta=(delta+sign*offset-phi+180)%360-180
            if -1e-9<=theta<=30+1e-9:
                theta=float(np.clip(theta,0,30))
                if not any(abs(theta-other)<1e-9 for other in options): options.append(theta)
        candidates.append(options)
    return [np.array(q) for q in product(*candidates)]


def verify():
    cases=np.vstack((np.array(list(product(np.linspace(0,30,5),repeat=3))),
                     np.random.default_rng(139).uniform(0,30,(50,3))))
    maximum=0.
    for q in cases:
        _,euler,_=exact_hip_pose(*q)
        roots=inverse_candidates(*euler)
        assert roots, f'No inverse solution for {q}'
        error=min(np.max(abs(candidate-q)) for candidate in roots)
        assert error<1e-8, (q,error)
        maximum=max(maximum,error)
    return {'configurations':len(cases),'max_recovered_input_error_deg':maximum}


def render():
    report=verify()
    fig=plt.figure(figsize=(24,13.5),facecolor='white')
    ax=fig.add_axes([0,0,1,1]); ax.axis('off'); ax.set(xlim=(0,1),ylim=(0,1))
    def text(x,y,s,size=24,**kw):
        ax.text(x,y,s,fontsize=size,va='center',color='#132b40',**kw)
    def eq(y,s,size=28): text(.5,y,'$'+s+'$',size,ha='center')
    text(.5,.94,'Inverse kinematics: hip orientation → drum angles',32,ha='center',fontweight='bold')
    eq(.855,r'R(\mathbf{\alpha},\mathbf{\beta},\mathbf{\gamma})=R_z(\mathbf{\gamma})R_y(\mathbf{\beta})R_x(\mathbf{\alpha})',29)
    eq(.775,r'v_1=(-\sqrt{3}/2,-1/2,0)^T,\quad v_2=(0,1,0)^T,\quad v_3=(\sqrt{3}/2,-1/2,0)^T',26)
    eq(.695,r'(X_i,Y_i,Z_i)^T=R(\mathbf{\alpha},\mathbf{\beta},\mathbf{\gamma})\,v_i,\qquad i=1,2,3',28)
    eq(.605,r'X_i\cos(\mathbf{\theta}_i+\phi_i)+Y_i\sin(\mathbf{\theta}_i+\phi_i)=Z_i',28)
    ax.axhspan(.365,.535,xmin=.035,xmax=.965,color='#edf5f8',zorder=-1)
    eq(.453,r'\mathbf{\theta}_i=\operatorname{atan2}(Y_i,X_i)\ \pm\ '
       r'\cos^{-1}\!\left(\frac{Z_i}{\sqrt{X_i^2+Y_i^2}}\right)-\phi_i+360^\circ k',33)
    eq(.310,r'(\phi_1,\phi_2,\phi_3)=(300^\circ,180^\circ,60^\circ),\qquad k\in\mathbb{Z}',27)
    eq(.230,r'|Z_i|\leq\sqrt{X_i^2+Y_i^2},\qquad 0^\circ\leq\mathbf{\theta}_i\leq30^\circ',28)
    text(.5,.145,'Choose the candidate whose home-connected forward pose matches the requested orientation.',21,ha='center',fontweight='bold')
    text(.5,.073,'Angles in degrees  •  World XYZ Euler convention  •  vᵢ: hip-to-attachment direction at home',21,ha='center')
    folder=Path(__file__).resolve().parent/'matrix equations'; folder.mkdir(exist_ok=True)
    output=folder/'inverse_kinematics.png'
    fig.savefig(output,dpi=180); plt.close(fig)
    (folder/'inverse_kinematics_verification.json').write_text(json.dumps(report,indent=2))
    print(output); print(report)


if __name__=='__main__': render()
