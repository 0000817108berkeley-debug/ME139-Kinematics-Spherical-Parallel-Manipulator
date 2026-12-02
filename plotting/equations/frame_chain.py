"""Three-factor frame chain: world <- drum <- actuated joint <- H."""
from plotting.paths import REPOSITORY_ROOT
from itertools import product
import json
import matplotlib.pyplot as plt
import numpy as np
import kinematics.forward as fk
from plotting.equations.joint_transforms import draw_matrix


def verify():
    rng = np.random.default_rng(139)
    cases = np.vstack((np.zeros(6), rng.uniform([0,0,0,-180,-180,-180],
                      [30,30,30,180,180,180], (100,6)),
                      np.array(list(product((0,30),(0,30),(0,30),(-180,180),(-180,180),(-180,180))))))
    errors = np.zeros((3,2))
    r = 1/np.sqrt(2)
    for angles in cases:
        frames = fk.calculate_frames(*angles)
        for i,level in enumerate(('top','middle','bottom')):
            d = getattr(fk,level+'_driven_link')
            a = getattr(fk,level+'_arc_link')
            h = getattr(fk,'home_g_'+level+'_drum').translation[2]
            c,s = np.cos(np.deg2rad(angles[i]+(300,180,60)[i])), np.sin(np.deg2rad(angles[i]+(300,180,60)[i]))
            A = np.array([[c,-s,0,0],[s,c,0,0],[0,0,1,h],[0,0,0,1]])
            c,s = np.cos(np.deg2rad(angles[i+3])), np.sin(np.deg2rad(angles[i+3]))
            J = np.array([[(c+s)/2,(c-s)/2,-r,d[0]],
                          [r*(s-c),r*(s+c),0,d[1]],
                          [(c+s)/2,(c-s)/2,r,d[2]],[0,0,0,1]])
            B = np.array([[.5,.5,r,a[0]],[.5,.5,-r,a[1]],[-r,r,0,a[2]],[0,0,0,1]])
            target = frames[f'g_h{i+1}'].matrix
            np.testing.assert_allclose(A@J@B,target,atol=1e-10,rtol=0)
            np.testing.assert_allclose(A,frames[f'g_{level}_drum'].matrix,atol=1e-10,rtol=0)
            np.testing.assert_allclose(A@J,frames[f'g_{level}_joint'].matrix,atol=1e-10,rtol=0)
            J[:3,3] = np.round(J[:3,3],6)
            B[:3,3] = np.round(B[:3,3],6)
            delta = A@J@B-target
            errors[i] = np.maximum(errors[i], [abs(delta[:3,:3]).max(),abs(delta[:3,3]).max()])
            np.testing.assert_allclose(A@J@B,target,atol=2e-6,rtol=0)
    return {'configurations':len(cases), 'max_errors_rotation_and_translation_mm':errors.tolist()}


def render():
    report=verify()
    fig=plt.figure(figsize=(35,17),facecolor='white')
    fig.text(.5,.96,'H-frame kinematics: drum, joint, and fixed arc-link transform',ha='center',fontsize=30,fontweight='bold')
    fig.text(.5,.915,r'$g_{h1}=T(\theta_1)T(\theta_4)B_1\qquad '
             r'g_{h2}=T(\theta_2)T(\theta_5)B_2\qquad g_{h3}=T(\theta_3)T(\theta_6)B_3$',ha='center',fontsize=28)
    for x,title in zip((.175,.505,.835),('World ← (Layer) Drum Frame',
            '(Layer) Drum Frame ← (Layer) Joint Frame','(Layer) Joint Frame ← H Frame (fixed)')):
        fig.text(x,.867,title,ha='center',fontsize=20,fontweight='bold')
    for i,level in enumerate(('top','middle','bottom'),1):
        d=getattr(fk,level+'_driven_link'); a=getattr(fk,level+'_arc_link')
        h=getattr(fk,'home_g_'+level+'_drum').translation[2]
        c,s=f'C_{i}',f'S_{i}'
        A=[[c,'-'+s,'0','0'],[s,c,'0','0'],['0','0','1',f'{h:.3f}'],['0','0','0','1']]
        j=i+3; c,s=f'c_{j}',f's_{j}'
        J=[[f'({c}+{s})/2',f'({c}-{s})/2',r'-1/\sqrt{2}',f'{d[0]:.6f}'],
           [rf'({s}-{c})/\sqrt{{2}}',rf'({s}+{c})/\sqrt{{2}}','0','0'],
           [f'({c}+{s})/2',f'({c}-{s})/2',r'1/\sqrt{2}',f'{d[2]:.6f}'],['0','0','0','1']]
        B=[['1/2','1/2',r'1/\sqrt{2}',f'{a[0]:.6f}'],
           ['1/2','1/2',r'-1/\sqrt{2}',f'{a[1]:.6f}'],
           [r'-1/\sqrt{2}',r'1/\sqrt{2}','0',f'{a[2]:.3f}'],['0','0','0','1']]
        bottom=.64-(i-1)*.23
        for left,entries,label in ((.01,A,rf'$T(\theta_{i})$'),(.34,J,rf'$T(\theta_{j})$'),(.67,B,rf'$B_{i}$')):
            ax=fig.add_axes([left,bottom,.32,.20]); draw_matrix(ax,entries,label)
        fig.text(.015,bottom+.20,level.upper(),fontsize=14,fontweight='bold',color='#40716a')
    fig.text(.5,.13,r'$C_i=\cos(\theta_i+\phi_i),\quad S_i=\sin(\theta_i+\phi_i)'
             r'\qquad c_j=\cos\theta_j,\quad s_j=\sin\theta_j$',ha='center',fontsize=24)
    fig.text(.5,.075,r'$\phi_1=300^\circ,\qquad\phi_2=180^\circ,\qquad\phi_3=60^\circ$',ha='center',fontsize=24)
    folder=REPOSITORY_ROOT/'matrix equations'; folder.mkdir(exist_ok=True)
    path=folder/'frame_chain_matrices.png'
    fig.savefig(path,dpi=180); plt.close(fig)
    (folder/'frame_chain_verification.json').write_text(json.dumps(report,indent=2))
    print(path); print(json.dumps(report,indent=2))


if __name__=='__main__':
    render()
