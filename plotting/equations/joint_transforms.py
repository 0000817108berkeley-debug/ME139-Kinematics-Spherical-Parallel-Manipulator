"""Render and verify six two-factor H-frame transformation matrices."""
from plotting.paths import REPOSITORY_ROOT
from itertools import product
import json
import matplotlib.pyplot as plt
import numpy as np
import kinematics.forward as fk


def verify_factors():
    r = 1/np.sqrt(2)
    Q = np.array([[.5,.5,-r],[-r,r,0],[.5,.5,r]])
    C = np.array([[.5,.5,r],[.5,.5,-r],[-r,r,0]])
    rng = np.random.default_rng(139)
    errors = np.zeros((3, 2))
    for angles in np.vstack((np.zeros(6), rng.uniform(
            [0,0,0,-180,-180,-180], [30,30,30,180,180,180], (100,6)),
            np.array(list(product((0,30), (0,30), (0,30), (-180,180), (-180,180), (-180,180)))))):
        frames = fk.calculate_frames(*angles)
        for i, level in enumerate(('top','middle','bottom')):
            D = getattr(fk, f'home_g_{level}_drum')
            d = getattr(fk, f'{level}_driven_link')
            a = getattr(fk, f'{level}_arc_link')
            R = fk.rotation_z(angles[i]) @ D.rotation
            B = fk.rotation_z(angles[i+3])
            T1, T2 = np.eye(4), np.eye(4)
            T1[:3,:3], T1[:3,3] = R @ Q, D.translation + R @ d
            T2[:3,:3], T2[:3,3] = B @ C, B @ a
            target = frames[f'g_h{i+1}'].matrix
            np.testing.assert_allclose(T1 @ T2, target, atol=1e-10, rtol=0)
            # Evaluate the entry-by-entry formulas with exactly the printed
            # six-decimal translation coefficients, independently of R @ Q.
            phase = np.deg2rad(angles[i] + (300,180,60)[i])
            c,s = np.cos(phase), np.sin(phase)
            dx,z = np.round([d[0], D.translation[2]+d[2]], 6)
            A = np.array([[c/2+s*r,c/2-s*r,-c*r,dx*c],
                          [s/2-c*r,s/2+c*r,-s*r,dx*s],
                          [.5,.5,r,z],[0,0,0,1]])
            c,s = np.cos(np.deg2rad(angles[i+3])), np.sin(np.deg2rad(angles[i+3]))
            ax,ay,az = np.round(a,6)
            B = np.array([[(c-s)/2,(c-s)/2,(c+s)*r,ax*c-ay*s],
                          [(c+s)/2,(c+s)/2,(s-c)*r,ax*s+ay*c],
                          [-r,r,0,az],[0,0,0,1]])
            delta = A @ B-target
            errors[i] = np.maximum(errors[i], [np.max(np.abs(delta[:3,:3])),
                                               np.max(np.abs(delta[:3,3]))])
            np.testing.assert_allclose(A @ B, target, atol=2e-6, rtol=0)
    return {'configurations': 165, 'printed_decimal_places': 6,
            'per_frame': {f'g_h{i+1}': {'max_rotation_entry_error': e[0],
                                       'max_translation_entry_error_mm': e[1]}
                          for i,e in enumerate(errors)}}


def draw_matrix(ax, entries, label):
    ax.set_axis_off()
    ax.text(.01,.53,label+' =',fontsize=25,va='center',fontweight='bold')
    xs = [.32,.51,.69,.90]
    ys = [.79,.59,.39,.19]
    for row,y in zip(entries,ys):
        for value,x in zip(row,xs):
            ax.text(x,y,'$'+value+'$',ha='center',va='center',fontsize=16 if x == xs[-1] else 20)
    for x,delta in ((.215,.012),(.997,-.012)):
        ax.plot([x+delta,x,x,x+delta],[.91,.91,.08,.08],color='#1c3445',lw=2.3)
    ax.set_xlim(0,1.02); ax.set_ylim(0,1)


def render():
    report = verify_factors()
    fig = plt.figure(figsize=(25,16),facecolor='white')
    fig.text(.5,.965,'Six rigid transforms • two factors per H frame',ha='center',
             fontsize=27,fontweight='bold')
    fig.text(.5,.925,r'$g_{h1}=T(\theta_1)T(\theta_4)\qquad '
             r'g_{h2}=T(\theta_2)T(\theta_5)\qquad g_{h3}=T(\theta_3)T(\theta_6)$',
             ha='center',fontsize=26)
    fig.text(.26,.885,'World ← joint frame before passive rotation',ha='center',fontsize=17)
    fig.text(.75,.885,'Joint frame before passive rotation ← H frame',ha='center',fontsize=17)
    for i,level in enumerate(('top','middle','bottom'),1):
        c,s = f'C_{i}',f'S_{i}'
        first = [[rf'{c}/2+{s}/\sqrt{{2}}',rf'{c}/2-{s}/\sqrt{{2}}',rf'-{c}/\sqrt{{2}}',rf'd_{{{i}x}}{c}'],
                 [rf'{s}/2-{c}/\sqrt{{2}}',rf'{s}/2+{c}/\sqrt{{2}}',rf'-{s}/\sqrt{{2}}',rf'd_{{{i}x}}{s}'],
                 ['1/2','1/2',r'1/\sqrt{2}',rf'h_{i}+d_{{{i}z}}'],['0','0','0','1']]
        d = getattr(fk, f'{level}_driven_link')
        a = getattr(fk, f'{level}_arc_link')
        h = getattr(fk, f'home_g_{level}_drum').translation[2]
        first[0][3], first[1][3], first[2][3] = f'{d[0]:.6f}{c}', f'{d[0]:.6f}{s}', f'{h+d[2]:.6f}'
        j=i+3; c,s=f'c_{j}',f's_{j}'
        second = [[rf'({c}-{s})/2',rf'({c}-{s})/2',rf'({c}+{s})/\sqrt{{2}}',rf'a_{{{i}x}}{c}-a_{{{i}y}}{s}'],
                  [rf'({c}+{s})/2',rf'({c}+{s})/2',rf'({s}-{c})/\sqrt{{2}}',rf'a_{{{i}x}}{s}+a_{{{i}y}}{c}'],
                  [r'-1/\sqrt{2}',r'1/\sqrt{2}','0',rf'a_{{{i}z}}'],['0','0','0','1']]
        # The active arc vectors have equal-magnitude opposite x/y components.
        np.testing.assert_allclose(a[0], -a[1], atol=1e-12)
        second[0][3] = f'{a[0]:.6f}({c}+{s})'
        second[1][3] = f'{a[0]:.6f}({s}-{c})'
        second[2][3] = f'{a[2]:.3f}'
        bottom=.65-(i-1)*.225
        for left,entries,k in ((.015,first,i),(.515,second,j)):
            ax=fig.add_axes([left,bottom,.47,.205])
            draw_matrix(ax,entries,rf'$T(\theta_{k})$')
        fig.text(.015,bottom+.203,level.upper(),fontsize=12,fontweight='bold',color='#40716a')
    fig.text(.5,.165,r'$C_i=\cos(\theta_i+\phi_i),\quad S_i=\sin(\theta_i+\phi_i)'
             r'\qquad c_j=\cos\theta_j,\quad s_j=\sin\theta_j$',ha='center',fontsize=21)
    fig.text(.5,.112,r'$\phi_1=300^\circ,\qquad \phi_2=180^\circ,\qquad \phi_3=60^\circ$',
             ha='center',fontsize=21)
    folder=REPOSITORY_ROOT/'matrix equations'
    folder.mkdir(exist_ok=True)
    output=folder/'joint_transform_matrices.png'
    fig.savefig(output,dpi=180)
    (folder/'joint_transform_verification.json').write_text(json.dumps(report,indent=2))
    plt.close(fig)
    print(json.dumps(report,indent=2))
    print(f'Saved {output}')


if __name__ == '__main__':
    render()
