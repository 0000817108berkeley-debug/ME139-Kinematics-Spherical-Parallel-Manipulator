"""Slide-ready implicit forward-kinematics equation for the fixed-center hip."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import forward_kinematics as fk
from constrained_kinematics import solve_constrained_frames


def save_hip_equation():
    # Check the direct triangle-frame formula against the numerical solver.
    c = fk.HIP_CENTER
    def basis(P):
        x = (P[0]-c)/np.linalg.norm(P[0]-c)
        z = np.cross(P[1]-P[0], P[2]-P[0])
        z /= np.linalg.norm(z)
        return np.column_stack((x, np.cross(z, x), z))
    E0 = basis(fk.home_h_positions)
    for angles in ([0, 0, 0], [10, 20, 0], [5, 4.7, 21.5]):
        result = solve_constrained_frames(*angles)
        assert result['solutions']
        for solution in result['solutions']:
            F = solution['frames']
            P = np.array([F[f'g_h{i}'].translation for i in (1, 2, 3)])
            R = basis(P) @ E0.T @ fk.home_g_hip.rotation
            np.testing.assert_allclose(R, F['g_hip'].rotation, atol=1e-7)

    fig = plt.figure(figsize=(18, 10.125), facecolor='white')
    ax = fig.add_axes([0, 0, 1, 1]); ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis('off')
    ink, accent = '#15283F', '#176B9B'
    def text(x, y, s, size=20, **kw):
        ax.text(x, y, s, fontsize=size, color=ink, va='center', **kw)
    text(.045, .93, 'Hip pose from the three drum angles', 30, weight='bold')
    text(.045, .864, r'$q=(\theta_1,\theta_2,\theta_3)$  |  Fixed center; 60 mm radius; chosen assembly branch', 19)
    text(.045, .726, r'$g_{\mathrm{hip}}(q)=$', 31)
    # 4x4 matrix in explicit rotation/translation blocks.
    for x, d in ((.285, 1), (.95, -1)):
        ax.plot([x+d*.01, x, x, x+d*.01], [.805, .805, .635, .635], color=ink, lw=2)
    text(.49, .758, r'$E(q)\,E_0^T\,R_{\mathrm{hip},0}$', 29, ha='center')
    text(.855, .758, r'$c$', 29, ha='center')
    text(.49, .674, r'$0^T$', 25, ha='center'); text(.855, .674, r'$1$', 25, ha='center')
    text(.045, .581, r'$c=(0,\,0,\,243.175)^T\ \mathrm{mm},\qquad E(q)=[\,x(q)\quad y(q)\quad z(q)\,]$', 22)
    text(.045, .505, r'$x=\frac{p_1-c}{60},\qquad z=\frac{(p_2-p_1)\times(p_3-p_1)}{\|(p_2-p_1)\times(p_3-p_1)\|},\qquad y=z\times x$', 23)
    ax.plot([.045, .955], [.446, .446], color='#D8E1EB')
    text(.045, .397, 'Attachment positions and passive-angle closure', 20, weight='bold')
    text(.045, .329, r'$p_i(q)=\mathrm{translation}\!\left(g_{hi}(\theta_i,\,\beta_i(q))\right),\qquad i=1,2,3$', 23)
    text(.045, .248, r'$\beta(q):\quad p_1+p_2+p_3=3c,\qquad \|p_i-p_j\|=60\sqrt{3}\ \mathrm{mm}\quad(i<j)$', 22)
    text(.045, .17, r'$\beta=(\theta_4,\theta_5,\theta_6)$ is solved numerically; angles supplied to the code are degrees.', 18)
    text(.045, .112, r'$E_0=E(0)$ and $R_{\mathrm{hip},0}$ are home constants, preserving the existing hip-axis convention.', 18)
    text(.045, .048, 'Implicit forward kinematics: a branch must be selected; no pose is returned unless closure is satisfied.', 17)
    path = Path(__file__).resolve().parent / 'matrix equations' / 'hip_forward_kinematics.png'
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=200); fig.savefig(path.with_suffix('.svg')); plt.close(fig)
    return path


if __name__ == '__main__':
    print(save_hip_equation())

