"""Equation sheets and their numerical verification, grouped by formulation.

Run ``python -m plotting.equations --help`` for all rendering workflows.
Importing this module does not render images or run verification.
"""
from itertools import product
import argparse
import json

import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import expm
import sympy as sp

import kinematics.forward as fk
from kinematics.cayley import closure, exact_hip_pose
from kinematics.closure import solve_constrained_frames
from kinematics.home import home_branch_pose
from kinematics.inverse import inverse_candidates
from plotting import REPOSITORY_ROOT


# Render H-frame equations from the current home geometry; no external LaTeX needed.

def skew(w):
    """Matrix satisfying skew(w) @ p == cross(w, p)."""
    x, y, z = w
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def spatial_generator(w, q):
    """4x4 spatial revolute generator with v = -w cross q."""
    generator = np.zeros((4, 4))
    generator[:3, :3] = skew(w)
    generator[:3, 3] = -np.cross(w, q)
    return generator


def verify_equations():
    """Check the spatial PoE and block expressions against the actual frame code."""
    rng = np.random.default_rng(139)
    S0 = spatial_generator(np.array([0., 0., 1.]), np.zeros(3))
    for angles in np.vstack((np.zeros(6), rng.uniform([0, 0, 0, -180, -180, -180], [30, 30, 30, 180, 180, 180], (12, 6)))):
        frames = fk.calculate_frames(*angles)
        for i, level in enumerate(("top", "middle", "bottom")):
            J = getattr(fk, f"home_g_{level}_joint")
            M = getattr(fk, f"home_g_h{i + 1}")
            B = J.inverse() @ M
            Sj = spatial_generator(J.rotation[:, 2], J.translation)
            a, b = np.deg2rad(angles[[i, i + 3]])
            poe = expm(S0 * a) @ expm(Sj * b) @ M.matrix
            A, C = fk.rotation_z(angles[i]), fk.rotation_z(angles[i + 3])
            block = np.eye(4)
            block[:3, :3] = A @ J.rotation @ C @ B.rotation
            block[:3, 3] = A @ (J.translation + J.rotation @ C @ B.translation)
            np.testing.assert_allclose(poe, frames[f"g_h{i + 1}"].matrix, atol=1e-10)
            np.testing.assert_allclose(block, poe, atol=1e-10)


def save_detailed_equation_sheet():
    """Save a reproducible equation image under the project's ignored matrix equations folder."""
    verify_equations()
    fig = plt.figure(figsize=(15, 20), facecolor="white")
    ax = fig.add_axes([0.055, 0.025, 0.89, 0.95])
    ax.set_axis_off()

    def line(y, text, size=13, **kwargs):
        ax.text(0, y, text, fontsize=size, va="top", transform=ax.transAxes, **kwargs)

    def matrix_text(matrix):
        clean = np.where(np.abs(matrix) < 0.0000005, 0, matrix)
        return "\n".join("[ " + "  ".join(f"{value:11.6f}" for value in row) + " ]" for row in clean)

    line(1.0, "H-frame kinematics: independent revolute joints", 22, weight="bold")
    line(.969, "World-from-frame transforms; column vectors; translations in mm. No platform closure imposed.")
    line(.948, r"Code inputs $\theta_k$ are degrees. In exponentials and trigonometry use $\alpha_k=\pi\theta_k/180$.")
    line(.921, "1. Spatial product of exponentials (PoE)", 17, weight="bold")
    for y, i in zip((.895, .871, .847), (1, 2, 3)):
        line(y, rf"$g_{{h{i}}}(\theta_{i},\theta_{i+3})="
             rf"e^{{\widehat{{S}}_0\alpha_{i}}}\,e^{{\widehat{{S}}_{i+3}\alpha_{i+3}}}\,M_{i}$", 19)
    line(.817, r"$M_i=g_{hi}(0,0),\quad S=(\omega,v),\quad v=-\omega\times q,\quad \omega_0=(0,0,1),\ v_0=0$", 15)
    line(.793, "Each second screw is expressed in WORLD coordinates at HOME; it is not recomputed after drum motion.")
    line(.771, "For layer i: q is its home joint origin; ω is its home joint z-axis. The first exponential carries that axis.")
    line(.747, "S-hat (4×4) = [ [ω]×   v ]      [ω]× p = ω × p\n               [ 0 0 0  0 ]", 13, family="monospace")

    line(.702, "2. Equivalent local composition and explicit 4×4 form", 17, weight="bold")
    line(.677, r"$J_i=g_{\mathrm{joint},i}^{\mathrm{home}}=(Q_i,q_i),\quad"
         r"B_i=J_i^{-1}M_i=(C_i,a_i),\quad a_i=\mathrm{layer\_arc\_link}$", 15)
    line(.650, r"$g_{hi}=Z(\alpha_i)\,J_i\,Z(\alpha_{i+3})\,B_i,\qquad Z(\alpha)=(R_z(\alpha),0)$", 17)
    line(.623, "g_hi = [ R_i(θ)                  p_i(θ) ]\n       [  0       0       0         1    ]", 14, family="monospace")
    line(.581, r"$R_i(\theta)=R_z(\alpha_i)\,Q_i\,R_z(\alpha_{i+3})\,C_i$", 17)
    line(.554, r"$p_i(\theta)=R_z(\alpha_i)\,[q_i+Q_i R_z(\alpha_{i+3})a_i]$", 17)
    line(.527, "Rz(α) = [ cos α  −sin α   0 ]     Q_i = J_i[:3,:3],   q_i = J_i[:3,3]\n"
               "        [ sin α   cos α   0 ]     C_i = Q_i.T @ M_i[:3,:3]\n"
               "        [   0       0     1 ]     a_i = Q_i.T @ (M_i[:3,3] − q_i)", 13, family="monospace")
    line(.466, "3. Layer constants from the current model (display rounded to 6 decimals)", 17, weight="bold")
    for i, (level, y) in enumerate(zip(("top", "middle", "bottom"), (.436, .302, .168)), 1):
        J = getattr(fk, f"home_g_{level}_joint")
        M = getattr(fk, f"home_g_h{i}")
        w, q = J.rotation[:, 2], J.translation
        v = -np.cross(w, q)
        fmt = lambda vec: "(" + ", ".join(f"{x:.6f}" for x in vec) + ")"
        line(y, f"h{i}: {level} — θ{i}, θ{i+3}", 15, weight="bold")
        line(y-.022, f"ω{i+3} = {fmt(w)};   v{i+3} = {fmt(v)}", 12)
        line(y-.041, f"q{i} = {fmt(q)};   a{i} = {fmt(getattr(fk, level + '_arc_link'))}", 12)
        line(y-.062, f"M{i} =\n" + matrix_text(M.matrix), 12, family="monospace")
    line(.028, "At all-zero angles: g_hi = M_i. H orientations remain rigidly attached to their arc links.", 12)
    line(.009, "Verified numerically against calculate_frames at home and 12 random six-angle configurations.", 11)
    output = REPOSITORY_ROOT / "matrix equations" / "independent_frame_equations_detailed.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    return output


def save_equation_sheet():
    """Save a slide-ready 16:9 summary as PNG and scalable SVG."""
    verify_equations()
    fig = plt.figure(figsize=(16, 9), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    ink, muted, accent = "#15283F", "#53657A", "#176B9B"

    def text(x, y, value, size=20, **kwargs):
        ax.text(x, y, value, fontsize=size, color=ink, va="center", **kwargs)

    text(.055, .92, "Independent H-frame kinematics", 32, weight="bold")
    text(.055, .858, "Two rotations per layer: drum about world z, joint about its local z", 19)
    ax.plot([.055, .945], [.812, .812], color="#D8E1EB", lw=1.5)
    text(.055, .758, "PRODUCT OF EXPONENTIALS", 16, weight="bold")
    for i, (label, y) in enumerate(zip(("TOP", "MIDDLE", "BOTTOM"), (.655, .525, .395)), 1):
        ax.text(.055, y, label, fontsize=14, color=accent, weight="bold", va="center")
        text(.155, y, rf"$g_{{h{i}}}=e^{{\widehat{{S}}_0\alpha_{i}}}"
             rf"\,e^{{\widehat{{S}}_{i+3}\alpha_{i+3}}}\,M_{i}$", 29)

    ax.plot([.565, .565], [.32, .77], color="#D8E1EB", lw=1.5)
    text(.61, .758, "4 x 4 TRANSFORM", 16, weight="bold")
    text(.61, .595, r"$g_{hi}=$", 27)
    # Draw a genuine block matrix without an external LaTeX installation.
    left, right, top, bottom = .735, .94, .69, .49
    for x, direction in ((left, 1), (right, -1)):
        ax.plot([x + direction*.012, x, x, x + direction*.012],
                [top, top, bottom, bottom], color=ink, lw=2)
    text(.79, .635, r"$R_i$", 29, ha="center")
    text(.89, .635, r"$p_i$", 29, ha="center")
    text(.79, .535, r"$0^T$", 25, ha="center")
    text(.89, .535, r"$1$", 25, ha="center")
    text(.61, .428, r"$R_i$: orientation     $p_i$: position (mm)", 18)
    text(.61, .36, r"At home: $\alpha=0\ \Rightarrow\ g_{hi}=M_i$", 19)

    ax.plot([.055, .945], [.29, .29], color="#D8E1EB", lw=1.5)
    text(.055, .235, r"$\widehat{S}_0$  World-z drum screw", 18)
    text(.055, .177, r"$\widehat{S}_{4,5,6}$  Joint screws in world coordinates at home", 18)
    text(.62, .235, r"$M_i$  Home pose of H frame $i$", 18)
    text(.62, .177, r"$\alpha_k=\pi\theta_k/180$  (radians)", 18)
    ax.text(.055, .075, "Six independent inputs  |  H frames follow their arc links  |  No rigid-platform constraints",
            fontsize=16, color=muted, va="center")
    output = REPOSITORY_ROOT / "matrix equations" / "independent_frame_equations.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    fig.savefig(output.with_suffix(".svg"))
    plt.close(fig)
    return output


# Render and verify six two-factor H-frame transformation matrices.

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


def render_joint_transforms():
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


# Three-factor frame chain: world <- drum <- actuated joint <- H.

def verify_frame_chain():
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


def render_frame_chain():
    report=verify_frame_chain()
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


# Slide-sized, entry-by-entry H matrices derived from the current home model.

def expanded_matrix(index):
    """Full-precision symbolic matrix using c_i, s_i, c_(i+3), s_(i+3)."""
    level = ("top", "middle", "bottom")[index - 1]
    c, s, u, v = sp.symbols(f"c_{index} s_{index} c_{index+3} s_{index+3}")
    A = sp.Matrix([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    B = sp.Matrix([[u, -v, 0], [v, u, 0], [0, 0, 1]])
    J = getattr(fk, f"home_g_{level}_joint")
    H = getattr(fk, f"home_g_h{index}")
    local = J.inverse() @ H
    Q = sp.Matrix(J.rotation)
    matrix = sp.eye(4)
    matrix[:3, :3] = A * Q * B * sp.Matrix(local.rotation)
    matrix[:3, 3] = A * (sp.Matrix(J.translation) + Q * B * sp.Matrix(local.translation))
    return matrix.applyfunc(sp.expand), (c, s, u, v)


def display_polynomial(expr, variables):
    """Round coefficients for display only, removing numerical noise."""
    result = sp.S.Zero
    for powers, coefficient in sp.Poly(expr, *variables).terms():
        value = round(float(coefficient), 4)
        if value:
            number = sp.Integer(int(value)) if value.is_integer() else sp.Float(str(value))
            result += number * sp.prod(x**power for x, power in zip(variables, powers))
    return result


def save_expanded_matrices(matrix_only=False):
    """Write one 16:9 PNG and SVG per layer, checking symbolic and displayed entries."""
    output_dir = REPOSITORY_ROOT / "matrix equations"
    output_dir.mkdir(exist_ok=True)
    outputs = []
    rng = np.random.default_rng(139)
    angles_to_check = np.vstack((np.zeros(6), rng.uniform([0, 0, 0, -180, -180, -180], [30, 30, 30, 180, 180, 180], (30, 6))))
    for index, layer in enumerate(("Top", "Middle", "Bottom"), 1):
        matrix, symbols = expanded_matrix(index)
        c, s, u, v = symbols
        rounded = matrix.applyfunc(lambda expr: display_polynomial(expr, symbols))
        exact_fn = sp.lambdify(symbols, matrix, "numpy")
        rounded_fn = sp.lambdify(symbols, rounded, "numpy")
        for angles in angles_to_check:
            a, b = np.deg2rad(angles[[index-1, index+2]])
            values = (np.cos(a), np.sin(a), np.cos(b), np.sin(b))
            reference = fk.calculate_frames(*angles)[f"g_h{index}"].matrix
            np.testing.assert_allclose(exact_fn(*values), reference, atol=1e-10)
            np.testing.assert_allclose(rounded_fn(*values), reference, atol=0.00031, rtol=0)

        fig = plt.figure(figsize=(20, 11.25), facecolor="white")
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.axis("off")
        ink, accent = "#15283F", "#176B9B"
        ax.text(.04, .93, rf"{layer} layer: $g_{{h{index}}}(\theta_{index},\theta_{index+3})$",
                fontsize=30, color=ink, va="center")
        ax.text(.04, .86, r"$c_k=\cos(\pi\theta_k/180),\quad s_k=\sin(\pi\theta_k/180)$"
                "     |     Angles in degrees; positions in mm", fontsize=20, color=ink)
        # Each cell is a complete scalar entry; line breaks indicate addition.
        xs = [.16, .39, .62, .85]
        ys = [.64, .46, .28, .155]
        for col, label in enumerate(("x-axis", "y-axis", "z-axis", "Position (mm)")):
            ax.text(xs[col], .765, label, ha="center", fontsize=22, color=accent, weight="bold")
        for row in range(4):
            for col in range(4):
                expr = rounded[row, col]
                if row < 2:
                    first, second = sp.expand(expr).coeff(c), sp.expand(expr).coeff(s)
                    lines = []
                    if first != 0:
                        lines.append(sp.latex(c) + r"\left(" + sp.latex(first) + r"\right)")
                    if second != 0:
                        lines.append(("+" if lines else "") + sp.latex(s) + r"\left(" + sp.latex(second) + r"\right)")
                    if not lines:
                        lines = [sp.latex(expr)]
                else:
                    lines = [sp.latex(expr)]
                for offset, formula in enumerate(lines):
                    ax.text(xs[col], ys[row] + (len(lines)-1)*.025 - offset*.05,
                            "$" + formula + "$", fontsize=17, ha="center", va="center", color=ink,
                            # Thicken math glyphs without changing their widths or layout.
                            path_effects=[path_effects.withStroke(linewidth=0.55, foreground=ink)])
        for x, direction in ((.035, 1), (.975, -1)):
            ax.plot([x+direction*.012, x, x, x+direction*.012], [.715, .715, .115, .115], color=ink, lw=2)
        for x in (.275, .505, .735):
            ax.plot([x, x], [.125, .705], color="#E0E7EF", lw=1)
        for y in (.55, .37, .205):
            ax.plot([.045, .965], [y, y], color="#E0E7EF", lw=1)
        ax.text(.04, .055, "World-from-H transform  |  Coefficients rounded to 4 decimals (approximate)  |  No platform constraints",
                fontsize=17, color="#53657A")
        output = output_dir / f"g_h{index}_expanded.png"
        if matrix_only:
            # Keep the original slide exports and create separate equation-only PNGs.
            # Remove titles, notation, column headings, and footer.
            for artist in list(ax.texts):
                if artist.get_position()[1] > .72 or artist.get_position()[1] < .10:
                    artist.remove()
            # Remove the subtle cell grid; retain the outer matrix brackets.
            for artist in list(ax.lines):
                if len(artist.get_xdata()) == 2:
                    artist.remove()
            # Compress matrix horizontally to make room for the equation label.
            # Widen the canvas proportionally to preserve the original text spacing.
            fig.set_size_inches(25, 5.8)
            for artist in ax.texts:
                x, y = artist.get_position()
                artist.set_position((.12 + .88*x, y))
                artist.set_fontsize(18)
            for artist in ax.lines:
                artist.set_xdata(.12 + .88*np.asarray(artist.get_xdata()))
            ax.text(.008, .415,
                    rf"$g_{{h{index}}}(\theta_{index},\theta_{index+3})=$",
                    fontsize=30, color=ink, va="center",
                    path_effects=[path_effects.withStroke(linewidth=0.8, foreground=ink)])
            output = output_dir / f"g_h{index}_matrix_only.png"
            # Tight crop to the equation and brackets, with a small white margin.
            ax.set_ylim(.10, .73)
        fig.savefig(output, dpi=180)
        if not matrix_only:
            fig.savefig(output.with_suffix(".svg"))
        plt.close(fig)
        outputs.append(output)
    return outputs


# Slide-ready implicit forward-kinematics equation for the fixed-center hip.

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
    path = REPOSITORY_ROOT / 'matrix equations' / 'hip_forward_kinematics.png'
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=200); fig.savefig(path.with_suffix('.svg')); plt.close(fig)
    return path


# Centroid/triangle hip pose and repository XYZ Euler equations.

def triangle_basis(points):
    center=points.mean(axis=0)
    u=points[0]-center; u/=np.linalg.norm(u)
    n=np.cross(points[1]-points[0],points[2]-points[0])
    n/=np.linalg.norm(n)
    if n[2]<0: n=-n
    return center,np.column_stack((u,np.cross(n,u),n))


def verify_hip_angles():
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


def render_hip_angles():
    report=verify_hip_angles()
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
    folder=REPOSITORY_ROOT/'matrix equations'; folder.mkdir(exist_ok=True)
    output=folder/'hip_pose_and_euler_angles.png'
    fig.savefig(output,dpi=180); plt.close(fig)
    (folder/'hip_pose_and_euler_verification.json').write_text(json.dumps(report,indent=2))
    print(output); print(json.dumps(report,indent=2))


# Render equation-only algebraic hip FK and verify against the existing solver.

def verify_exact_hip():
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


def render_exact_hip():
    report=verify_exact_hip()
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
    folder=REPOSITORY_ROOT/'matrix equations'; folder.mkdir(exist_ok=True)
    output=folder/'exact_hip_pose_and_euler_angles.png'
    fig.savefig(output,dpi=180); plt.close(fig)
    (folder/'exact_hip_verification.json').write_text(json.dumps(report,indent=2))
    print(output); print(json.dumps(report,indent=2))


# Four self-contained equations with fully substituted algebraic roots.

def root_rows():
    A=r'(1+x^2-y^2-z^2)'
    E=r'(1-x^2+y^2-z^2)'
    def trig(fn,i,phase):
        return rf'\{fn}\!\left(\frac{{\pi}}{{180}}(\mathbf{{\theta}}_{i}+{phase})\right)'
    c1,s1=trig('cos',1,300),trig('sin',1,300)
    c2,s2=trig('cos',2,180),trig('sin',2,180)
    c3,s3=trig('cos',3,60),trig('sin',3,60)
    return [c1+rf'[\sqrt{{3}}{A}+2(xy-z)]',
            '+'+s1+rf'[2\sqrt{{3}}(xy+z)+{E}]-2\sqrt{{3}}(xz-y)-2(yz+x)',
            '-2'+c2+r'(xy-z)-'+s2+E+r'+2(yz+x)',
            c3+rf'[-\sqrt{{3}}{A}+2(xy-z)]',
            '+'+s3+rf'[-2\sqrt{{3}}(xy+z)+{E}]+2\sqrt{{3}}(xz-y)-2(yz+x)']


def panel(ax,kind):
    ax.axis('off'); ax.set(xlim=(0,1),ylim=(0,1))
    def eq(x,y,s,size=25,ha='center'):
        ax.text(x,y,'$'+s+'$',ha=ha,va='center',fontsize=size,color='#132b40')
    args=r'(\mathbf{\theta}_1,\mathbf{\theta}_2,\mathbf{\theta}_3)'
    den='1+x^2+y^2+z^2'
    if kind=='g_hip':
        eq(.17,.78,r'\mathbf{g}_{\mathbf{hip}}'+args+'=',29)
        num=[[r'1+x^2-y^2-z^2',r'2(xy-z)',r'2(xz+y)'],
             [r'2(xy+z)',r'1-x^2+y^2-z^2',r'2(yz-x)'],
             [r'2(xz-y)',r'2(yz+x)',r'1-x^2-y^2+z^2']]
        for i,y in enumerate((.91,.82,.73)):
            for j,x in enumerate((.425,.60,.775)):
                eq(x,y,rf'\frac{{{num[i][j]}}}{{{den}}}',26)
            eq(.92,y,'243.175' if i==2 else '0',25)
        for x,s in zip((.425,.60,.775,.92),('0','0','0','1')): eq(x,.64,s)
        for x,d in ((.33,.01),(.985,-.01)):
            ax.plot([x+d,x,x,x+d],[.97,.97,.595,.595],lw=2.5,color='#132b40')
    else:
        expr={
            'alpha':r'2(yz+x),\,1-x^2-y^2+z^2',
            'beta':r'2(y-xz),\,\sqrt{(1+x^2-y^2-z^2)^2+4(xy+z)^2}',
            'gamma':r'2(xy+z),\,1+x^2-y^2-z^2'}[kind]
        eq(.5,.80,rf'\mathbf{{\{kind}}}'+args+rf'=\frac{{180}}{{\pi}}\operatorname{{atan2}}\!\left({expr}\right)',31)
    # This is the evaluation condition of the same equation, not a separate
    # definition: Root follows the real zero continuously along the input ray.
    eq(.025,.48,r'|_{(x,y,z)=}',27,ha='left')
    eq(.265,.48,r'\operatorname{Root}^{\mathbb{R},\,\mathrm{continuous}}_{(x,y,z):\,(0,0,0)\ ;\ '
       r'(\theta_1,\theta_2,\theta_3):\,(0,0,0)\to(\mathbf{\theta}_1,\mathbf{\theta}_2,\mathbf{\theta}_3)}',23)
    # Each vector component is set to zero by the Root operator. Long first
    # and third components wrap onto two lines inside one common bracket.
    for y,row in zip((.49,.405,.30,.195,.11),root_rows()):
        eq(.41,y,row,20,ha='left')
    # Delimit the two wrapped polynomial components so the vector has three
    # entries, rather than appearing to contain five independent equations.
    for top,bottom in ((.535,.365),(.24,.065)):
        for x,d in ((.405,.003),(.987,-.003)):
            ax.plot([x+d,x,x,x+d],[top,top,bottom,bottom],lw=1,color='#132b40')
    for x,d in ((.398,.006),(.994,-.006)):
        ax.plot([x+d,x,x,x+d],[.55,.55,.06,.06],lw=2,color='#132b40')


def render_standalone_hip():
    print(verify_exact_hip())
    folder=REPOSITORY_ROOT/'matrix equations'
    kinds=('g_hip','alpha','beta','gamma')
    for kind in kinds:
        fig=plt.figure(figsize=(33,14),facecolor='white')
        panel(fig.add_axes([.015,.015,.97,.97]),kind)
        fig.savefig(folder/f'{kind}_standalone.png',dpi=160)
        plt.close(fig)
    fig=plt.figure(figsize=(33,56),facecolor='white')
    for i,kind in enumerate(kinds):
        panel(fig.add_axes([.015,1-(i+1)*.25+.004,.97,.242]),kind)
    output=folder/'standalone_hip_pose_and_euler_angles.png'
    fig.savefig(output,dpi=160); plt.close(fig)
    print(output)


# Slide-ready exact drum IK candidates for the corrected robot geometry.

def verify_inverse():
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


def render_inverse():
    report=verify_inverse()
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
    folder=REPOSITORY_ROOT/'matrix equations'; folder.mkdir(exist_ok=True)
    output=folder/'inverse_kinematics.png'
    fig.savefig(output,dpi=180); plt.close(fig)
    (folder/'inverse_kinematics_verification.json').write_text(json.dumps(report,indent=2))
    print(output); print(report)


def main(argv=None):
    """Choose an equation sheet while keeping each formulation independent."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("frame-transforms", help="Independent H-frame product-of-exponentials sheet").add_argument(
        "--detailed", action="store_true", help="Render the detailed sheet with the home geometry constants")
    commands.add_parser("joint-transforms", help="Six two-factor H-frame matrices")
    commands.add_parser("frame-chain", help="Three-factor drum/joint/H-frame chain")
    commands.add_parser("expanded-matrices", help="Entry-by-entry H matrices").add_argument(
        "--matrix-only", action="store_true",
        help="Create separate PNGs containing only g(theta) = matrix; c/s notation unchanged")
    commands.add_parser("hip-fit", help="Implicit fixed-center hip transform")
    commands.add_parser("hip-angles", help="Hip transform and extrinsic XYZ Euler angles")
    commands.add_parser("exact-hip", help="Exact Cayley-chart hip equations")
    commands.add_parser("standalone-hip", help="Standalone exact hip equation panels")
    commands.add_parser("inverse", help="Analytic drum inverse-kinematics equations")
    args = parser.parse_args(argv)
    if args.command == "frame-transforms":
        render = save_detailed_equation_sheet if args.detailed else save_equation_sheet
        print(f"Saved equations to {render()}")
    elif args.command == "expanded-matrices":
        for path in save_expanded_matrices(matrix_only=args.matrix_only):
            print(f"Saved {path}")
    elif args.command == "hip-fit":
        print(save_hip_equation())
    else:
        renderers = {
            "joint-transforms": render_joint_transforms,
            "frame-chain": render_frame_chain,
            "hip-angles": render_hip_angles,
            "exact-hip": render_exact_hip,
            "standalone-hip": render_standalone_hip,
            "inverse": render_inverse,
        }
        renderers[args.command]()


if __name__ == "__main__":
    main()
