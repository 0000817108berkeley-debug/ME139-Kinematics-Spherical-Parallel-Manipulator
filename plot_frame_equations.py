"""Render H-frame equations from the current home geometry; no external LaTeX needed."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import expm

import forward_kinematics as fk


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
    output = Path(__file__).resolve().parent / "matrix equations" / "independent_frame_equations_detailed.png"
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
    output = Path(__file__).resolve().parent / "matrix equations" / "independent_frame_equations.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    fig.savefig(output.with_suffix(".svg"))
    plt.close(fig)
    return output


if __name__ == "__main__":
    print(f"Saved equations to {save_equation_sheet()}")
