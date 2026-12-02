"""Slide-sized, entry-by-entry H matrices derived from the current home model."""

from plotting.paths import REPOSITORY_ROOT

import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
import numpy as np
import sympy as sp

import kinematics.forward as fk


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


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix-only", action="store_true",
                        help="Create separate PNGs containing only g(theta) = matrix; c/s notation unchanged")
    args = parser.parse_args()
    for path in save_expanded_matrices(matrix_only=args.matrix_only):
        print(f"Saved {path}")
