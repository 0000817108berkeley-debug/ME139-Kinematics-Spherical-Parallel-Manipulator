"""Four permanently visible dashboard panels with shared FK motion controls."""
from dash import dcc, html


def slider(identifier, label, bounds, value=0, compact=True):
    lo, hi = bounds
    return html.Div(className="control compact-control" if compact else "control", children=[
        html.Label(label, htmlFor=identifier),
        dcc.Slider(id=identifier, min=lo, max=hi, value=value, step=0.01,
                   className="angle-slider", marks={lo: f"{lo:g}°", hi: f"{hi:g}°"},
                   updatemode="drag", tooltip={"placement": "top", "always_visible": False}),
    ])


def graph(identifier, figure):
    return dcc.Graph(id=identifier, figure=figure,
                     config={"displayModeBar": True, "scrollZoom": True}, responsive=True)


def result(title, identifier, matrix=False, initial=None, class_name=""):
    classes = "result-cell matrix-cell" if matrix else "result-cell"
    return html.Div(className=f"{classes} {class_name}".strip(), children=[
        html.H3(title), html.Pre(id=identifier, children=(initial or {}).get(identifier, "Awaiting verified pose"),
                                className="result-value matrix" if matrix else "result-value")])


def matrices(prefix, initial=None):
    initial = initial or {}
    return html.Div(className="kinematic-matrices", children=[
        html.Div(className="result-cell matrix-cell transform-cell", children=[
            html.H3("End-effector → world · T_S,hip"),
            html.Pre(id=prefix + "-matrix", children=initial.get(prefix + "-matrix", "Awaiting verified pose"),
                     className="result-value matrix"),
            html.P("4×4 · p_S = T_S,hip p_hip. Translation in mm.", className="note"),
        ]),
        html.Div(className="result-cell matrix-cell jacobian-cell", children=[
            html.H3("Jacobian · J_S,hip (6×3)"),
            html.Pre(id=prefix + "-jacobian", children=initial.get(prefix + "-jacobian", "Awaiting verified pose"),
                     className="result-value matrix"),
            html.P("[v; ω] = J θ̇ in world S. Rows: v (mm/s), ω (rad/s), each x/y/z. "
                   "Columns: drum rates 1–3 (rad/s).", className="note"),
        ]),
        html.Div(className="result-cell matrix-cell inverse-jacobian-cell", children=[
            html.H3("Angular Jacobian inverse · Jω⁻¹ (3×3)"),
            html.Pre(id=prefix + "-inverse-jacobian",
                     children=initial.get(prefix + "-inverse-jacobian", "Awaiting verified pose"),
                     className="result-value matrix"),
            html.P("θ̇ = Jω⁻¹ ω · world angular velocity → drum rates, both in rad/s. "
                   "Jω is the angular block of J.", className="note"),
        ]),
        html.Div(id=prefix + "-jacobian-status",
                 children=initial.get(prefix + "-jacobian-status", "Awaiting Jacobian verification"),
                 className="jacobian-status"),
    ])


def make_layout(figures, alpha_bounds, beta_bounds, sample_count, slice_count, config, initial=None):
    """Build the panels; initial maps component IDs to initial children/store data."""
    initial = initial or {}
    labels = ["Forward kinematics", "Inverse kinematics", "Intermediate joint space explorer", "Workspace explorer"]
    return html.Div(className="page", children=[
        html.H1("Spherical wrist linkage · local kinematics dashboard"),
        html.P("Home-connected assembly branch · drum inputs in degrees · world-frame translations in millimetres."),
        dcc.Store(id="motion-config", data=config),
        dcc.Store(id="fk-controller-status"), dcc.Store(id="fk-pose", data=initial.get("fk-pose")),
        dcc.Store(id="ik-last-solution", data=initial.get("ik-last-solution")), dcc.Store(id="ik-render-data"),
        dcc.Store(id="ik-plot-restyle-status"), dcc.Store(id="workspace-render-data"),
        dcc.Store(id="workspace-restyle-status"),
        html.Div(className="frame-toggle", children=[
            html.Strong("Mechanism display"),
            dcc.Checklist(id="show-frames", options=[{"label": "Show enlarged coordinate frames", "value": "on"}], value=["on"], inline=True),
            html.Span("Frame axes: 30 mm (hip: 42 mm). Gold clock hands show physical drum rotation.", className="note"),
        ]),
        html.Section(className="panel motion-controls", children=[
            html.Div(className="motion-sliders", children=[
                slider("theta1", "θ₁ · top drum", (0, 30)),
                slider("theta2", "θ₂ · middle drum", (0, 30)),
                slider("theta3", "θ₃ · bottom drum", (0, 30)),
            ]),
            html.Button("Animate FK", id="fk-animation-button", n_clicks=0, className="action animation-button"),
            html.Div(id="fk-angle-values", children=initial.get("fk-angle-values", "θ₁ = 0.00° · θ₂ = 0.00° · θ₃ = 0.00°"), className="readout"),
            html.P("Phase-offset drum loop with a smooth start. Dragging a drum slider pauses motion. Closure is verified; collision checking is not part of the source model.", className="note"),
        ]),
        html.Main(className="dashboard-grid", children=[
            html.Section(id="fk-panel", className="panel view-card", children=[
                html.H2(labels[0]),
                result("Output α, β, γ · extrinsic world XYZ (degrees)", "fk-orientation",
                       initial=initial, class_name="primary-readout"),
                matrices("fk", initial),
                graph("fk-plot", figures["fk"]),
                html.Div(id="fk-status", children=initial.get("fk-status"), className="status"),
            ]),
            html.Section(id="ik-panel", className="panel view-card", children=[
                html.H2(labels[1]),
                result("Solved drum angles · θ₁, θ₂, θ₃ (degrees)", "ik-joints",
                       initial=initial, class_name="primary-readout"),
                html.Div("Target orientation · extrinsic world XYZ", className="card-subtitle"),
                slider("alpha", "α · world X", alpha_bounds),
                slider("beta", "β · world Y", beta_bounds),
                slider("gamma", "γ · world Z", (0, 30)),
                html.P("Control ranges are rounded extents of cached samples, not certified workspace limits.", className="note"),
                result("Achieved extrinsic XYZ orientation · SO(3) error", "ik-orientation",
                       initial=initial, class_name="achieved-readout"),
                matrices("ik", initial),
                graph("ik-plot", figures["ik"]), html.Div(id="ik-status", children=initial.get("ik-status"), className="status"),
                html.P("Acceptance tolerance: 0.05° SO(3) distance. Passive limits and collisions are not defined by the source model.", className="note"),
            ]),
            html.Section(id="intermediate-panel", className="panel view-card", children=[
                html.H2(labels[2]),
                html.Div(id="intermediate-values", children=initial.get("intermediate-values"), className="readout"),
                html.P("Green: sampled home-connected 2D surface in (θ₄, θ₅, θ₆), in degrees, with its boundary outlined. Red marker and three guides: intermediate angles from the same verified FK configuration as the mechanism; no projection onto the mesh.", className="note"),
                graph("intermediate-plot", figures["intermediate"]),
            ]),
            html.Section(id="workspace-panel", className="panel view-card", children=[
                html.H2(labels[3]), slider("gamma-slice", "Constant γ slice (degrees)", (0, 30), 15, False),
                html.Div(id="workspace-count", className="readout", children=f"{slice_count:,} cached orientation samples fall inside the selected band."),
                html.P(f"Purple shell: mapped boundary of the cached {sample_count:,}-pose grid. Slice thickness: 2.50°. Boundaries are sampled, not certified; an empty band does not prove unreachability.", className="note"),
                graph("workspace-plot", figures["workspace"]),
            ]),
        ]),
    ])
