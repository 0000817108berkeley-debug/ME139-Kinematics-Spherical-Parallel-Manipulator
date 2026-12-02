"""Run with: python -m dashboard.app (from the repository root)."""

import numpy as np
from dash import Dash, ClientsideFunction, Input, Output, Patch, State, ctx, dcc, html, no_update

from dashboard.model import (
    IK_TOLERANCE_DEG,
    WORKSPACE_SLICE_THICKNESS_DEG,
    forward_pose,
    inverse_pose,
    load_workspace_samples,
    build_workspace_surface,
    mechanism_figure,
    mechanism_trace_data,
    workspace_figure,
    workspace_axis_ranges,
    empty_mechanism_figure,
)


SAMPLES = load_workspace_samples()
ALPHA_BOUNDS = (
    float(np.floor(SAMPLES[:, 6].min())),
    float(np.ceil(SAMPLES[:, 6].max())),
)
BETA_BOUNDS = (
    float(np.floor(SAMPLES[:, 7].min())),
    float(np.ceil(SAMPLES[:, 7].max())),
)
WORKSPACE_GEOMETRY = build_workspace_surface(SAMPLES)
WORKSPACE_AXIS_RANGES = workspace_axis_ranges(WORKSPACE_GEOMETRY)
WORKSPACE_INITIAL_GAMMA_DEG = 15.0
INITIAL_WORKSPACE_FIGURE, INITIAL_WORKSPACE_SAMPLE_COUNT = workspace_figure(
    WORKSPACE_GEOMETRY,
    WORKSPACE_INITIAL_GAMMA_DEG,
    (0.0, 0.0, 0.0),
)
INITIAL_HOME_POSE = forward_pose(0.0, 0.0, 0.0)
INITIAL_FK_FIGURE = mechanism_figure(
    INITIAL_HOME_POSE["frames"], "Forward kinematics · home-connected branch"
)
INITIAL_IK_FIGURE = mechanism_figure(
    INITIAL_HOME_POSE["frames"], "Inverse kinematics · verified solution"
)
ANIMATION_INTERVAL_MS = 80
ANIMATION_TICKS_PER_CYCLE = 224
ANIMATION_RAMP_TICKS = 15
WORKSPACE_POSE_EVERY_TICKS = 6
ANGLE_SLIDER_STEP_DEG = 0.01


def forward_animation_angles(tick, start_angles=(15.0, 15.0, 15.0)):
    tick = max(0, int(tick))
    phase_tick = max(0, tick - ANIMATION_RAMP_TICKS) % ANIMATION_TICKS_PER_CYCLE
    phase = phase_tick * (2.0 * np.pi / ANIMATION_TICKS_PER_CYCLE)
    shared_angle = 15.0 + 15.0 * np.sin(phase)
    path = np.full(3, shared_angle)
    if tick < ANIMATION_RAMP_TICKS:
        progress = tick / ANIMATION_RAMP_TICKS
        blend = progress * progress * (3.0 - 2.0 * progress)
        path = np.asarray(start_angles, dtype=float) + blend * (
            path - np.asarray(start_angles, dtype=float)
        )
    return tuple(float(np.clip(value, 0.0, 30.0)) for value in path)


def inverse_animation_ramp(start_angles):
    start = np.asarray(start_angles, dtype=float)
    if start.shape != (3,) or not np.isfinite(start).all():
        raise ValueError("IK animation start must contain three finite angles")
    ramp = []
    for tick in range(ANIMATION_RAMP_TICKS):
        progress = tick / ANIMATION_RAMP_TICKS
        blend = progress * progress * (3.0 - 2.0 * progress)
        joint_angles = start * (1.0 - blend)
        ramp.append(forward_pose(*joint_angles)["euler_xyz_deg"].tolist())
    return ramp


def inverse_animation_angles(tick, start_angles=(0.0, 0.0, 0.0)):
    tick = max(0, int(tick))
    if tick < ANIMATION_RAMP_TICKS:
        progress = tick / ANIMATION_RAMP_TICKS
        blend = progress * progress * (3.0 - 2.0 * progress)
        joint_angles = np.asarray(start_angles, dtype=float) * (1.0 - blend)
        return tuple(float(value) for value in forward_pose(*joint_angles)["euler_xyz_deg"])
    phase = (tick - ANIMATION_RAMP_TICKS) % ANIMATION_TICKS_PER_CYCLE
    half_cycle = ANIMATION_TICKS_PER_CYCLE // 2
    gamma_tick = phase if phase <= half_cycle else ANIMATION_TICKS_PER_CYCLE - phase
    gamma = gamma_tick * 30.0 / half_cycle
    return 0.0, 0.0, gamma


def toggle_animation(clicks, disabled, label):
    if not clicks:
        return disabled, label
    enabled = bool(disabled)
    return not enabled, f"Pause {label}" if enabled else f"Animate {label}"


def _slider(identifier, label, minimum, maximum, value, step, compact=False):
    return html.Div(
        className="control compact-control" if compact else "control",
        children=[
            html.Label(label, htmlFor=identifier),
            dcc.Slider(
                id=identifier, min=minimum, max=maximum, value=value,
                className="angle-slider",
                step=step, marks={minimum: f"{minimum:g}°", maximum: f"{maximum:g}°"},
                updatemode="drag",
                tooltip={"placement": "top", "always_visible": False},
            ),
        ],
    )


def _matrix_text(matrix):
    return "\n".join(
        "[" + "  ".join(f"{value: .6f}" for value in row) + "]"
        for row in np.asarray(matrix, dtype=float)
    )


app = Dash(__name__, title="Spherical wrist linkage")
app.layout = html.Div(
    className="page",
    children=[
        html.H1("Spherical wrist linkage · local kinematics dashboard"),
        html.P(
            "Home-connected assembly branch · drum inputs in degrees · "
            "world-frame translations in millimetres."
        ),
        html.Div(
            className="frame-toggle",
            children=[
                html.Strong("Mechanism display"),
                dcc.Checklist(
                    id="show-frames",
                    options=[{"label": "Show enlarged coordinate frames", "value": "on"}],
                    value=["on"],
                    inline=True,
                ),
                html.Span(
                    "Frame axes are 30 mm long (42 mm for the hip/end-effector frame).",
                    className="note",
                ),
            ],
        ),
        dcc.Store(
            id="fk-pose",
            data={"angles_deg": [0.0, 0.0, 0.0], "euler_deg": [0.0, 0.0, 0.0]},
        ),
        dcc.Store(id="ik-last-solution"),
        dcc.Store(id="fk-render-data"),
        dcc.Store(id="ik-render-data"),
        dcc.Store(id="fk-plot-restyle-status"),
        dcc.Store(id="ik-plot-restyle-status"),
        dcc.Store(id="fk-animation-start", data=[0.0, 0.0, 0.0]),
        dcc.Store(id="ik-animation-start", data=[0.0, 0.0, 0.0]),
        dcc.Store(id="ik-animation-ramp", data=[]),
        dcc.Interval(
            id="fk-animation-interval",
            interval=ANIMATION_INTERVAL_MS,
            n_intervals=0,
            disabled=True,
        ),
        dcc.Interval(
            id="ik-animation-interval",
            interval=ANIMATION_INTERVAL_MS,
            n_intervals=0,
            disabled=True,
        ),
        html.Main(
            className="dashboard-grid",
            children=[
                html.Section(
                    className="panel view-card",
                    children=[
                        html.H2("Forward kinematics"),
                        _slider(
                            "theta1", "θ₁ · top drum", 0, 30, 0,
                            ANGLE_SLIDER_STEP_DEG, compact=True,
                        ),
                        _slider(
                            "theta2", "θ₂ · middle drum", 0, 30, 0,
                            ANGLE_SLIDER_STEP_DEG, compact=True,
                        ),
                        _slider(
                            "theta3", "θ₃ · bottom drum", 0, 30, 0,
                            ANGLE_SLIDER_STEP_DEG, compact=True,
                        ),
                        html.Button(
                            "Animate FK",
                            id="fk-animation-button",
                            n_clicks=0,
                            className="action animation-button",
                        ),
                        html.P(
                            "All three drums follow the same smooth, closure-verified sweep; "
                            "collision checking is not part of the source model.",
                            className="note",
                        ),
                        dcc.Graph(
                            id="fk-plot",
                            config={"displayModeBar": True, "scrollZoom": True},
                            figure=INITIAL_FK_FIGURE,
                        ),
                        html.Div(id="fk-angle-values", className="readout"),
                        html.Div(id="fk-status", className="status"),
                        html.Div(
                            className="result-cell",
                            children=[
                                html.H3("End-effector orientation"),
                                html.Pre(id="fk-orientation", className="result-value"),
                            ],
                        ),
                        html.Div(
                            className="result-cell matrix-cell",
                            children=[
                                html.H3("T_S_hip · maps hip coordinates into world S"),
                                html.Pre(id="fk-matrix", className="result-value matrix"),
                            ],
                        ),
                    ],
                ),
                html.Section(
                    className="panel view-card",
                    children=[
                        html.H2("Inverse kinematics"),
                        html.Div(className="card-subtitle", children="Target orientation · extrinsic world XYZ"),
                        _slider(
                            "alpha", "α · world X (degrees)", *ALPHA_BOUNDS, 0,
                            ANGLE_SLIDER_STEP_DEG, compact=True,
                        ),
                        _slider(
                            "beta", "β · world Y (degrees)", *BETA_BOUNDS, 0,
                            ANGLE_SLIDER_STEP_DEG, compact=True,
                        ),
                        _slider(
                            "gamma", "γ · world Z (degrees)", 0, 30, 0,
                            ANGLE_SLIDER_STEP_DEG, compact=True,
                        ),
                        html.Button(
                            "Animate IK",
                            id="ik-animation-button",
                            n_clicks=0,
                            className="action animation-button",
                        ),
                        html.P(
                            "Eases from the current verified pose, then sweeps the reachable pure-γ path.",
                            className="note",
                        ),
                        html.Button(
                            "Use current FK orientation",
                            id="transfer-fk",
                            n_clicks=0,
                            className="action secondary-action",
                        ),
                        html.P(
                            f"α control range {ALPHA_BOUNDS[0]:g}° to {ALPHA_BOUNDS[1]:g}° "
                            f"and β {BETA_BOUNDS[0]:g}° to {BETA_BOUNDS[1]:g}° are rounded "
                            "extents of the cached samples, not certified workspace limits.",
                            className="note",
                        ),
                        dcc.Graph(
                            id="ik-plot",
                            config={"displayModeBar": True, "scrollZoom": True},
                            figure=INITIAL_IK_FIGURE,
                        ),
                        html.Div(id="ik-status", className="status"),
                        html.Div(
                            className="result-cell",
                            children=[
                                html.H3("Solved actuated angles"),
                                html.Pre(id="ik-joints", className="result-value"),
                            ],
                        ),
                        html.Div(
                            className="result-cell",
                            children=[
                                html.H3("Achieved orientation and SO(3) error"),
                                html.Pre(id="ik-orientation", className="result-value"),
                            ],
                        ),
                        html.Div(
                            className="result-cell matrix-cell",
                            children=[
                                html.H3("Verified T_S_hip"),
                                html.Pre(id="ik-matrix", className="result-value matrix"),
                            ],
                        ),
                        html.P(
                            f"Acceptance tolerance: {IK_TOLERANCE_DEG:.2f}° SO(3) angular distance. "
                            "Passive-angle limits and collision checks are not defined by the source model.",
                            className="note",
                        ),
                    ],
                ),
                html.Section(
                    className="panel view-card",
                    children=[
                        html.H2("Workspace explorer"),
                        _slider(
                            "gamma-slice",
                            "Constant γ slice (degrees)",
                            0,
                            30,
                            WORKSPACE_INITIAL_GAMMA_DEG,
                            ANGLE_SLIDER_STEP_DEG,
                        ),
                        html.Div(
                            id="workspace-count",
                            className="readout",
                            children=(
                                f"{INITIAL_WORKSPACE_SAMPLE_COUNT:,} cached orientation "
                                "samples fall inside the selected band."
                            ),
                        ),
                        html.P(
                            f"Purple shell: mapped boundary of the cached {len(SAMPLES):,}-pose input grid. "
                            f"Slice thickness: {WORKSPACE_SLICE_THICKNESS_DEG:.2f}° total; dashed curves "
                            "mark its two γ bounds. Boundaries are sampled, not certified; an empty "
                            "band does not prove physical unreachability.",
                            className="note",
                        ),
                        dcc.Graph(
                            id="workspace-plot",
                            config={"displayModeBar": True, "scrollZoom": True},
                            figure=INITIAL_WORKSPACE_FIGURE,
                        ),
                    ],
                ),
            ],
        ),
    ],
)


@app.callback(
    Output("fk-angle-values", "children"),
    Output("fk-status", "children"),
    Output("fk-orientation", "children"),
    Output("fk-matrix", "children"),
    Output("fk-pose", "data"),
    Output("fk-render-data", "data"),
    Input("theta1", "value"),
    Input("theta2", "value"),
    Input("theta3", "value"),
    Input("show-frames", "value"),
    Input("fk-animation-interval", "disabled"),
    State("fk-animation-interval", "n_intervals"),
)
def update_forward_view(
    theta1, theta2, theta3, frame_values, animation_disabled,
    animation_tick,
):
    pose, angles, status, orientation, matrix, pose_data = _forward_outputs(
        theta1, theta2, theta3
    )
    show_frames = bool(frame_values is None or "on" in frame_values)
    traces = mechanism_trace_data(pose["frames"], show_frames) if pose else []
    render_data = {
        "empty": pose is None,
        "status": status,
        "traces": traces,
        "euler_deg": pose_data["euler_deg"] if pose_data else None,
        "animated": not animation_disabled,
        "tick": animation_tick or 0,
    }
    return (
        angles, status, orientation, matrix, pose_data, render_data,
    )


def _forward_outputs(theta1, theta2, theta3):
    angles = np.asarray([theta1, theta2, theta3], dtype=float)
    try:
        pose = forward_pose(theta1, theta2, theta3)
    except (RuntimeError, ValueError, np.linalg.LinAlgError) as error:
        message = f"Forward kinematics did not return a verified pose: {error}"
        return (
            None,
            " · ".join(f"θ{i} = {value:.2f}°" for i, value in enumerate(angles, 1)),
            message,
            "No achieved orientation",
            "No transform (pose not verified)",
            None,
        )
    euler = np.asarray(pose["euler_xyz_deg"], dtype=float)
    passive = np.asarray(pose["passive_angles_deg"], dtype=float)
    return (
        pose,
        " · ".join(f"θ{i} = {value:.2f}°" for i, value in enumerate(angles, 1)),
        (
            "Closure verified · maximum attachment error "
            f"{pose['max_attachment_error_mm']:.3g} mm · "
            "passive θ₄–θ₆ = "
            + ", ".join(f"{value:.3f}°" for value in passive)
            + " (no passive limits specified)"
        ),
        " · ".join(f"{symbol} = {value:.4f}°" for symbol, value in zip("αβγ", euler)),
        _matrix_text(pose["frames"]["g_hip"].matrix),
        {"angles_deg": angles.tolist(), "euler_deg": euler.tolist()},
    )


def render_forward(theta1, theta2, theta3, frame_values=None):
    pose, angles, status, orientation, matrix, pose_data = _forward_outputs(
        theta1, theta2, theta3
    )
    if pose is None:
        figure = empty_mechanism_figure(
            status, "Forward kinematics unavailable"
        )
    else:
        show_frames = bool(frame_values is None or "on" in frame_values)
        figure = mechanism_figure(
            pose["frames"],
            "Forward kinematics · home-connected branch",
            show_frames=show_frames,
        )
    return figure, angles, status, orientation, matrix, pose_data


@app.callback(
    Output("fk-animation-interval", "disabled"),
    Output("fk-animation-button", "children"),
    Output("fk-animation-start", "data"),
    Output("fk-animation-interval", "n_intervals"),
    Input("fk-animation-button", "n_clicks"),
    State("fk-animation-interval", "disabled"),
    State("theta1", "value"),
    State("theta2", "value"),
    State("theta3", "value"),
    prevent_initial_call=True,
)
def toggle_fk_animation(clicks, disabled, theta1, theta2, theta3):
    next_disabled, label = toggle_animation(clicks, disabled, "FK")
    if disabled:
        return next_disabled, label, [theta1, theta2, theta3], 0
    return next_disabled, label, no_update, no_update


app.clientside_callback(
    """
    function(tickValue, startAngles) {
        const tick = Math.max(0, Math.floor(Number(tickValue) || 0));
        const rampTicks = __RAMP_TICKS__;
        const cycleTicks = __CYCLE_TICKS__;
        const phaseTick = Math.max(0, tick - rampTicks) % cycleTicks;
        const phase = phaseTick * (2 * Math.PI / cycleTicks);
        const sharedAngle = 15 + 15 * Math.sin(phase);
        let angles = [sharedAngle, sharedAngle, sharedAngle];
        if (tick < rampTicks) {
            const progress = tick / rampTicks;
            const blend = progress * progress * (3 - 2 * progress);
            angles = angles.map((value, index) =>
                Number(startAngles[index]) +
                blend * (value - Number(startAngles[index]))
            );
        }
        return angles;
    }
    """.replace(
        "__RAMP_TICKS__", str(ANIMATION_RAMP_TICKS)
    ).replace(
        "__CYCLE_TICKS__", str(ANIMATION_TICKS_PER_CYCLE)
    ),
    Output("theta1", "value"),
    Output("theta2", "value"),
    Output("theta3", "value"),
    Input("fk-animation-interval", "n_intervals"),
    State("fk-animation-start", "data"),
    prevent_initial_call=True,
)
def transfer_forward_pose(clicks, pose_data):
    if not clicks or not pose_data:
        return no_update, no_update, no_update
    alpha, beta, gamma = pose_data["euler_deg"]
    return float(alpha), float(beta), float(gamma)


@app.callback(
    Output("ik-animation-interval", "disabled"),
    Output("ik-animation-button", "children"),
    Output("ik-animation-start", "data"),
    Output("ik-animation-interval", "n_intervals"),
    Output("ik-animation-ramp", "data"),
    Input("ik-animation-button", "n_clicks"),
    State("ik-animation-interval", "disabled"),
    State("ik-last-solution", "data"),
    prevent_initial_call=True,
)
def toggle_ik_animation(clicks, disabled, last_solution):
    next_disabled, label = toggle_animation(clicks, disabled, "IK")
    if disabled:
        start_angles = (
            last_solution["angles_deg"] if last_solution
            else [0.0, 0.0, 0.0]
        )
        return (
            next_disabled, label, start_angles, 0,
            inverse_animation_ramp(start_angles),
        )
    return next_disabled, label, no_update, no_update, no_update


app.clientside_callback(
    """
    function(transferClicks, tickValue, pose, ramp) {
        const trigger = dash_clientside.callback_context.triggered_id;
        if (trigger === "transfer-fk") {
            if (!transferClicks || !pose) {
                return [dash_clientside.no_update,
                        dash_clientside.no_update,
                        dash_clientside.no_update];
            }
            return pose.euler_deg;
        }
        if (trigger !== "ik-animation-interval") {
            return [dash_clientside.no_update,
                    dash_clientside.no_update,
                    dash_clientside.no_update];
        }
        const tick = Math.max(0, Math.floor(Number(tickValue) || 0));
        const rampTicks = __RAMP_TICKS__;
        const cycleTicks = __CYCLE_TICKS__;
        if (tick < ramp.length) {
            return ramp[tick];
        }
        const phase = (tick - rampTicks) % cycleTicks;
        const halfCycle = cycleTicks / 2;
        const gammaTick = phase <= halfCycle ? phase : cycleTicks - phase;
        return [0, 0, gammaTick * 30 / halfCycle];
    }
    """.replace(
        "__RAMP_TICKS__", str(ANIMATION_RAMP_TICKS)
    ).replace(
        "__CYCLE_TICKS__", str(ANIMATION_TICKS_PER_CYCLE)
    ),
    Output("alpha", "value"),
    Output("beta", "value"),
    Output("gamma", "value"),
    Input("transfer-fk", "n_clicks"),
    Input("ik-animation-interval", "n_intervals"),
    State("fk-pose", "data"),
    State("ik-animation-ramp", "data"),
    prevent_initial_call=True,
)
@app.callback(
    Output("ik-status", "children"),
    Output("ik-joints", "children"),
    Output("ik-orientation", "children"),
    Output("ik-matrix", "children"),
    Output("ik-last-solution", "data"),
    Output("ik-render-data", "data"),
    Input("alpha", "value"),
    Input("beta", "value"),
    Input("gamma", "value"),
    Input("show-frames", "value"),
    Input("ik-animation-interval", "disabled"),
    State("ik-last-solution", "data"),
    State("ik-animation-interval", "n_intervals"),
)
def update_inverse_view(
    alpha, beta, gamma, frame_values, animation_disabled, previous_data,
    animation_tick,
):
    solution, status, joints, orientation, matrix, solution_data = (
        _inverse_outputs(alpha, beta, gamma, previous_data)
    )
    is_empty = solution is None
    traces = (
        mechanism_trace_data(
            solution["frames"], frame_values is None or "on" in frame_values
        )
        if solution is not None
        else []
    )
    render_data = {
        "empty": is_empty,
        "status": status,
        "traces": traces,
        "animated": not animation_disabled,
        "tick": animation_tick or 0,
    }
    return (
        status, joints, orientation, matrix, solution_data,
        render_data,
    )


def _inverse_outputs(alpha, beta, gamma, previous_data):
    previous = previous_data.get("angles_deg") if previous_data else None
    result = inverse_pose(alpha, beta, gamma, previous)
    if not result["valid"]:
        return (
            None,
            result["message"],
            "No valid solution",
            "No achieved pose",
            "No transform (target not verified)",
            no_update,
        )
    angles = result["angles_deg"]
    achieved = result["achieved_angles_deg"]
    return (
        result,
        result["message"],
        " · ".join(f"θ{i} = {value:.4f}°" for i, value in enumerate(angles, 1)),
        " · ".join(
            f"{symbol} = {value:.4f}°"
            for symbol, value in zip("αβγ", achieved)
        )
        + f"\nSO(3) orientation error = {result['orientation_error_deg']:.6f}°",
        _matrix_text(result["transform"]),
        {"angles_deg": angles},
    )


def render_inverse(alpha, beta, gamma, frame_values, previous_data):
    result, status, joints, orientation, matrix, solution_data = _inverse_outputs(
        alpha, beta, gamma, previous_data
    )
    if result is None:
        figure = empty_mechanism_figure(status)
    else:
        show_frames = bool(frame_values is None or "on" in frame_values)
        figure = mechanism_figure(
            result["frames"],
            "Inverse kinematics · verified solution",
            show_frames=show_frames,
        )
    return figure, status, joints, orientation, matrix, solution_data





app.clientside_callback(
    ClientsideFunction(namespace="kinematics", function_name="render_ik"),
    Output("ik-plot-restyle-status", "data"),
    Input("ik-render-data", "data"),
    prevent_initial_call=True,
)


def render_workspace(gamma_slice, pose_data):
    current = pose_data["euler_deg"] if pose_data else None
    figure, count = workspace_figure(WORKSPACE_GEOMETRY, gamma_slice, current)
    return figure, f"{count:,} cached orientation samples fall inside the selected band."


def _workspace_guide_coordinates(current):
    if current is None or not np.isfinite(np.asarray(current, dtype=float)).all():
        return [
            {"x": [None, None], "y": [None, None], "z": [None, None]}
            for _ in range(3)
        ]
    alpha, beta, gamma = map(float, current)
    (alpha_min, alpha_max), (beta_min, beta_max), (gamma_min, gamma_max) = (
        WORKSPACE_AXIS_RANGES
    )
    return [
        {"x": [alpha_min, alpha_max], "y": [beta, beta], "z": [gamma, gamma]},
        {"x": [alpha, alpha], "y": [beta_min, beta_max], "z": [gamma, gamma]},
        {"x": [alpha, alpha], "y": [beta, beta], "z": [gamma_min, gamma_max]},
    ]


def _workspace_pose_patch(current):
    patch = Patch()
    for offset, coordinates in enumerate(_workspace_guide_coordinates(current)):
        trace_index = offset - 4
        for coordinate in ("x", "y", "z"):
            patch["data"][trace_index][coordinate] = coordinates[coordinate]
    if current is None or not np.isfinite(np.asarray(current, dtype=float)).all():
        marker = [None, None, None]
    else:
        marker = list(map(float, current))
    for coordinate, value in zip(("x", "y", "z"), marker):
        patch["data"][-1][coordinate] = [value]
    return patch





@app.callback(
    Output("workspace-plot", "figure"),
    Output("workspace-count", "children"),
    Input("fk-render-data", "data"),
    Input("gamma-slice", "value"),
    Input("fk-animation-interval", "disabled"),
    State("fk-pose", "data"),
    prevent_initial_call=True,
)
def update_workspace_view(render_data, gamma_slice, animation_disabled, pose_data):
    if ctx.triggered_id == "gamma-slice":
        workspace, count = render_workspace(gamma_slice, pose_data)
        return workspace, count
    if render_data is None:
        return no_update, no_update
    if (
        not animation_disabled
        and render_data.get("animated")
        and render_data.get("tick", 0) % WORKSPACE_POSE_EVERY_TICKS
    ):
        return no_update, no_update
    return _workspace_pose_patch(
        None if render_data["empty"] else render_data["euler_deg"]
    ), no_update


app.clientside_callback(
    ClientsideFunction(namespace="kinematics", function_name="render_fk"),
    Output("fk-plot-restyle-status", "data"),
    Input("fk-render-data", "data"),
    prevent_initial_call=True,
)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8050, debug=True, dev_tools_ui=False)
