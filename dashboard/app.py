"""Local dashboard entry point: python -m dashboard.app."""
import numpy as np
from dash import Dash, ClientsideFunction, Input, Output, State, no_update
from flask import jsonify, request

from dashboard.model import (
    IK_TOLERANCE_DEG, WORKSPACE_SLICE_THICKNESS_DEG,
    forward_pose, inverse_pose, load_workspace_samples, build_workspace_surface,
    build_intermediate_surface, intermediate_figure, intermediate_axis_ranges, mechanism_figure,
    mechanism_trace_data, workspace_figure, workspace_axis_ranges,
    empty_mechanism_figure,
)
from dashboard.layout import make_layout
from dashboard.jacobian import jacobian_outputs
from dashboard.trajectory import (
    animation_angles, PERIOD_SECONDS, RAMP_SECONDS,
    CENTER_DEG, AMPLITUDES_DEG, PHASES_RAD,
)

SAMPLES = load_workspace_samples()
ALPHA_BOUNDS = (float(np.floor(SAMPLES[:, 6].min())), float(np.ceil(SAMPLES[:, 6].max())))
BETA_BOUNDS = (float(np.floor(SAMPLES[:, 7].min())), float(np.ceil(SAMPLES[:, 7].max())))
WORKSPACE_GEOMETRY = build_workspace_surface(SAMPLES)
WORKSPACE_AXIS_RANGES = workspace_axis_ranges(WORKSPACE_GEOMETRY)
INTERMEDIATE_GEOMETRY = build_intermediate_surface(SAMPLES)
WORKSPACE_INITIAL_GAMMA_DEG = 15.0
INITIAL_WORKSPACE_FIGURE, INITIAL_WORKSPACE_SAMPLE_COUNT = workspace_figure(
    WORKSPACE_GEOMETRY, WORKSPACE_INITIAL_GAMMA_DEG, (0.0, 0.0, 0.0))
INITIAL_HOME_POSE = forward_pose(0.0, 0.0, 0.0)
INITIAL_FK_FIGURE = mechanism_figure(INITIAL_HOME_POSE["frames"], "Forward kinematics · home-connected branch")
INITIAL_IK_FIGURE = mechanism_figure(INITIAL_HOME_POSE["frames"], "Inverse kinematics · verified solution")
INITIAL_INTERMEDIATE_FIGURE = intermediate_figure(INTERMEDIATE_GEOMETRY, INITIAL_HOME_POSE["passive_angles_deg"])
ANGLE_SLIDER_STEP_DEG = 0.01

app = Dash(__name__, title="Spherical wrist linkage")

def _matrix_text(matrix):
    return "\n".join(
        "[" + "  ".join(f"{value: .6f}" for value in row) + "]"
        for row in np.asarray(matrix, dtype=float)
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
    return _format_forward_pose(angles, pose)


def _format_forward_pose(angles, pose):
    """Use the same verified frames for every FK readout, including startup."""
    euler = np.asarray(pose["euler_xyz_deg"], dtype=float)
    passive = np.asarray(pose["passive_angles_deg"], dtype=float)
    jacobians = jacobian_outputs(pose["frames"])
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
        {"angles_deg": angles.tolist(), "euler_deg": euler.tolist(), "passive_deg": passive.tolist(),
         "jacobian_text": jacobians["jacobian"],
         "inverse_jacobian_text": jacobians["inverse_jacobian"],
         "jacobian_status": jacobians["status"]},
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


def render_workspace(gamma_slice, pose_data):
    current = pose_data["euler_deg"] if pose_data else None
    figure, count = workspace_figure(WORKSPACE_GEOMETRY, gamma_slice, current)
    return figure, f"{count:,} cached orientation samples fall inside the selected band."


def build_fk_update(angles, show_frames=True):
    """One authoritative solve feeds all readouts, geometry and explorer markers."""
    pose, text, status, orientation, matrix, pose_data = _forward_outputs(*angles)
    return {
        "empty": pose is None, "status": status, "angles_text": text,
        "orientation": orientation, "matrix": matrix, "pose": pose_data,
        "jacobian": pose_data["jacobian_text"] if pose_data else "No Jacobian (pose not verified)",
        "inverse_jacobian": pose_data["inverse_jacobian_text"] if pose_data else "No inverse Jacobian (pose not verified)",
        "jacobian_status": pose_data["jacobian_status"] if pose_data else "No verified pose for velocity mapping.",
        "traces": mechanism_trace_data(pose["frames"], show_frames) if pose else [],
    }


# Render meaningful values in the initial page, before clientside hydration.
# Reuse the already solved home pose that produced both mechanism figures.
_, initial_angles, initial_status, initial_orientation, initial_matrix, initial_pose_data = (
    _format_forward_pose(np.zeros(3), INITIAL_HOME_POSE)
)
INITIAL_READOUTS = {
    "fk-angle-values": initial_angles, "fk-status": initial_status,
    "fk-orientation": initial_orientation, "fk-pose": initial_pose_data,
    "ik-joints": initial_angles,
    "ik-orientation": initial_orientation + "\nSO(3) orientation error = 0.000000°",
    "ik-status": "Verified home pose · target orientation α = β = γ = 0°",
    "ik-last-solution": {"angles_deg": [0.0, 0.0, 0.0]},
    "intermediate-values": " · ".join(
        f"θ{i} = {value:.4f}°" for i, value in enumerate(initial_pose_data["passive_deg"], 4)
    ),
}
for prefix in ("fk", "ik"):
    INITIAL_READOUTS.update({
        prefix + "-matrix": initial_matrix,
        prefix + "-jacobian": initial_pose_data["jacobian_text"],
        prefix + "-inverse-jacobian": initial_pose_data["inverse_jacobian_text"],
        prefix + "-jacobian-status": initial_pose_data["jacobian_status"],
    })
app.layout = make_layout(
    {"fk": INITIAL_FK_FIGURE, "ik": INITIAL_IK_FIGURE,
     "workspace": INITIAL_WORKSPACE_FIGURE, "intermediate": INITIAL_INTERMEDIATE_FIGURE},
    ALPHA_BOUNDS, BETA_BOUNDS, len(SAMPLES), INITIAL_WORKSPACE_SAMPLE_COUNT,
    {"period": PERIOD_SECONDS, "ramp": RAMP_SECONDS, "center": list(CENTER_DEG),
     "amplitudes": list(AMPLITUDES_DEG), "phases": list(PHASES_RAD),
     "workspace_ranges": WORKSPACE_AXIS_RANGES,
     "intermediate_ranges": intermediate_axis_ranges(INTERMEDIATE_GEOMETRY), "interval_ms": 40},
    initial=INITIAL_READOUTS,
)


@app.server.post("/api/fk")
def forward_endpoint():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Expected a JSON object"), 400
    try:
        angles = np.asarray(data.get("angles"), dtype=float)
        if angles.shape != (3,) or not np.isfinite(angles).all():
            raise ValueError("Expected three finite drum angles")
        result = build_fk_update(angles, bool(data.get("show_frames", True)))
        result["sequence"] = data.get("sequence")
        return jsonify(result)
    except (TypeError, ValueError) as error:
        return jsonify(error=str(error)), 400


@app.callback(
    Output("ik-status", "children"), Output("ik-joints", "children"),
    Output("ik-orientation", "children"), Output("ik-matrix", "children"),
    Output("ik-jacobian", "children"),
    Output("ik-inverse-jacobian", "children"), Output("ik-jacobian-status", "children"),
    Output("ik-last-solution", "data"), Output("ik-render-data", "data"),
    Input("alpha", "value"), Input("beta", "value"), Input("gamma", "value"),
    Input("show-frames", "value"), State("ik-last-solution", "data"),
)
def update_inverse_view(alpha, beta, gamma, frame_values, previous_data):
    solution, status, joints, orientation, matrix, solution_data = _inverse_outputs(
        alpha, beta, gamma, previous_data)
    traces = mechanism_trace_data(solution["frames"], "on" in (frame_values or [])) if solution else []
    jacobians = jacobian_outputs(solution["frames"]) if solution else {
        "jacobian": "No Jacobian (target not verified)",
        "inverse_jacobian": "No inverse Jacobian (target not verified)",
        "status": "No verified pose for velocity mapping.",
    }
    return status, joints, orientation, matrix, jacobians["jacobian"], jacobians["inverse_jacobian"], jacobians["status"], solution_data, {
        "empty": solution is None, "status": status, "traces": traces,
    }


@app.callback(
    Output("workspace-render-data", "data"), Output("workspace-count", "children"),
    Input("gamma-slice", "value"), prevent_initial_call=True,
)
def update_workspace_view(gamma_slice):
    # Only slicing rebuilds static geometry. FK motion never enters this callback.
    figure, count = render_workspace(gamma_slice, None)
    return {"full_figure": figure.to_plotly_json()}, count


app.clientside_callback(
    ClientsideFunction(namespace="kinematics", function_name="control_fk"),
    Output("fk-controller-status", "data"),
    Input("theta1", "value"), Input("theta2", "value"), Input("theta3", "value"),
    Input("fk-animation-button", "n_clicks"), Input("show-frames", "value"),
    State("motion-config", "data"),
)
app.clientside_callback(
    ClientsideFunction(namespace="kinematics", function_name="render_ik"),
    Output("ik-plot-restyle-status", "data"), Input("ik-render-data", "data"),
)
app.clientside_callback(
    ClientsideFunction(namespace="kinematics", function_name="render_workspace"),
    Output("workspace-restyle-status", "data"), Input("workspace-render-data", "data"),
    prevent_initial_call=True,
)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8050, debug=True, dev_tools_ui=False)
