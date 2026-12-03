"""Dashboard adapters for the repository's home-branch kinematics."""

from pathlib import Path
from itertools import product
from functools import lru_cache

import numpy as np
from scipy.spatial.transform import Rotation

from kinematics.home import home_branch_pose
from kinematics.inverse import inverse_candidates
from kinematics.workspace import build_intermediate_surface


ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_FILE = ROOT / "plots" / "home_branch_workspace_samples.csv"
IK_TOLERANCE_DEG = 0.05
WORKSPACE_SLICE_THICKNESS_DEG = 2.5
FRAME_AXIS_LENGTH_MM = 30.0
END_EFFECTOR_AXIS_LENGTH_MM = 42.0
DRUM_INDICATOR_RADIUS_MM = 18.0
FK_CONTINUATION_STEP_DEG = 15.0


def load_workspace_samples():
    """Load the repository's cached home-branch samples without recomputing them."""
    samples = np.atleast_2d(np.loadtxt(WORKSPACE_FILE, delimiter=",", skiprows=1))
    if samples.shape[1] != 9 or not np.isfinite(samples).all():
        raise ValueError(f"Invalid cached workspace sample file: {WORKSPACE_FILE}")
    if np.any(samples[:, :3] < 0.0) or np.any(samples[:, :3] > 30.0):
        raise ValueError("Cached workspace inputs exceed the [0, 30] degree drum limits")
    return samples


def forward_pose(theta1, theta2, theta3):
    """Return one verified home-connected pose for drum inputs in degrees."""
    angles = np.asarray([theta1, theta2, theta3], dtype=float)
    if angles.shape != (3,) or not np.isfinite(angles).all():
        raise ValueError("Drum angles must be three finite values in degrees")
    if np.any(angles < 0.0) or np.any(angles > 30.0):
        raise ValueError("Drum angles must lie in [0, 30] degrees")
    return home_branch_pose(
        *angles, step_degrees=FK_CONTINUATION_STEP_DEG
    )


def euler_xyz_matrix(alpha, beta, gamma):
    """Extrinsic world XYZ degrees: R = Rz(gamma) Ry(beta) Rx(alpha)."""
    angles = np.asarray([alpha, beta, gamma], dtype=float)
    if angles.shape != (3,) or not np.isfinite(angles).all():
        raise ValueError("Target Euler angles must be three finite values in degrees")
    return Rotation.from_euler("xyz", angles, degrees=True).as_matrix()


def rotation_error_deg(target_rotation, achieved_rotation):
    """Geodesic angular distance on SO(3), invariant to Euler angle wrapping."""
    relative = target_rotation.T @ achieved_rotation
    return float(np.rad2deg(Rotation.from_matrix(relative).magnitude()))


def inverse_pose(alpha, beta, gamma, previous_angles=None):
    """Find an active-limited analytic IK candidate verified by home-branch FK."""
    target_angles = np.asarray([alpha, beta, gamma], dtype=float)
    target_rotation = euler_xyz_matrix(*target_angles)
    candidates = inverse_candidates(*target_angles)
    if not candidates:
        return {
            "valid": False,
            "kind": "known_constraint",
            "message": (
                "Unreachable by the repository's per-leg geometry and "
                "0–30° drum limits."
            ),
            "target_angles_deg": target_angles.tolist(),
        }

    previous = None
    if previous_angles is not None:
        previous = np.asarray(previous_angles, dtype=float)
        if previous.shape != (3,) or not np.isfinite(previous).all():
            previous = None

    valid = []
    numerical_failures = []
    for candidate in candidates:
        try:
            pose = forward_pose(*candidate)
        except (RuntimeError, ValueError, np.linalg.LinAlgError) as error:
            numerical_failures.append(str(error))
            continue
        achieved_rotation = pose["frames"]["g_hip"].rotation
        error_deg = rotation_error_deg(target_rotation, achieved_rotation)
        if error_deg <= IK_TOLERANCE_DEG:
            distance = (
                float(np.linalg.norm(candidate - previous))
                if previous is not None
                else float(np.linalg.norm(candidate))
            )
            valid.append((distance, candidate, pose, error_deg))

    if not valid:
        message = (
            "Analytical IK found drum-limited candidates, but none reproduced "
            "the target on the verified home-connected closure branch."
        )
        if numerical_failures:
            message += " Numerical detail: " + numerical_failures[0]
        return {
            "valid": False,
            "kind": "verification_failure",
            "message": message,
            "target_angles_deg": target_angles.tolist(),
        }

    _, angles, pose, error_deg = min(valid, key=lambda item: item[0])
    return {
        "valid": True,
        "kind": "verified",
        "message": "Verified home-connected solution; target and achieved rotations compared on SO(3).",
        "angles_deg": angles.tolist(),
        "passive_angles_deg": pose["passive_angles_deg"].tolist(),
        "target_angles_deg": target_angles.tolist(),
        "achieved_angles_deg": pose["euler_xyz_deg"].tolist(),
        "orientation_error_deg": error_deg,
        "max_attachment_error_mm": float(pose["max_attachment_error_mm"]),
        "frames": pose["frames"],
        "transform": pose["frames"]["g_hip"].matrix.tolist(),
    }


def _frame_origins(frames):
    keys = [
        "g_S",
        "g_top_drum", "g_top_joint",
        "g_middle_drum", "g_middle_joint",
        "g_bottom_drum", "g_bottom_joint",
        "g_h1", "g_h2", "g_h3", "g_hip",
    ]
    return [(key, frames[key]) for key in keys if frames.get(key) is not None]


def build_workspace_surface(samples):
    """Triangulate the mapped input-cube boundary and retain its 12 edge curves."""
    samples = np.asarray(samples, dtype=float)
    sample_count = len(samples)
    grid_size = round(sample_count ** (1.0 / 3.0))
    if grid_size < 2 or grid_size ** 3 != sample_count:
        raise ValueError("Workspace samples must form a cubic input grid")
    expected_inputs = np.asarray(
        list(product(np.linspace(0.0, 30.0, grid_size), repeat=3))
    )
    if samples.shape[1] != 9 or not np.allclose(
        samples[:, :3], expected_inputs, atol=1e-9, rtol=0
    ):
        raise ValueError("Workspace samples do not match the repository input-cube grid")

    indices = np.arange(sample_count).reshape((grid_size,) * 3)
    triangles = []
    for dimension in range(3):
        for side in (0, grid_size - 1):
            face = np.take(indices, side, axis=dimension)
            for row in range(grid_size - 1):
                for column in range(grid_size - 1):
                    triangles.extend((
                        (face[row, column], face[row + 1, column],
                         face[row + 1, column + 1]),
                        (face[row, column], face[row + 1, column + 1],
                         face[row, column + 1]),
                    ))

    edge_indices = []
    for dimension in range(3):
        other_dimensions = [axis for axis in range(3) if axis != dimension]
        for sides in product((0, grid_size - 1), repeat=2):
            selector = [slice(None)] * 3
            for axis, side in zip(other_dimensions, sides):
                selector[axis] = side
            edge_indices.append(indices[tuple(selector)])

    return {
        "orientations": samples[:, 6:9],
        "triangles": np.asarray(triangles, dtype=int),
        "edge_indices": edge_indices,
    }


def _workspace_slice_curves(orientations, triangles, gamma_deg):
    """Intersect the sampled closed boundary with γ=constant and join segments."""
    epsilon = 1e-9
    edges = ((0, 1), (1, 2), (2, 0))
    unique_segments = set()
    coordinates = {}
    adjacency = {}

    def point_key(point):
        key = tuple(np.round(point[:2], 8))
        coordinates.setdefault(key, np.asarray([point[0], point[1], gamma_deg]))
        return key

    for triangle in triangles:
        vertices = orientations[triangle]
        distances = vertices[:, 2] - gamma_deg
        if np.all(np.abs(distances) <= epsilon):
            intersections = vertices
        else:
            intersections = []
            for first, second in edges:
                first_distance, second_distance = distances[first], distances[second]
                if abs(first_distance) <= epsilon and abs(second_distance) <= epsilon:
                    intersections.extend((vertices[first], vertices[second]))
                elif abs(first_distance) <= epsilon:
                    intersections.append(vertices[first])
                elif abs(second_distance) <= epsilon:
                    intersections.append(vertices[second])
                elif first_distance * second_distance < 0:
                    fraction = first_distance / (first_distance - second_distance)
                    intersections.append(
                        vertices[first] + fraction * (vertices[second] - vertices[first])
                    )

        distinct = {}
        for point in intersections:
            distinct[point_key(point)] = point
        keys = list(distinct)
        pairs = (
            [(keys[0], keys[1]), (keys[1], keys[2]), (keys[2], keys[0])]
            if len(keys) == 3 and np.all(np.abs(distances) <= epsilon)
            else [(keys[0], keys[1])]
            if len(keys) == 2
            else []
        )
        for first, second in pairs:
            if first == second:
                continue
            segment = tuple(sorted((first, second)))
            if segment not in unique_segments:
                unique_segments.add(segment)
                adjacency.setdefault(first, set()).add(second)
                adjacency.setdefault(second, set()).add(first)

    unused = set(unique_segments)
    curves = []
    while unused:
        first, second = next(iter(unused))
        unused.remove((first, second))
        path = [first, second]
        previous, current = first, second
        while current != path[0]:
            candidates = [
                candidate for candidate in adjacency[current]
                if tuple(sorted((current, candidate))) in unused
                and candidate != previous
            ]
            if not candidates:
                break
            following = candidates[0]
            unused.remove(tuple(sorted((current, following))))
            path.append(following)
            previous, current = current, following
            if len(path) > len(unique_segments) + 1:
                break
        if len(path) >= 3:
            points = np.asarray([coordinates[key] for key in path])
            curves.append(points)
    return curves


@lru_cache(maxsize=1)
def _drum_unit_circle():
    phase = np.linspace(0.0, 2.0 * np.pi, 49)
    return np.column_stack((np.cos(phase), np.sin(phase)))


def drum_indicator_geometry(frames):
    """Return drum rings and clock hands in world millimetres.

    calculate_frames already premultiplies each drum's home transform by
    Rz(theta). Its local +x therefore includes the physical zero and sign:
    use it directly for the hand, without applying theta a second time.
    The ring basis depends only on the axis, keeping its polygon stationary
    as the hand rotates about the model's fixed world +z drum axes.
    """
    result = []
    for level in ("top", "middle", "bottom"):
        drum = frames[f"g_{level}_drum"]
        center, axis = drum.translation, drum.rotation[:, 2]
        reference = np.array([1.0, 0.0, 0.0])
        if abs(np.dot(reference, axis)) > 0.99:
            reference = np.array([0.0, 1.0, 0.0])
        first = reference - axis * np.dot(reference, axis)
        first /= np.linalg.norm(first)
        second = np.cross(axis, first)
        ring = center + DRUM_INDICATOR_RADIUS_MM * (
            _drum_unit_circle() @ np.vstack((first, second))
        )
        hand = np.array([center, center + DRUM_INDICATOR_RADIUS_MM * drum.rotation[:, 0]])
        result.append({"level": level, "ring": ring, "hand": hand})
    return result


def _mechanism_trace_data(frames, show_frames=True):
    bounds = []
    axis_colors = {"x": "#ef4444", "y": "#22c55e", "z": "#3b82f6"}
    axis_lines = {
        axis_name: {"x": [], "y": [], "z": [], "hovertext": []}
        for axis_name in axis_colors
    }
    hip_axis_lines = {
        axis_name: {"x": [], "y": [], "z": [], "hovertext": []}
        for axis_name in axis_colors
    }
    joint_origins = {"x": [], "y": [], "z": [], "text": []}
    for name, pose in _frame_origins(frames):
        origin = pose.translation
        bounds.append(origin)
        is_hip = name == "g_hip"
        length = END_EFFECTOR_AXIS_LENGTH_MM if is_hip else FRAME_AXIS_LENGTH_MM
        frame_label = {
            "g_S": "S (world)",
            "g_top_drum": "top drum",
            "g_top_joint": "top joint",
            "g_middle_drum": "middle drum",
            "g_middle_joint": "middle joint",
            "g_bottom_drum": "bottom drum",
            "g_bottom_joint": "bottom joint",
            "g_h1": "h1 (top)",
            "g_h2": "h2 (middle)",
            "g_h3": "h3 (bottom)",
            "g_hip": "hip / end-effector",
        }[name]
        for axis_index, (axis_name, color) in enumerate(
            axis_colors.items()
        ):
            endpoint = origin + pose.rotation[:, axis_index] * length
            bounds.append(endpoint)
            if show_frames:
                line_data = hip_axis_lines if is_hip else axis_lines
                for coordinate, coordinate_index in zip(
                    ("x", "y", "z"), range(3)
                ):
                    line_data[axis_name][coordinate].extend([
                        float(origin[coordinate_index]),
                        float(endpoint[coordinate_index]),
                        None,
                    ])
                line_data[axis_name]["hovertext"].extend(
                    [f"{frame_label} local {axis_name}"] * 2 + [None]
                )
        if show_frames and not is_hip:
            for coordinate, value in zip(("x", "y", "z"), origin):
                joint_origins[coordinate].append(float(value))
            joint_origins["text"].append(frame_label)

    traces = []
    if show_frames:
        for axis_name, color in axis_colors.items():
            lines = axis_lines[axis_name]
            traces.append(dict(
                x=lines["x"], y=lines["y"], z=lines["z"],
                mode="lines",
                line=dict(color=color, width=5),
                name=f"Local {axis_name} axes",
                legendgroup=f"axis-{axis_name}",
                hovertext=lines["hovertext"],
                hovertemplate="%{hovertext}<extra></extra>",
            ))
            hip_lines = hip_axis_lines[axis_name]
            traces.append(dict(
                x=hip_lines["x"], y=hip_lines["y"], z=hip_lines["z"],
                mode="lines",
                line=dict(color=color, width=7),
                name=f"hip / end-effector local {axis_name}",
                legendgroup=f"hip-axis-{axis_name}",
                hovertext=hip_lines["hovertext"],
                hovertemplate="%{hovertext}<extra></extra>",
            ))
        traces.append(dict(
            x=joint_origins["x"],
            y=joint_origins["y"],
            z=joint_origins["z"],
            mode="markers+text",
            text=joint_origins["text"],
            textposition="top center",
            marker=dict(size=8, color="#e2e8f0", symbol="circle"),
            name="Joint frame origins",
            hovertemplate="%{text}<br>origin: (%{x:.2f}, %{y:.2f}, %{z:.2f}) mm<extra></extra>",
        ))
        hip_origin = frames["g_hip"].translation
        traces.append(dict(
            x=[float(hip_origin[0])],
            y=[float(hip_origin[1])],
            z=[float(hip_origin[2])],
            mode="markers+text",
            text=["hip / end-effector"],
            textposition="top center",
            marker=dict(size=10, color="#fb7185", symbol="diamond"),
            name="hip / end-effector",
            hovertemplate="%{text}<br>origin: (%{x:.2f}, %{y:.2f}, %{z:.2f}) mm<extra></extra>",
        ))

    for level, index in (("top", 1), ("middle", 2), ("bottom", 3)):
        points = np.array([
            frames[f"g_{level}_drum"].translation,
            frames[f"g_{level}_joint"].translation,
            frames[f"g_h{index}"].translation,
        ])
        traces.append(dict(
            x=points[:, 0].tolist(),
            y=points[:, 1].tolist(),
            z=points[:, 2].tolist(),
            mode="lines+markers",
            line=dict(color="#aab7c8", width=5),
            marker=dict(size=3, color="#aab7c8"),
            name=f"{level} link endpoint vectors",
            hovertemplate=f"{level} drum → joint → H endpoint<extra></extra>",
        ))
    triangle = np.array([
        frames["g_h1"].translation, frames["g_h2"].translation,
        frames["g_h3"].translation, frames["g_h1"].translation,
    ])
    traces.append(dict(
        x=triangle[:, 0].tolist(),
        y=triangle[:, 1].tolist(),
        z=triangle[:, 2].tolist(),
        mode="lines",
        line=dict(color="#c4a4e8", width=3, dash="dash"),
        name="H-frame triangle",
        hovertemplate="H-frame attachment triangle<extra></extra>",
    ))
    indicators = drum_indicator_geometry(frames)
    for geometry_key, name, color, width in (
        ("ring", "Drum rotation circles", "#60a5fa", 3),
        ("hand", "Drum rotation radii", "#fbbf24", 7),
    ):
        coordinates = {"x": [], "y": [], "z": [], "hovertext": []}
        for indicator in indicators:
            points = indicator[geometry_key]
            bounds.extend(points)
            for column, coordinate in enumerate(("x", "y", "z")):
                coordinates[coordinate].extend(points[:, column].tolist() + [None])
            coordinates["hovertext"].extend(
                [f"{indicator['level']} drum rotation"] * len(points) + [None]
            )
        traces.append(dict(
            **coordinates, mode="lines", line=dict(color=color, width=width),
            name=name, hovertemplate="%{hovertext}<extra></extra>",
        ))
    return traces, bounds


def mechanism_trace_data(frames, show_frames=True):
    """Return pose trace data without creating Plotly graph objects."""
    traces, _ = _mechanism_trace_data(frames, show_frames)
    return traces


def mechanism_figure(frames, title="Spherical wrist linkage", show_frames=True):
    """Draw the existing drum/joint/H/hip frame chain and endpoint vectors."""
    import plotly.graph_objects as go

    trace_data, bounds = _mechanism_trace_data(frames, show_frames)
    figure = go.Figure()
    for trace in trace_data:
        figure.add_trace(go.Scatter3d(**trace))

    all_points = np.asarray(bounds)
    center = (all_points.max(axis=0) + all_points.min(axis=0)) / 2.0
    half_span = max(float(np.ptp(all_points, axis=0).max()) * 0.58, 35.0)
    bounds = [[float(value - half_span), float(value + half_span)] for value in center]
    axis_style = dict(
        showbackground=True,
        backgroundcolor="#111a27",
        gridcolor="#344256",
        zerolinecolor="#64748b",
        linecolor="#64748b",
        color="#dbe4ef",
    )
    figure.update_layout(
        title=title,
        template="plotly_dark",
        paper_bgcolor="#0b1018",
        plot_bgcolor="#0b1018",
        font=dict(color="#e5edf7"),
        margin=dict(l=0, r=0, t=45, b=0),
        legend=dict(
            orientation="h", y=-0.08,
            font=dict(color="#dbe4ef"),
            bgcolor="rgba(17, 26, 39, 0.75)",
        ),
        uirevision="spherical-wrist-camera",
        scene=dict(
            dragmode="orbit",
            bgcolor="#0b1018",
            xaxis=dict(axis_style, title="World X (mm)", range=bounds[0]),
            yaxis=dict(axis_style, title="World Y (mm)", range=bounds[1]),
            zaxis=dict(axis_style, title="World Z (mm)", range=bounds[2]),
            aspectmode="cube",
            uirevision="spherical-wrist-camera",
            camera=dict(eye=dict(x=1.6, y=1.6, z=1.1)),
        ),
    )
    return figure


def empty_mechanism_figure(message, title="No verified pose to display"):
    import plotly.graph_objects as go

    figure = go.Figure()
    figure.add_annotation(
        text=message, x=0.5, y=0.5, xref="paper", yref="paper",
        showarrow=False, align="center", font=dict(size=15, color="#fda4af"),
    )
    figure.update_layout(
        title=title,
        template="plotly_dark",
        paper_bgcolor="#0b1018",
        plot_bgcolor="#0b1018",
        font=dict(color="#e5edf7"),
        uirevision="spherical-wrist-camera",
        scene=dict(aspectmode="cube", bgcolor="#0b1018", dragmode="orbit"),
    )
    return figure


def workspace_axis_ranges(geometry):
    orientations = np.asarray(geometry["orientations"], dtype=float)
    padding = np.ptp(orientations, axis=0) * 0.03125
    lower = orientations.min(axis=0) - padding
    upper = orientations.max(axis=0) + padding
    return tuple(
        (float(lower[index]), float(upper[index]))
        for index in range(3)
    )


def intermediate_axis_ranges(geometry):
    """Fixed, rounded degree limits keep the passive-space camera and guides stable."""
    passive = geometry["passive_angles"]
    padding = np.maximum(np.ptp(passive, axis=0) * 0.04, 1.0)
    lower = np.floor((passive.min(axis=0) - padding) / 5.0) * 5.0
    upper = np.ceil((passive.max(axis=0) + padding) / 5.0) * 5.0
    return tuple((float(lo), float(hi)) for lo, hi in zip(lower, upper))


def intermediate_figure(geometry, current_passive=None):
    """Green home-branch surface and exact FK marker in theta4/5/6 order.

    Build once; animation restyles only the final three guides and marker.
    """
    import plotly.graph_objects as go

    passive = geometry["passive_angles"]
    triangles = geometry["triangles"]
    current = (
        np.asarray(current_passive, dtype=float)
        if current_passive is not None else np.full(3, np.nan)
    )
    if current.shape != (3,):
        raise ValueError("Expected theta4, theta5, theta6 in degrees")
    marker = current.tolist() if np.isfinite(current).all() else [None] * 3
    figure = go.Figure([
        go.Mesh3d(
            x=passive[:, 0], y=passive[:, 1], z=passive[:, 2],
            i=triangles[:, 0], j=triangles[:, 1], k=triangles[:, 2],
            color="#22a884", opacity=0.64, flatshading=False,
            lighting=dict(ambient=0.72, diffuse=0.55, specular=0.18, roughness=0.75),
            lightposition=dict(x=100, y=100, z=150),
            name="Sampled intermediate joint surface", showscale=False,
            hovertemplate="θ₄=%{x:.3f}°, θ₅=%{y:.3f}°, θ₆=%{z:.3f}°<extra>Sampled surface</extra>",
        ),
    ])
    # Only singly incident triangle edges belong to the actual sampled boundary.
    # Outlining those edges avoids a fictitious convex hull in passive space.
    edges = np.sort(np.concatenate((triangles[:, [0, 1]], triangles[:, [1, 2]],
                                    triangles[:, [2, 0]])), axis=1)
    edges, counts = np.unique(edges, axis=0, return_counts=True)
    coordinates = {axis: [] for axis in "xyz"}
    for edge in edges[counts == 1]:
        for index, axis in enumerate("xyz"):
            coordinates[axis].extend([float(passive[edge[0], index]),
                                      float(passive[edge[1], index]), None])
    figure.add_trace(go.Scatter3d(
        **coordinates, mode="lines", line=dict(color="#a7f3d0", width=5),
        name="Sampled surface boundary", hoverinfo="skip"))
    ranges = intermediate_axis_ranges(geometry)
    lower, upper = np.array(ranges).T
    for index, symbol in enumerate(("θ₄", "θ₅", "θ₆")):
        coordinates = {axis: [marker[j], marker[j]] for j, axis in enumerate("xyz")}
        coordinates["xyz"[index]] = list(ranges[index]) if marker[0] is not None else [None, None]
        figure.add_trace(go.Scatter3d(
            **coordinates, mode="lines", line=dict(color="#ef4444", width=4),
            name=f"Current FK {symbol} guide", showlegend=False, hoverinfo="skip"))
    figure.add_trace(go.Scatter3d(
        x=[marker[0]], y=[marker[1]], z=[marker[2]], mode="markers",
        marker=dict(size=10, color="#ef4444", symbol="diamond",
                    line=dict(color="#ffffff", width=2)),
        name="Current FK intermediate angles",
        hovertemplate="Current FK<br>θ₄=%{x:.4f}°, θ₅=%{y:.4f}°, θ₆=%{z:.4f}°<extra></extra>",
    ))
    axis_style = dict(showbackground=True, backgroundcolor="#111a27",
                      gridcolor="#344256", zerolinecolor="#64748b",
                      linecolor="#64748b", color="#dbe4ef", dtick=10)
    figure.update_layout(
        title="Intermediate joint space · home-connected branch",
        template="plotly_dark", paper_bgcolor="#0b1018", plot_bgcolor="#0b1018",
        font=dict(color="#e5edf7"), margin=dict(l=0, r=0, t=45, b=0),
        legend=dict(orientation="h", y=-0.08, font=dict(color="#dbe4ef"),
                    bgcolor="rgba(17, 26, 39, 0.75)"),
        uirevision="intermediate-workspace-camera",
        scene=dict(
            dragmode="orbit",
            bgcolor="#0b1018", aspectmode="data",
            uirevision="intermediate-workspace-camera",
            xaxis=dict(axis_style, title="θ₄ (degrees; top joint)", range=[lower[0], upper[0]]),
            yaxis=dict(axis_style, title="θ₅ (degrees; middle joint)", range=[lower[1], upper[1]]),
            zaxis=dict(axis_style, title="θ₆ (degrees; bottom joint)", range=[lower[2], upper[2]]),
            camera=dict(eye=dict(x=1.6, y=1.6, z=1.1)),
        ),
    )
    return figure


def workspace_figure(geometry, gamma_slice_deg, current_angles_deg):
    """Show the sampled solid boundary, γ-slice contours, and current FK pose."""
    import plotly.graph_objects as go

    orientations = geometry["orientations"]
    triangles = geometry["triangles"]
    half_width = WORKSPACE_SLICE_THICKNESS_DEG / 2.0
    figure = go.Figure()
    figure.add_trace(go.Mesh3d(
        x=orientations[:, 0],
        y=orientations[:, 1],
        z=orientations[:, 2],
        i=triangles[:, 0],
        j=triangles[:, 1],
        k=triangles[:, 2],
        color="#9b75d5",
        opacity=0.48,
        flatshading=False,
        lighting=dict(ambient=0.72, diffuse=0.55, specular=0.18, roughness=0.75),
        lightposition=dict(x=100, y=100, z=150),
        hoverinfo="skip",
        name="Sampled reachable boundary",
        showscale=False,
    ))
    edge_x, edge_y, edge_z = [], [], []
    for edge in geometry["edge_indices"]:
        points = orientations[edge]
        edge_x.extend(points[:, 0].tolist() + [None])
        edge_y.extend(points[:, 1].tolist() + [None])
        edge_z.extend(points[:, 2].tolist() + [None])
    figure.add_trace(go.Scatter3d(
        x=edge_x, y=edge_y, z=edge_z,
        mode="lines",
        line=dict(color="#d6b8ff", width=5),
        name="Mapped actuator-cube boundary curves",
        hoverinfo="skip",
    ))
    lower_gamma = max(0.0, gamma_slice_deg - half_width)
    upper_gamma = min(30.0, gamma_slice_deg + half_width)
    for gamma_value, color, dash, width, label in (
        (lower_gamma, "#d6b8ff", "dash", 3, "Lower γ slice boundary"),
        (gamma_slice_deg, "#f0d7ff", "solid", 5, "Selected γ slice"),
        (upper_gamma, "#d6b8ff", "dash", 3, "Upper γ slice boundary"),
    ):
        curves = _workspace_slice_curves(orientations, triangles, gamma_value)
        if curves:
            x_values, y_values, z_values = [], [], []
            for curve in curves:
                x_values.extend(curve[:, 0].tolist() + [None])
                y_values.extend(curve[:, 1].tolist() + [None])
                z_values.extend(curve[:, 2].tolist() + [None])
            figure.add_trace(go.Scatter3d(
                x=x_values, y=y_values, z=z_values,
                mode="lines",
                line=dict(color=color, width=width, dash=dash),
                name=label,
                hoverinfo="skip",
            ))
    in_slice = np.abs(orientations[:, 2] - gamma_slice_deg) <= half_width
    sample_count = int(np.count_nonzero(in_slice))
    current = (
        np.asarray(current_angles_deg, dtype=float)
        if current_angles_deg is not None
        else (None, None, None)
    )
    guide_specs = (
        (
            "Current FK α guide",
            [0.0, current[0]],
            [current[1], current[1]],
            [current[2], current[2]],
        ),
        (
            "Current FK β guide",
            [current[0], current[0]],
            [0.0, current[1]],
            [current[2], current[2]],
        ),
        (
            "Current FK γ guide",
            [current[0], current[0]],
            [current[1], current[1]],
            [0.0, current[2]],
        ),
    ) if current_angles_deg is not None else (
        ("Current FK α guide", [None, None], [None, None], [None, None]),
        ("Current FK β guide", [None, None], [None, None], [None, None]),
        ("Current FK γ guide", [None, None], [None, None], [None, None]),
    )
    for name, x_values, y_values, z_values in guide_specs:
        figure.add_trace(go.Scatter3d(
            x=x_values,
            y=y_values,
            z=z_values,
            mode="lines",
            line=dict(color="#ef4444", width=4),
            name=name,
            showlegend=False,
            hovertemplate=(
                "Current FK orientation guide<br>"
                "α=%{x:.3f}°, β=%{y:.3f}°, γ=%{z:.3f}°<extra></extra>"
            ),
        ))
    figure.add_trace(go.Scatter3d(
        x=[current[0]], y=[current[1]], z=[current[2]],
        mode="markers",
        marker=dict(size=9, color="#fb7185", symbol="diamond",
                    line=dict(color="#ffffff", width=1)),
        name="Current achieved FK orientation",
        hovertemplate="Current FK<br>α=%{x:.3f}°, β=%{y:.3f}°, γ=%{z:.3f}°<extra></extra>",
    ))
    axis_style = dict(
        showbackground=True,
        backgroundcolor="#111a27",
        gridcolor="#344256",
        zerolinecolor="#64748b",
        linecolor="#64748b",
        color="#dbe4ef",
    )
    alpha_range, beta_range, gamma_range = workspace_axis_ranges(geometry)
    figure.update_layout(
        title=f"Sampled orientation workspace · γ slice {gamma_slice_deg:.2f}° ± {half_width:.2f}°",
        template="plotly_dark",
        paper_bgcolor="#0b1018",
        plot_bgcolor="#0b1018",
        font=dict(color="#e5edf7"),
        margin=dict(l=0, r=0, t=45, b=0),
        legend=dict(
            orientation="h", y=-0.08,
            font=dict(color="#dbe4ef"),
            bgcolor="rgba(17, 26, 39, 0.75)",
        ),
        uirevision="orientation-workspace-camera",
        scene=dict(
            dragmode="orbit",
            bgcolor="#0b1018",
            xaxis=dict(
                axis_style, title="α (degrees; extrinsic world X)",
                range=alpha_range,
            ),
            yaxis=dict(
                axis_style, title="β (degrees; extrinsic world Y)",
                range=beta_range,
            ),
            zaxis=dict(
                axis_style, title="γ (degrees; extrinsic world Z)",
                range=gamma_range,
            ),
            aspectmode="data",
        ),
    )
    return figure, sample_count
