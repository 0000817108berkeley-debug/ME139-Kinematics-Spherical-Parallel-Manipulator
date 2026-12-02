import unittest

import numpy as np
from scipy.spatial.transform import Rotation

import forward_kinematics as original_fk
from home_branch_kinematics import home_branch_pose
from dashboard.app import (
    ANIMATION_RAMP_TICKS,
    ANIMATION_TICKS_PER_CYCLE,
    forward_animation_angles,
    inverse_animation_angles,
    inverse_animation_ramp,
    render_forward,
    render_inverse,
    render_workspace,
    toggle_animation,
    transfer_forward_pose,
)
from dashboard.model import (
    END_EFFECTOR_AXIS_LENGTH_MM,
    FRAME_AXIS_LENGTH_MM,
    IK_TOLERANCE_DEG,
    forward_pose,
    inverse_pose,
    load_workspace_samples,
    mechanism_figure,
    mechanism_trace_data,
    rotation_error_deg,
)


class DashboardKinematicsTests(unittest.TestCase):
    def test_dashboard_frames_match_original_fk(self):
        cases = [
            (0.0, 0.0, 0.0),
            (10.0, 15.0, 20.0),
            (30.0, 30.0, 30.0),
            (0.1, 29.9, 15.2),
            (29.9, 0.1, 17.0),
        ]
        frame_names = [
            "g_top_drum", "g_top_joint", "g_h1",
            "g_middle_drum", "g_middle_joint", "g_h2",
            "g_bottom_drum", "g_bottom_joint", "g_h3", "g_hip",
        ]
        for angles in cases:
            with self.subTest(angles=angles):
                pose = forward_pose(*angles)
                frames = original_fk.calculate_frames(
                    *angles, *pose["passive_angles_deg"]
                )
                for name in frame_names:
                    np.testing.assert_allclose(
                        pose["frames"][name].matrix,
                        frames[name].matrix,
                        atol=1e-7,
                        rtol=0,
                        err_msg=f"{name} differs at {angles}",
                    )

    def test_fast_dashboard_fk_matches_fine_home_branch_continuation(self):
        rng = np.random.default_rng(139)
        cases = [
            (0.0, 0.0, 0.0),
            (30.0, 30.0, 30.0),
            (0.0, 30.0, 0.0),
            (30.0, 0.0, 30.0),
            (0.0, 0.0, 30.0),
            (30.0, 0.0, 0.0),
            (0.0, 30.0, 30.0),
            (30.0, 30.0, 0.0),
        ]
        cases.extend(tuple(map(float, q)) for q in rng.uniform(0, 30, (12, 3)))
        for angles in cases:
            with self.subTest(angles=angles):
                expected = home_branch_pose(*angles, step_degrees=2.0)
                actual = forward_pose(*angles)
                np.testing.assert_allclose(
                    actual["passive_angles_deg"],
                    expected["passive_angles_deg"],
                    atol=1e-8,
                    rtol=0,
                )
                for name, reference_frame in expected["frames"].items():
                    if reference_frame is not None:
                        np.testing.assert_allclose(
                            actual["frames"][name].matrix,
                            reference_frame.matrix,
                            atol=1e-8,
                            rtol=0,
                            err_msg=f"{name} differs at {angles}",
                        )

    def test_compact_plot_traces_preserve_frame_axis_geometry(self):
        pose = forward_pose(10.0, 15.0, 20.0)
        figure = mechanism_figure(pose["frames"])
        self.assertEqual(len(figure.data), 12)

        def contains_point(trace, point):
            return any(
                all(
                    actual is not None and np.isclose(actual, expected)
                    for actual, expected in zip(position, point)
                )
                for position in zip(trace.x, trace.y, trace.z)
            )

        middle = pose["frames"]["g_middle_joint"]
        middle_origin = middle.translation
        middle_endpoint = middle_origin + (
            middle.rotation[:, 0] * FRAME_AXIS_LENGTH_MM
        )
        x_axes = next(trace for trace in figure.data if trace.name == "Local x axes")
        self.assertIn("middle joint local x", x_axes.hovertext)
        self.assertTrue(contains_point(x_axes, middle_origin))
        self.assertTrue(contains_point(x_axes, middle_endpoint))

        hip = pose["frames"]["g_hip"]
        hip_endpoint = hip.translation + (
            hip.rotation[:, 0] * END_EFFECTOR_AXIS_LENGTH_MM
        )
        hip_x_axis = next(
            trace for trace in figure.data
            if trace.name == "hip / end-effector local x"
        )
        self.assertTrue(contains_point(hip_x_axis, hip.translation))
        self.assertTrue(contains_point(hip_x_axis, hip_endpoint))

    def test_fast_trace_data_matches_rendered_mechanism(self):
        pose = forward_pose(10.0, 15.0, 20.0)
        for show_frames in (True, False):
            with self.subTest(show_frames=show_frames):
                figure = mechanism_figure(pose["frames"], show_frames=show_frames)
                traces = mechanism_trace_data(
                    pose["frames"], show_frames=show_frames
                )
                self.assertEqual(len(traces), len(figure.data))
                for data, trace in zip(traces, figure.data):
                    for coordinate in ("x", "y", "z"):
                        np.testing.assert_array_equal(
                            data[coordinate], getattr(trace, coordinate)
                        )

    def test_inverse_candidates_are_verified_by_fk(self):
        cases = [
            (0, 0, 0), (0, 0, 30), (30, 30, 30),
            (0, 30, 0), (30, 0, 30), (10, 15, 20),
            (0.1, 29.9, 15.2), (29.9, 0.1, 17),
        ]
        for angles in cases:
            with self.subTest(angles=angles):
                pose = forward_pose(*angles)
                result = inverse_pose(*pose["euler_xyz_deg"], previous_angles=angles)
                self.assertTrue(result["valid"], result["message"])
                self.assertLessEqual(result["orientation_error_deg"], IK_TOLERANCE_DEG)

    def test_wrapped_euler_values_and_singular_unreachable_target(self):
        pose = forward_pose(0, 0, 30)
        angles = pose["euler_xyz_deg"]
        wrapped = inverse_pose(angles[0] + 360, angles[1], angles[2] + 360)
        self.assertTrue(wrapped["valid"], wrapped["message"])
        target = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
        achieved = Rotation.from_euler(
            "xyz", wrapped["achieved_angles_deg"], degrees=True
        ).as_matrix()
        self.assertLess(rotation_error_deg(target, achieved), 1e-8)
        singular = inverse_pose(0, 90, 0)
        self.assertFalse(singular["valid"])
        self.assertEqual(singular["kind"], "known_constraint")

    def test_invalid_target_clears_displayed_ik_outputs(self):
        result = render_inverse(0, 60, 0, ["on"], {"angles_deg": [10, 15, 20]})
        figure, status, joints, orientation, matrix, stored = result
        self.assertEqual(len(figure.data), 0)
        self.assertIn("Unreachable", status)
        self.assertEqual(joints, "No valid solution")
        self.assertEqual(orientation, "No achieved pose")
        self.assertEqual(matrix, "No transform (target not verified)")
        self.assertIsNotNone(stored)
        self.assertEqual(stored.to_plotly_json(), {"_dash_no_update": "_dash_no_update"})

    def test_callbacks_keep_fk_ik_and_workspace_outputs_connected(self):
        fk_result = render_forward(10, 15, 20)
        figure, angles, status, orientation, matrix, pose_data = fk_result
        self.assertIn("θ1 = 10.00°", angles)
        self.assertIn("Closure verified", status)
        self.assertIn("γ =", orientation)
        self.assertIn("243.175000", matrix)
        self.assertEqual(len(figure.data), 12)
        self.assertEqual(figure.layout.uirevision, "spherical-wrist-camera")
        self.assertEqual(
            figure.layout.scene.uirevision, "spherical-wrist-camera"
        )
        self.assertEqual(figure.layout.scene.aspectmode, "cube")
        self.assertEqual(figure.layout.paper_bgcolor, "#0b1018")
        self.assertEqual(figure.layout.scene.bgcolor, "#0b1018")

        transferred = transfer_forward_pose(1, pose_data)
        ik = render_inverse(
            transferred[0], transferred[1], transferred[2], ["on"], None
        )
        self.assertIn("Verified", ik[1])
        self.assertIn("SO(3) orientation error", ik[3])
        self.assertLessEqual(
            float(ik[3].split("=")[-1].strip().rstrip("°")),
            IK_TOLERANCE_DEG,
        )

        workspace, count = render_workspace(15.0, pose_data)
        self.assertIn("cached orientation samples", count)
        self.assertEqual(workspace.data[0].type, "mesh3d")
        self.assertEqual(workspace.data[0].color, "#9b75d5")
        self.assertLess(workspace.data[0].opacity, 1.0)
        self.assertGreater(len(workspace.data[0].i), 0)
        self.assertEqual(workspace.layout.paper_bgcolor, "#0b1018")
        self.assertEqual(workspace.layout.scene.bgcolor, "#0b1018")
        self.assertEqual(workspace.layout.legend.orientation, "h")
        self.assertLess(workspace.layout.legend.y, 0)
        self.assertTrue(any(
            trace.name == "Mapped actuator-cube boundary curves"
            for trace in workspace.data
        ))
        for curve_name in (
            "Lower γ slice boundary",
            "Selected γ slice",
            "Upper γ slice boundary",
        ):
            curve = next(
                trace for trace in workspace.data
                if trace.name == curve_name
            )
            self.assertGreater(len(curve.x), 0)
            self.assertGreaterEqual(curve.line.width, 3)
        marker = next(
            trace for trace in workspace.data
            if trace.name == "Current achieved FK orientation"
        )
        self.assertAlmostEqual(marker.x[0], pose_data["euler_deg"][0])
        self.assertAlmostEqual(marker.y[0], pose_data["euler_deg"][1])
        self.assertAlmostEqual(marker.z[0], pose_data["euler_deg"][2])
        guides = [
            trace for trace in workspace.data
            if trace.name in (
                "Current FK α guide",
                "Current FK β guide",
                "Current FK γ guide",
            )
        ]
        self.assertEqual(len(guides), 3)
        for guide in guides:
            self.assertEqual(guide.line.color, "#ef4444")
            self.assertEqual((guide.x[-1], guide.y[-1], guide.z[-1]), (
                marker.x[0], marker.y[0], marker.z[0]
            ))

        no_frames = mechanism_figure(
            forward_pose(10, 15, 20)["frames"], show_frames=False
        )
        self.assertEqual(len(no_frames.data), 4)
        self.assertTrue(all("local " not in trace.name for trace in no_frames.data))

    def test_animation_paths_and_play_pause_controls(self):
        start_angles = (10.0, 15.0, 20.0)
        fk_start = forward_animation_angles(0, start_angles)
        self.assertEqual(fk_start, start_angles)
        self.assertEqual(
            forward_animation_angles(
                ANIMATION_RAMP_TICKS + ANIMATION_TICKS_PER_CYCLE,
                start_angles,
            ),
            forward_animation_angles(ANIMATION_RAMP_TICKS, start_angles),
        )
        self.assertNotEqual(
            forward_animation_angles(60, start_angles),
            forward_animation_angles(0, start_angles),
        )
        for values in (
            fk_start,
            forward_animation_angles(60, start_angles),
            forward_animation_angles(179, start_angles),
        ):
            self.assertTrue(all(0 <= angle <= 30 for angle in values))
        sub_degree_fk = forward_animation_angles(ANIMATION_RAMP_TICKS + 1)
        self.assertTrue(any(
            abs(angle * 10 - round(angle * 10)) > 1e-6
            for angle in sub_degree_fk
        ))
        self.assertLessEqual(
            max(abs(b - a) for a, b in zip(
                forward_animation_angles(ANIMATION_RAMP_TICKS + 90),
                forward_animation_angles(ANIMATION_RAMP_TICKS + 91),
            )),
            0.6,
        )

        initial_pose = forward_pose(*start_angles)
        np.testing.assert_allclose(
            inverse_animation_angles(0, start_angles),
            initial_pose["euler_xyz_deg"],
        )
        ramp = inverse_animation_ramp(start_angles)
        self.assertEqual(len(ramp), ANIMATION_RAMP_TICKS)
        for tick, target in enumerate(ramp):
            np.testing.assert_allclose(
                target, inverse_animation_angles(tick, start_angles)
            )
        ramp_pose = inverse_animation_angles(ANIMATION_RAMP_TICKS // 2, start_angles)
        ramp_solution = inverse_pose(*ramp_pose)
        self.assertTrue(ramp_solution["valid"], ramp_solution["message"])
        self.assertEqual(
            inverse_animation_angles(ANIMATION_RAMP_TICKS, start_angles),
            (0.0, 0.0, 0.0),
        )
        self.assertEqual(
            inverse_animation_angles(
                ANIMATION_RAMP_TICKS + ANIMATION_TICKS_PER_CYCLE // 2,
                start_angles,
            ),
            (0.0, 0.0, 30.0),
        )
        self.assertEqual(
            inverse_animation_angles(
                ANIMATION_RAMP_TICKS + ANIMATION_TICKS_PER_CYCLE,
                start_angles,
            ),
            (0.0, 0.0, 0.0),
        )
        sub_degree_ik = inverse_animation_angles(ANIMATION_RAMP_TICKS + 1)[2]
        self.assertAlmostEqual(sub_degree_ik, 30 / (ANIMATION_TICKS_PER_CYCLE / 2))
        self.assertLessEqual(
            abs(inverse_animation_angles(90)[2] - inverse_animation_angles(91)[2]),
            0.3,
        )
        self.assertEqual(toggle_animation(1, True, "FK"), (False, "Pause FK"))
        self.assertEqual(toggle_animation(2, False, "FK"), (True, "Animate FK"))

    def test_synchronized_fk_animation_path_closes(self):
        start_angles = (10.0, 15.0, 20.0)
        ticks = list(range(ANIMATION_RAMP_TICKS + 1))
        ticks.extend(range(
            ANIMATION_RAMP_TICKS,
            ANIMATION_RAMP_TICKS + ANIMATION_TICKS_PER_CYCLE + 1,
            6,
        ))
        for tick in ticks:
            angles = forward_animation_angles(tick, start_angles)
            with self.subTest(tick=tick):
                self.assertTrue(all(0 <= angle <= 30 for angle in angles))
                if tick >= ANIMATION_RAMP_TICKS:
                    np.testing.assert_allclose(angles, [angles[0]] * 3, atol=1e-12)
                pose = forward_pose(*angles)
                self.assertLessEqual(pose["max_attachment_error_mm"], 1e-5)

    def test_fk_failure_clears_pose_and_workspace_marker(self):
        figure, _, status, orientation, matrix, pose_data = render_forward(31, 0, 0)
        self.assertEqual(len(figure.data), 0)
        self.assertIn("must lie in [0, 30]", status)
        self.assertEqual(orientation, "No achieved orientation")
        self.assertEqual(matrix, "No transform (pose not verified)")
        self.assertIsNone(pose_data)
        workspace, _ = render_workspace(15.0, pose_data)
        marker = next(
            trace for trace in workspace.data
            if trace.name == "Current achieved FK orientation"
        )
        self.assertIsNone(marker.x[0])

    def test_workspace_slice_is_cached_and_nonempty_at_home(self):
        samples = load_workspace_samples()
        figure, count = render_workspace(0.0, {"euler_deg": [0.0, 0.0, 0.0]})
        self.assertGreater(int(count.split()[0].replace(",", "")), 0)
        self.assertGreater(len(figure.data[1].x), 0)
        self.assertEqual(samples.shape, (2197, 9))


if __name__ == "__main__":
    unittest.main()
