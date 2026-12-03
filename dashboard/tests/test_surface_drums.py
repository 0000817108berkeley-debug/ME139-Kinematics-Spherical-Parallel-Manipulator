"""Model-level checks for the passive surface and physical drum indicators."""

import unittest

import numpy as np
from scipy.spatial import Delaunay

import kinematics.forward as fk
from dashboard.model import (
    DRUM_INDICATOR_RADIUS_MM,
    build_intermediate_surface,
    drum_indicator_geometry,
    forward_pose,
    intermediate_figure,
    intermediate_axis_ranges,
    load_workspace_samples,
    mechanism_trace_data,
)
from kinematics.workspace import interpolate_intermediate_surface


class IntermediateSurfaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.samples = load_workspace_samples()
        cls.geometry = build_intermediate_surface(cls.samples)

    def test_mesh_matches_original_green_surface_generator(self):
        differences = np.round(self.samples[:, 1:3] - self.samples[:, [0]], 10)
        unique, indices = np.unique(differences, axis=0, return_index=True)
        expected = self.samples[indices, 3:6][Delaunay(unique).simplices]
        actual = self.geometry["passive_angles"][self.geometry["triangles"]]
        np.testing.assert_array_equal(actual, expected)

    def test_marker_uses_exact_solved_passive_angles_without_projection(self):
        for angles in ((0, 0, 0), (10.1, 15.2, 20.3), (0, 30, 30), (30, 0, 0)):
            with self.subTest(angles=angles):
                pose = forward_pose(*angles)
                figure = intermediate_figure(self.geometry, pose["passive_angles_deg"])
                marker = figure.data[-1]
                np.testing.assert_array_equal(
                    [marker.x[0], marker.y[0], marker.z[0]], pose["passive_angles_deg"]
                )
                self.assertEqual(figure.layout.uirevision, "intermediate-workspace-camera")
                self.assertEqual(figure.data[0].color, "#22a884")
        empty = intermediate_figure(self.geometry, None)
        self.assertIsNone(empty.data[-1].x[0])

    def test_surface_boundary_and_red_guides_use_fixed_axis_limits(self):
        passive = forward_pose(10, 15, 20)["passive_angles_deg"]
        figure = intermediate_figure(self.geometry, passive)
        self.assertEqual(figure.data[1].name, "Sampled surface boundary")
        self.assertGreater(len(figure.data[1].x), 0)
        self.assertEqual(figure.data[-1].marker.color, "#ef4444")
        for index, trace in enumerate(figure.data[-4:-1]):
            self.assertEqual(trace.line.color, "#ef4444")
            for j, coordinate in enumerate("xyz"):
                expected = intermediate_axis_ranges(self.geometry)[j] if index == j else [passive[j]] * 2
                np.testing.assert_allclose(getattr(trace, coordinate), expected)

    def test_common_rotation_preserves_passive_branch(self):
        first = forward_pose(2.5, 12.5, 17.5)
        second = forward_pose(12.5, 22.5, 27.5)
        np.testing.assert_allclose(first["passive_angles_deg"], second["passive_angles_deg"],
                                   atol=1e-8, rtol=0)
        broken = self.samples.copy()
        broken[-1, 3] += 1.0
        with self.assertRaisesRegex(ValueError, "assembly branch"):
            build_intermediate_surface(broken)

    def test_sampled_surface_interpolation_tracks_fk_between_vertices(self):
        # The mesh approximates a curved surface. Do not move the real FK
        # marker onto it; bound the finite sampling error instead.
        rng = np.random.default_rng(139)
        for angles in rng.uniform(0, 30, (32, 3)):
            with self.subTest(angles=angles):
                actual = forward_pose(*angles)["passive_angles_deg"]
                sampled = interpolate_intermediate_surface(self.geometry, angles)
                self.assertLess(np.max(np.abs(actual - sampled)), 0.05)


class DrumIndicatorTests(unittest.TestCase):
    def test_center_plane_radius_and_positive_rotation_use_drum_transform_once(self):
        home = drum_indicator_geometry(forward_pose(0, 0, 0)["frames"])
        moved_frames = forward_pose(10, 20, 30)["frames"]
        moved = drum_indicator_geometry(moved_frames)
        for index, (initial, current) in enumerate(zip(home, moved)):
            drum = moved_frames[f"g_{current['level']}_drum"]
            center, axis = drum.translation, drum.rotation[:, 2]
            points = current["ring"] - center
            np.testing.assert_allclose(points @ axis, 0.0, atol=1e-12)
            np.testing.assert_allclose(np.linalg.norm(points, axis=1),
                                       DRUM_INDICATOR_RADIUS_MM, atol=1e-12)
            np.testing.assert_allclose(current["hand"][0], center, atol=1e-12)
            np.testing.assert_allclose(current["hand"][1] - center,
                                       DRUM_INDICATOR_RADIUS_MM * drum.rotation[:, 0], atol=1e-12)
            np.testing.assert_allclose(current["ring"], initial["ring"], atol=1e-12)
            home_direction = initial["hand"][1] - initial["hand"][0]
            np.testing.assert_allclose(current["hand"][1] - center,
                                       fk.rotation_z((10, 20, 30)[index]) @ home_direction,
                                       atol=1e-12)

    def test_indicators_remain_visible_when_coordinate_frames_are_hidden(self):
        frames = forward_pose(10, 15, 20)["frames"]
        for show_frames in (True, False):
            traces = mechanism_trace_data(frames, show_frames)
            self.assertEqual(len(traces), 14 if show_frames else 6)
            self.assertEqual(traces[-2]["name"], "Drum rotation circles")
            self.assertEqual(traces[-1]["name"], "Drum rotation radii")
            self.assertEqual(len(traces[-1]["x"]), 9)


if __name__ == "__main__":
    unittest.main()
