"""Exact-equation and checkpoint comparisons for closure solver optimization."""

from itertools import product
from pathlib import Path
import subprocess
import types
import unittest
from unittest.mock import patch
import sys
from kinematics import forward, geometry

import numpy as np

import kinematics.closure as optimized
import kinematics.home as home


class SolverOptimizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # The user-requested local checkpoint is the numerical reference,
        # rather than expected values recomputed through the optimized solver.
        try:
            source = subprocess.check_output(
                ["git", "show", "checkpoint/dashboard-before-six-changes-2026-12-01:constrained_kinematics.py"],
                cwd=Path(__file__).resolve().parents[2], stderr=subprocess.PIPE,
            ).decode("utf-8-sig")
        except (OSError, subprocess.CalledProcessError) as error:
            raise unittest.SkipTest("Local pre-change checkpoint is unavailable") from error
        cls.reference = types.ModuleType("checkpoint_constrained_kinematics")
        # Supply the historical import names only while loading the reference.
        with patch.dict(sys.modules, {"forward_kinematics": forward, "rigid_transform": geometry}):
            exec(compile(source, "checkpoint:constrained_kinematics.py", "exec"), cls.reference.__dict__)

    def assert_same_solutions(self, before, after):
        self.assertEqual(before["search_exhaustive"], after["search_exhaustive"])
        self.assertEqual(len(before["solutions"]), len(after["solutions"]))
        for expected in before["solutions"]:
            actual = min(after["solutions"], key=lambda candidate: np.linalg.norm(
                (candidate["passive_angles_deg"] - expected["passive_angles_deg"] + 180) % 360 - 180
            ))
            np.testing.assert_allclose(
                (actual["passive_angles_deg"] - expected["passive_angles_deg"] + 180) % 360 - 180,
                0, atol=1e-8, rtol=0,
            )
            for name, frame in expected["frames"].items():
                if frame is not None:
                    np.testing.assert_allclose(actual["frames"][name].matrix, frame.matrix,
                                               atol=1e-8, rtol=0, err_msg=name)
            self.assertLessEqual(actual["max_attachment_error_mm"], 1e-5)

    def test_multistart_keeps_all_found_assemblies(self):
        rng = np.random.default_rng(139)
        cases = list(product((0.0, 30.0), repeat=3))
        cases.extend([(10, 15, 20), (0.01, 29.99, 15.1), (29.99, 0.01, 17.2)])
        cases.extend(rng.uniform(0, 30, (24, 3)))
        for angles in cases:
            with self.subTest(angles=angles):
                self.assert_same_solutions(
                    self.reference.solve_constrained_frames(*angles),
                    optimized.solve_constrained_frames(*angles),
                )

    def test_fine_home_continuation_preserves_transforms_and_passive_angles(self):
        rng = np.random.default_rng(6139)
        cases = list(product((0.0, 30.0), repeat=3)) + list(rng.uniform(0, 30, (12, 3)))
        for angles in cases:
            with self.subTest(angles=angles):
                with patch.object(home, "solve_constrained_frames", self.reference.solve_constrained_frames):
                    before = home.home_branch_pose(*angles, step_degrees=2)
                after = home.home_branch_pose(*angles, step_degrees=2)
                np.testing.assert_allclose(before["passive_angles_deg"], after["passive_angles_deg"],
                                           atol=1e-8, rtol=0)
                np.testing.assert_allclose(before["euler_xyz_deg"], after["euler_xyz_deg"],
                                           atol=1e-8, rtol=0)
                for name, frame in before["frames"].items():
                    if frame is not None:
                        np.testing.assert_allclose(frame.matrix, after["frames"][name].matrix,
                                                   atol=1e-8, rtol=0)

    def test_exact_jacobian_matches_central_differences(self):
        least_squares = optimized.least_squares

        def checked_solver(fun, seed, **kwargs):
            point = seed + np.array([0.12, -0.2, 0.33])
            h = 1e-6
            numerical = np.column_stack([
                (fun(point + h * direction) - fun(point - h * direction)) / (2 * h)
                for direction in np.eye(3)
            ])
            np.testing.assert_allclose(kwargs["jac"](point), numerical, atol=1e-7, rtol=1e-7)
            return least_squares(fun, seed, **kwargs)

        with patch.object(optimized, "least_squares", checked_solver):
            optimized.solve_constrained_frames(10, 15, 20, multistart=True)

    def test_input_feasibility_validation_is_preserved(self):
        for angles in ((-1, 0, 0), (0, 31, 0), (0, 0, float("nan"))):
            for solve in (self.reference.solve_constrained_frames, optimized.solve_constrained_frames):
                with self.subTest(angles=angles, solve=solve.__module__), self.assertRaises(ValueError):
                    solve(*angles)


if __name__ == "__main__":
    unittest.main()
