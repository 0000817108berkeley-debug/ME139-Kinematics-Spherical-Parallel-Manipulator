"""Numerical checkpoint and legacy entry-point checks for script consolidation."""
import importlib
import json
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

from home_branch_kinematics import home_branch_pose
from inverse_kinematics import inverse_candidates


class ConsolidationTests(unittest.TestCase):
    def test_reference_configurations_and_feasibility_are_preserved(self):
        baseline = json.loads((Path(__file__).parent / "fixtures" /
                               "consolidation_baseline.json").read_text())
        for reference in baseline["cases"]:
            with self.subTest(angles=reference["input"]):
                pose = home_branch_pose(*reference["input"])
                np.testing.assert_allclose(pose["passive_angles_deg"],
                                           reference["passive"], atol=1e-8, rtol=0)
                np.testing.assert_allclose(pose["euler_xyz_deg"],
                                           reference["euler"], atol=1e-8, rtol=0)
                for name, matrix in reference["transforms"].items():
                    np.testing.assert_allclose(pose["frames"][name].matrix,
                                               matrix, atol=1e-8, rtol=0)
                np.testing.assert_allclose(inverse_candidates(*reference["euler"]),
                                           reference["candidates"], atol=1e-10, rtol=0)
                self.assertLess(pose["max_attachment_error_mm"], 1e-5)
        for target in baseline["infeasible_euler"]:
            self.assertEqual(inverse_candidates(*target), [])

    def test_numerical_ik_import_has_no_plotting_dependency(self):
        result = subprocess.run([
            sys.executable, "-c",
            "import sys; import inverse_kinematics; "
            "assert 'matplotlib' not in sys.modules; "
            "assert len(inverse_kinematics.inverse_candidates(0,0,15)) == 1"
        ], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_old_rendering_imports_resolve_to_canonical_functions(self):
        entries = {
            "plot_frame_equations": ("frame_transforms", "save_equation_sheet"),
            "plot_joint_transform_equations": ("joint_transforms", "render"),
            "plot_frame_chain_equations": ("frame_chain", "render"),
            "plot_expanded_matrices": ("expanded_matrices", "save_expanded_matrices"),
            "plot_hip_equation": ("hip_fit", "save_hip_equation"),
            "plot_hip_pose_angles": ("hip_angles", "render"),
            "plot_exact_hip_equations": ("exact_hip", "render"),
            "plot_standalone_hip_equations": ("standalone_hip", "render"),
            "plot_inverse_kinematics": ("inverse", "render"),
        }
        for old, (module, function) in entries.items():
            with self.subTest(entrypoint=old):
                legacy = importlib.import_module(old)
                canonical = importlib.import_module("plotting.equations." + module)
                self.assertIs(getattr(legacy, function), getattr(canonical, function))
        from plot_inverse_kinematics import inverse_candidates as legacy_ik
        self.assertIs(legacy_ik, inverse_candidates)


if __name__ == "__main__":
    unittest.main()
