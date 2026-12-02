"""Import/API and numerical checks for the grouped kinematics backend."""
import importlib
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import numpy as np

from kinematics import forward, geometry
from kinematics.cayley import exact_hip_pose


class BackendOrganizationTests(unittest.TestCase):
    def test_legacy_names_are_exact_canonical_module_aliases(self):
        modules = {
            "rigid_transform": "transforms",
            "forward_kinematics": "forward",
            "constrained_kinematics": "closure",
            "home_branch_kinematics": "home",
            "exact_hip_kinematics": "cayley",
            "inverse_kinematics": "inverse",
        }
        for legacy_name, canonical_name in modules.items():
            with self.subTest(module=legacy_name):
                legacy = importlib.import_module(legacy_name)
                canonical = importlib.import_module("kinematics." + canonical_name)
                self.assertIs(legacy, canonical)
        # Consumers that replace a solver through the old module name still
        # affect the function's real globals, rather than a copied namespace.
        legacy_home = importlib.import_module("home_branch_kinematics")
        canonical_home = importlib.import_module("kinematics.home")
        with patch.object(legacy_home, "solve_constrained_frames") as replaced:
            self.assertIs(canonical_home.solve_constrained_frames, replaced)

    def test_geometry_remains_available_through_the_forward_api(self):
        for name in ("home_g_top_drum", "home_g_middle_joint", "home_g_h3",
                     "home_g_hip", "HIP_CENTER", "measured_driven_links", "_axial"):
            self.assertIs(getattr(forward, name), getattr(geometry, name))
        from rigid_transform import RigidTransform
        self.assertIs(type(forward.home_g_hip), RigidTransform)

    def test_package_and_inverse_imports_remain_lazy_and_plot_free(self):
        checks = (
            "import kinematics; assert 'numpy' not in sys.modules; "
            "assert 'kinematics.geometry' not in sys.modules",
            "import kinematics.inverse; assert 'kinematics.geometry' not in sys.modules; "
            "assert 'matplotlib' not in sys.modules; assert 'plotting' not in sys.modules",
            "import kinematics.home, kinematics.cayley; "
            "assert 'matplotlib' not in sys.modules; assert 'plotting' not in sys.modules",
        )
        for statement in checks:
            with self.subTest(statement=statement):
                result = subprocess.run([sys.executable, "-c", "import sys; " + statement],
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_cayley_conventions_match_saved_home_branch_results(self):
        baseline = json.loads((Path(__file__).parent / "fixtures" /
                               "consolidation_baseline.json").read_text())
        for reference in baseline["cases"]:
            with self.subTest(angles=reference["input"]):
                transform, euler, _ = exact_hip_pose(*reference["input"])
                np.testing.assert_allclose(transform, reference["transforms"]["g_hip"],
                                           atol=1e-8, rtol=0)
                np.testing.assert_allclose(euler, reference["euler"], atol=1e-8, rtol=0)

    def test_legacy_and_canonical_closure_commands_are_equivalent(self):
        legacy = subprocess.run([sys.executable, "constrained_kinematics.py", "--thetas", "10", "15", "20"],
                                capture_output=True, text=True)
        canonical = subprocess.run([sys.executable, "-m", "kinematics.closure", "--thetas", "10", "15", "20"],
                                   capture_output=True, text=True)
        self.assertEqual(legacy.returncode, 0, legacy.stderr)
        self.assertEqual(canonical.returncode, 0, canonical.stderr)
        self.assertEqual(legacy.stdout, canonical.stdout)
        self.assertIn("Valid branches found:", canonical.stdout)


if __name__ == "__main__":
    unittest.main()
