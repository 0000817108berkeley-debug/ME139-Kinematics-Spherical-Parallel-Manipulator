"""Numerical checkpoints, imports, and command checks for the consolidated modules."""
import importlib
import os
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch
import json
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

from kinematics.home import home_branch_pose
from kinematics.inverse import inverse_candidates
from kinematics import forward, geometry
from kinematics.cayley import exact_hip_pose

ROOT = Path(__file__).resolve().parents[2]
COMMANDS = {
    "plotting.equations": ("frame-transforms", "joint-transforms", "frame-chain", "expanded-matrices",
                           "hip-fit", "hip-angles", "exact-hip", "standalone-hip", "inverse"),
    "plotting.frames": ("home", "independent", "constrained"),
    "plotting.workspaces": ("all-branches", "home-branch", "sphere-sweep", "solid-envelopes", "slides"),
    "kinematics.workspace": ("axis-limits", "yaw-chord", "resolution"),
}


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
            "import sys; import kinematics.inverse; "
            "assert 'matplotlib' not in sys.modules; "
            "assert len(kinematics.inverse.inverse_candidates(0,0,15)) == 1"
        ], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_equation_commands_dispatch_to_their_renderers(self):
        from plotting import equations
        entries = {
            "frame-transforms": "save_equation_sheet",
            "joint-transforms": "render_joint_transforms",
            "frame-chain": "render_frame_chain",
            "expanded-matrices": "save_expanded_matrices",
            "hip-fit": "save_hip_equation",
            "hip-angles": "render_hip_angles",
            "exact-hip": "render_exact_hip",
            "standalone-hip": "render_standalone_hip",
            "inverse": "render_inverse",
        }
        for command, function in entries.items():
            with self.subTest(command=command), patch.object(equations, function, return_value=[]) as render:
                with redirect_stdout(StringIO()):
                    equations.main([command])
                if command == "expanded-matrices":
                    render.assert_called_once_with(matrix_only=False)
                else:
                    render.assert_called_once_with()
        with patch.object(equations, "save_expanded_matrices", return_value=[]) as render:
            equations.main(["expanded-matrices", "--matrix-only"])
            render.assert_called_once_with(matrix_only=True)


class BackendOrganizationTests(unittest.TestCase):
    def test_geometry_remains_available_through_the_forward_api(self):
        for name in ("home_g_top_drum", "home_g_middle_joint", "home_g_h3",
                     "home_g_hip", "HIP_CENTER", "measured_driven_links", "_axial"):
            self.assertIs(getattr(forward, name), getattr(geometry, name))
        from kinematics.geometry import RigidTransform
        self.assertIs(type(forward.home_g_hip), RigidTransform)

    def test_package_and_inverse_imports_remain_lazy_and_plot_free(self):
        checks = (
            "import kinematics; assert 'numpy' not in sys.modules; "
            "assert 'kinematics.geometry' not in sys.modules",
            "import kinematics.inverse; "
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

    def test_closure_command_reports_verified_branches(self):
        canonical = subprocess.run([sys.executable, "-m", "kinematics.closure", "--thetas", "10", "15", "20"],
                                   cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(canonical.returncode, 0, canonical.stderr)
        self.assertIn("Valid branches found:", canonical.stdout)


class PlottingOrganizationTests(unittest.TestCase):
    def test_output_paths_stay_at_repository_root(self):
        from plotting import equations, frames, workspaces
        self.assertEqual(equations.REPOSITORY_ROOT, ROOT)
        self.assertEqual(frames.PLOTS_DIR, ROOT / "plots")
        self.assertEqual(workspaces.PLOTS_DIR, ROOT / "plots")

    def test_imports_do_not_create_figures_or_run_plotters(self):
        script = "import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; "
        script += "; ".join(f"import {module}" for module in COMMANDS if module.startswith("plotting."))
        script += "; assert plt.get_fignums() == []"
        completed = subprocess.run([sys.executable, "-c", script], cwd=ROOT,
                                   capture_output=True, text=True, timeout=30)
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_consolidated_commands_offer_help_without_rendering(self):
        env = dict(os.environ, MPLBACKEND="Agg")
        for module, commands in COMMANDS.items():
            with self.subTest(module=module):
                completed = subprocess.run([sys.executable, "-m", module, "--help"], cwd=ROOT,
                                           env=env, capture_output=True, text=True, timeout=30)
                self.assertEqual(completed.returncode, 0, completed.stderr)
                for command in commands:
                    self.assertIn(command, completed.stdout)
            # Exercise every subcommand parser without paying for a new process each time.
            main = importlib.import_module(module).main
            for command in commands:
                output = StringIO()
                with self.subTest(module=module, command=command), redirect_stdout(output):
                    with self.assertRaises(SystemExit) as caught:
                        main([command, "--help"])
                    self.assertEqual(caught.exception.code, 0)
                    self.assertIn("usage:", output.getvalue())

    def test_frame_and_sweep_geometry_paths(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from plotting.frames import plot_home_frames
        from plotting.frames import plot_independent_frames
        from plotting.workspaces import swept_surface
        from kinematics.forward import HIP_CENTER, PLATFORM_RADIUS

        figure, axes = plot_home_frames()
        self.assertEqual(axes.get_xlabel(), "World X (mm)")
        self.assertGreater(len(axes.collections), 10)
        plt.close(figure)
        figure, axes, vectors = plot_independent_frames(seed=139)
        self.assertEqual(axes.shape, (2, 3))
        self.assertEqual(vectors.shape, (6, 6))
        self.assertTrue(np.all((vectors[:, :3] >= 0) & (vectors[:, :3] <= 30)))
        plt.close(figure)
        samples = np.array([[0] * 9, [15, 15, 15, 0, 0, 0, 0, 0, 15]], dtype=float)
        surface, lower, upper = swept_surface(samples, azimuth_samples=17, latitude_samples=3)
        np.testing.assert_allclose(np.linalg.norm(surface - HIP_CENTER, axis=2), PLATFORM_RADIUS)
        np.testing.assert_allclose(lower, 0, atol=1e-12)
        np.testing.assert_allclose(upper, 0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
