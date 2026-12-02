"""Compatibility and safe launch checks for grouped standalone plotters."""
import importlib
import os
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
ENTRIES = {
    "plot_home_frames": ("plotting.frames.home", "plot_home_frames"),
    "plot_independent_frames": ("plotting.frames.independent", "plot_independent_frames"),
    "plot_constrained_frames": ("plotting.frames.constrained", "plot_constrained_frames"),
    "plot_workspaces": ("plotting.workspaces.all_branches", "plot_workspaces"),
    "plot_home_branch_workspaces": ("plotting.workspaces.home_branch", "plot_home_branch_workspaces"),
    "plot_reachable_workspaces": ("plotting.workspaces.sphere_sweep", "plot_reachable_workspaces"),
    "plot_workspace_solids": ("plotting.workspaces.solid_envelopes", "plot_workspace_solids"),
    "plot_workspace_slides": ("plotting.workspaces.slides", "render_workspace_slides"),
}


class PlottingOrganizationTests(unittest.TestCase):
    def test_legacy_symbols_and_output_paths(self):
        for old, (new, function) in ENTRIES.items():
            with self.subTest(entrypoint=old):
                legacy, canonical = importlib.import_module(old), importlib.import_module(new)
                self.assertIs(getattr(legacy, function), getattr(canonical, function))
                self.assertIs(legacy.main, canonical.main)
                self.assertEqual(canonical.PLOTS_DIR, ROOT / "plots")
                for name in dir(canonical):
                    if not name.startswith("__"):
                        self.assertIs(getattr(legacy, name), getattr(canonical, name))

    def test_imports_do_not_create_figures_or_run_plotters(self):
        script = "import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; "
        script += "; ".join(f"import {module}" for module, _ in ENTRIES.values())
        script += "; assert plt.get_fignums() == []"
        completed = subprocess.run([sys.executable, "-c", script], cwd=ROOT,
                                   capture_output=True, text=True, timeout=30)
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_legacy_and_canonical_help_launch_without_rendering(self):
        env = dict(os.environ, MPLBACKEND="Agg")
        for old, (new, _) in ENTRIES.items():
            for arguments in ([old + ".py", "--help"], ["-m", new, "--help"]):
                with self.subTest(arguments=arguments):
                    completed = subprocess.run([sys.executable, *arguments], cwd=ROOT,
                                               env=env, capture_output=True, text=True, timeout=30)
                    self.assertEqual(completed.returncode, 0, completed.stderr)
                    self.assertIn("usage:", completed.stdout)

    def test_frame_and_sweep_geometry_paths(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from plotting.frames.home import plot_home_frames
        from plotting.frames.independent import plot_independent_frames
        from plotting.workspaces.sphere_sweep import swept_surface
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
