# ME139-Kinematics-Spherical-Parallel-Manipulator-
Forward and inverse kinematics for ME 139 final project: spherical parallel manipulator

Run the local interactive dashboard from the repository root:

```powershell
.\.venv-kinematics\Scripts\python.exe -m dashboard.app
```

Open <http://127.0.0.1:8050>. See [dashboard usage](dashboard/README.md) and
[the current handoff](dashboard/HANDOFF.md) for validation and limitations.

Repository responsibilities:

- `kinematics/`: measured geometry and conventions, rigid-transform objects,
  independent FK, closure solving, branch continuation, algebraic hip solving,
  and analytic IK. The distinct mathematical methods remain separate modules.
  Old root module names remain compatible imports and launchers; see the
  [backend map](kinematics/README.md). No plotting dependency on the solve path.
- `workspace_geometry.py`: shared triangulation of the home-connected
  intermediate-joint surface for standalone plotting and the dashboard.
- `plotting/equations/`, `plotting/frames/`, and `plotting/workspaces/`: equation
  sheets, mechanism views, and workspace plots. All old root script names
  remain compatibility launchers. See the
  [old-to-new map](plotting/README.md).
- `orientation_axis_limits.py`, `constant_yaw_chord.py`, and
  `check_workspace_resolution.py`: distinct optimization and numerical
  diagnostics with their original standalone workflows.
- `dashboard/`: interactive views, browser rendering, and integration tests.
