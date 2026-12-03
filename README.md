# ME139 spherical parallel manipulator

Forward/inverse kinematics, an interactive dashboard, and standalone plots for
the ME 139 spherical parallel manipulator project.

Run from the repository root:

```powershell
.\.venv-kinematics\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-kinematics\Scripts\python.exe -m dashboard.app
```

Open <http://127.0.0.1:8050>. The dashboard entry point, local address, controls,
plots, and numerical algorithms are unchanged by the file consolidation.

## Where the code lives

| Responsibility | Location |
| --- | --- |
| Local hosting, startup state, API routes, callbacks | `dashboard/app.py` |
| Dashboard panels and shared controls | `dashboard/layout.py` |
| Dashboard solve adapters and Plotly figures | `dashboard/model.py` |
| Browser rendering and animation control | `dashboard/assets/kinematics.js` |
| Velocity Jacobians and motion trajectory | `dashboard/jacobian.py`, `dashboard/trajectory.py` |
| Constants, rigid-transform class, measured geometry, home initialization | `kinematics/geometry.py` |
| Numerical forward/closure/home-branch/Cayley/inverse methods | `kinematics/forward.py`, `closure.py`, `home.py`, `cayley.py`, `inverse.py` |
| Shared surface geometry and workspace diagnostics | `kinematics/workspace.py` |
| All equation sheets | `plotting/equations.py` |
| Home, independent, and constrained frame plots | `plotting/frames.py` |
| Workspace plots and slide layouts | `plotting/workspaces.py` |
| Shared standalone plot paths | `plotting/__init__.py` |
| Dependencies for dashboard and standalone commands | `requirements.txt` |

Related implementations now share files. The redundant root launchers and
nested plotting packages have been removed; use the module commands below.
The distinct numerical solvers retain their own modules and mathematical
assumptions. `Evan/hip_kinematics.py` remains a separate reference implementation.
Generated plots and cached samples remain in `plots/` and `matrix equations/`.

```powershell
.\.venv-kinematics\Scripts\python.exe -m plotting.equations inverse
.\.venv-kinematics\Scripts\python.exe -m plotting.frames home --save home_frames.png
.\.venv-kinematics\Scripts\python.exe -m plotting.workspaces home-branch --reuse-samples
.\.venv-kinematics\Scripts\python.exe -m kinematics.workspace resolution
```

Each module and subcommand supports `--help`. See the [plotting command map](plotting/README.md),
[backend guide](kinematics/README.md), and [dashboard usage and checks](dashboard/README.md).

## Validation

```powershell
.\.venv-kinematics\Scripts\python.exe -m unittest discover -s dashboard/tests
node dashboard/tests/test_renderer.cjs
node dashboard/tests/test_controller.cjs
```

The tests cover saved numerical results, independent formulations, FK/IK round
trips, Jacobians, surfaces, callbacks, camera interaction, animation control,
and consolidated command entry points.
