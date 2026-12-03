# Standalone plotting

Three modules contain the plotting implementations: `equations.py`, `frames.py`,
and `workspaces.py`. Their functions retain the original calculations, plot
styles, and output filenames. Related workflows share imports and a command
parser, while their numerical assumptions remain separate.

The old root `plot_*.py` launchers and nested plotting subpackages were removed.
Use `python -m MODULE COMMAND`, with the same workflow options:

| Previous root script | Module and command |
| --- | --- |
| `plot_frame_equations.py` | `plotting.equations frame-transforms` |
| `plot_joint_transform_equations.py` | `plotting.equations joint-transforms` |
| `plot_frame_chain_equations.py` | `plotting.equations frame-chain` |
| `plot_expanded_matrices.py` | `plotting.equations expanded-matrices` |
| `plot_hip_equation.py` | `plotting.equations hip-fit` |
| `plot_hip_pose_angles.py` | `plotting.equations hip-angles` |
| `plot_exact_hip_equations.py` | `plotting.equations exact-hip` |
| `plot_standalone_hip_equations.py` | `plotting.equations standalone-hip` |
| `plot_inverse_kinematics.py` | `plotting.equations inverse` |
| `plot_home_frames.py` | `plotting.frames home` |
| `plot_independent_frames.py` | `plotting.frames independent` |
| `plot_constrained_frames.py` | `plotting.frames constrained` |
| `plot_workspaces.py` | `plotting.workspaces all-branches` |
| `plot_home_branch_workspaces.py` | `plotting.workspaces home-branch` |
| `plot_reachable_workspaces.py` | `plotting.workspaces sphere-sweep` |
| `plot_workspace_solids.py` | `plotting.workspaces solid-envelopes` |
| `plot_workspace_slides.py` | `plotting.workspaces slides` |

Examples from the repository root:

```powershell
.\.venv-kinematics\Scripts\python.exe -m plotting.equations expanded-matrices --matrix-only
.\.venv-kinematics\Scripts\python.exe -m plotting.frames independent --seed 139 --save independent_frames.png
.\.venv-kinematics\Scripts\python.exe -m plotting.workspaces home-branch --reuse-samples
.\.venv-kinematics\Scripts\python.exe -m plotting.workspaces sphere-sweep --help
```

Every command supports `--help` without solving or rendering. Importing plotting
modules creates no figures. `plotting/__init__.py` owns the shared output paths;
generated images and samples remain in repository-level `matrix equations/`
and `plots/`, independently of the shell's working directory.

For Python callers, frame/workspace functions keep their names under the new
modules, e.g. `from plotting.frames import plot_home_frames` and
`from plotting.workspaces import plot_home_branch_workspaces`.
Equation functions previously named `render`/`verify` now have descriptive names:

| Previous equation module | Render function | Verification function |
| --- | --- | --- |
| `frame_transforms` | `save_equation_sheet`, `save_detailed_equation_sheet` | `verify_equations` |
| `joint_transforms` | `render_joint_transforms` | `verify_factors` |
| `frame_chain` | `render_frame_chain` | `verify_frame_chain` |
| `expanded_matrices` | `save_expanded_matrices` | Internal symbolic construction |
| `hip_fit` | `save_hip_equation` | Internal closure check |
| `hip_angles` | `render_hip_angles` | `verify_hip_angles` |
| `exact_hip` | `render_exact_hip` | `verify_exact_hip` |
| `standalone_hip` | `render_standalone_hip` | `verify_exact_hip` |
| `inverse` | `render_inverse` | `verify_inverse` |

Import these from `plotting.equations`. Analytic inverse solving remains in
`kinematics.inverse`; the shared passive surface and workspace diagnostics are
in `kinematics.workspace`. Solver imports do not load Matplotlib.

`--reuse-samples` uses the existing home-branch cache and must correspond to the
current geometry. All-branch sampling at normal resolution can be expensive.
No sampled boundary certifies continuous reachability.

Validation: `python -m unittest dashboard.tests.test_consolidation`.
The saved numerical fixture remains in `dashboard/tests/fixtures/`.
