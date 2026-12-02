# Plotting organization

Implementations are grouped by output responsibility: `plotting/equations/` for
equation sheets, `plotting/frames/` for coordinate-frame views, and
`plotting/workspaces/` for sampled sets and workspace presentations. Algorithms
with different branch assumptions remain separate modules within these groups.
Equations, comments, verification routines, output filenames, and command
options are preserved. Old root script names are thin compatibility entry points;
imports of their functions continue to work. Internal callers use the canonical
plotting and `kinematics` modules. Package imports do not render or sample poses.

| Old implementation | Canonical implementation |
| --- | --- |
| `plot_frame_equations.py` | `plotting/equations/frame_transforms.py` |
| `plot_joint_transform_equations.py` | `plotting/equations/joint_transforms.py` |
| `plot_frame_chain_equations.py` | `plotting/equations/frame_chain.py` |
| `plot_expanded_matrices.py` | `plotting/equations/expanded_matrices.py` |
| `plot_hip_equation.py` | `plotting/equations/hip_fit.py` |
| `plot_hip_pose_angles.py` | `plotting/equations/hip_angles.py` |
| `plot_exact_hip_equations.py` | `plotting/equations/exact_hip.py` |
| `plot_standalone_hip_equations.py` | `plotting/equations/standalone_hip.py` |
| `plot_inverse_kinematics.py` rendering | `plotting/equations/inverse.py` |
| `plot_inverse_kinematics.inverse_candidates` | `kinematics.inverse.inverse_candidates` |
| Passive-surface triangulation in `plot_home_branch_workspaces.py` | `workspace_geometry.build_intermediate_surface` |
| `plot_home_frames.py` | `plotting/frames/home.py` |
| `plot_independent_frames.py` | `plotting/frames/independent.py` |
| `plot_constrained_frames.py` | `plotting/frames/constrained.py` |
| `plot_workspaces.py` | `plotting/workspaces/all_branches.py` |
| `plot_home_branch_workspaces.py` | `plotting/workspaces/home_branch.py` |
| `plot_reachable_workspaces.py` | `plotting/workspaces/sphere_sweep.py` |
| `plot_workspace_solids.py` | `plotting/workspaces/solid_envelopes.py` |
| `plot_workspace_slides.py` | `plotting/workspaces/slides.py` |

The pure inverse solver no longer imports an equation renderer or Matplotlib.
Both the green standalone passive surface and dashboard use the same sampled
relative-input triangulation; they do not reconstruct angles from orientation.
`plotting/paths.py` keeps generated images and cached samples in the original
repository-level `matrix equations/` and `plots/` directories, independent of
where a command is launched. Imports do not render images or run verification.

Examples from the repository root (the existing commands still work):

```powershell
.\.venv-kinematics\Scripts\python.exe plot_inverse_kinematics.py
.\.venv-kinematics\Scripts\python.exe plot_expanded_matrices.py --matrix-only
.\.venv-kinematics\Scripts\python.exe -m plotting.equations.inverse
.\.venv-kinematics\Scripts\python.exe plot_home_branch_workspaces.py --reuse-samples
.\.venv-kinematics\Scripts\python.exe -m plotting.frames.home --save home_frames.png
.\.venv-kinematics\Scripts\python.exe -m plotting.workspaces.home_branch --reuse-samples
.\.venv-kinematics\Scripts\python.exe -m plotting.workspaces.sphere_sweep --help
.\.venv-kinematics\Scripts\python.exe -m unittest dashboard.tests.test_consolidation -v
.\.venv-kinematics\Scripts\python.exe -m unittest dashboard.tests.test_plotting_organization -v
```

The reference fixture in `dashboard/tests/fixtures/consolidation_baseline.json`
was captured before consolidation at checkpoint `14ffa42`. Tests compare seven
representative inputs, all solved frame transforms, passive/Euler angles,
analytic candidate values, and three infeasible targets. Legacy imports are
also checked against their canonical functions.

Every migrated frame/workspace command supports `--help` without running a
solver or writing images; this includes the sphere-sweep command, which previously
had no parser. Use it for a fast launch smoke check. The all-branch sampler may
be expensive at its normal resolution, and `--reuse-samples` deliberately avoids
recomputing the home-branch grid. It should only be used with samples from the
current geometry.

Deliberately separate modules: independent versus constrained frame views,
all-branch sampling versus home-connected mapped boundaries, locally matched
solid envelopes versus spherical sweeps, and slide arrangement. Grouping their
files does not merge their numerical assumptions or remove standalone outputs.
The root `check_workspace_resolution.py`, `orientation_axis_limits.py`, and
`constant_yaw_chord.py` remain dedicated numerical diagnostics/optimizers, not
rendering commands. Mechanism geometry, rigid transforms, and distinct forward
solvers are organized independently in `kinematics/`.
