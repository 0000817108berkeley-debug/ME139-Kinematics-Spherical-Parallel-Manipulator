# Kinematics backend

The numerical backend is grouped by responsibility. Import the needed module;
`kinematics` itself does not build frames, solve poses, or load plotting code.
All angles at the public solver boundary are degrees; distances are millimetres.
Positive joint rotation follows the documented local/world +z conventions.

| Previous implementation | Canonical module | Responsibility |
| --- | --- | --- |
| `rigid_transform.py` | `kinematics.transforms` | Validated parent-from-child rigid transforms |
| Geometry in `forward_kinematics.py` | `kinematics.geometry` | Raw CAD links, corrected links, home frames and conventions |
| Frame propagation in `forward_kinematics.py` | `kinematics.forward` | Six independent joint angles and attachment-distance diagnostics |
| `constrained_kinematics.py` | `kinematics.closure` | Fixed-center/rigid-triangle closure and assembly search |
| `home_branch_kinematics.py` | `kinematics.home` | Continuation from home and passive/Euler-angle maps |
| `exact_hip_kinematics.py` | `kinematics.cayley` | Independent exact quadratic closure in the Cayley chart |
| `inverse_kinematics.py` | `kinematics.inverse` | Analytic drum-limited candidate generation |

`kinematics.constants` owns the identical drum-home azimuths, active limits, hip
center and platform radius shared by these implementations. It holds only
immutable tuples/scalars. The measured/corrected geometry and its explanatory
comments remain together; no equations, tolerances, branch assumptions, or
collision/passive-limit assumptions changed during this organization pass.

The six old root modules remain thin aliases to the exact canonical module
objects. Existing imports, classes, private diagnostics, and monkeypatches
therefore continue to work. `kinematics.forward` also re-exports the established
geometry names used by callers such as `fk.home_g_hip` and `fk.HIP_CENTER`.

Both closure commands remain supported:

```powershell
.\.venv-kinematics\Scripts\python.exe constrained_kinematics.py --thetas 10 15 20
.\.venv-kinematics\Scripts\python.exe -m kinematics.closure --thetas 10 15 20
```

The mathematical approaches deliberately stay separate. Independent frame
propagation fits an unconstrained attachment triangle; the closure solver fits
about a fixed center; continuation selects an assembly branch; Cayley equations
provide an independent algebraic formulation and have their own chart limits.
Analytic IK candidates still require branch verification by the caller.

`orientation_axis_limits.py` and `constant_yaw_chord.py` remain separate numerical
analysis tools. They perform different constrained searches and are not on the
dashboard animation path. The chord command keeps its original repository-level
`plots/home_branch_workspace_samples.csv` input and `plots/constant_yaw_chord.json`
output. Shared sampled triangulation remains in `workspace_geometry.py`.

Verification:

```powershell
.\.venv-kinematics\Scripts\python.exe -m unittest dashboard.tests.test_backend_organization dashboard.tests.test_consolidation dashboard.tests.test_solver_optimization
```

These checks cover legacy/canonical module identity and CLI equivalence, lazy
imports without Matplotlib, saved transform/passive/Euler/feasibility results,
the independent Cayley equations, and pre-optimization closure-branch agreement.
