# Kinematics backend

Import the module for the calculation you need. Public solver angles are in
degrees and distances are in millimetres. Importing `kinematics` alone performs
no frame construction, solving, or plotting.

| Module | Responsibility |
| --- | --- |
| `geometry` | Constants, `RigidTransform`, measured/corrected links, home frames, conventions |
| `forward` | Six independent joint angles and attachment-distance diagnostics |
| `closure` | Fixed-center/rigid-triangle closure and assembly search |
| `home` | Continuation from home and passive/Euler-angle maps |
| `cayley` | Independent exact quadratic closure in the Cayley chart |
| `inverse` | Analytic drum-limited candidate generation |
| `workspace` | Shared passive-surface triangulation/interpolation, orientation extrema, constant-yaw chord, grid-resolution checks |

Constants and transform classes are now defined together in `geometry.py`;
`constants.py` and `transforms.py` were removed. `forward` still exposes the
geometry names its callers use, such as `home_g_hip`, `HIP_CENTER`, and
`RigidTransform`. Importing a numerical solver does not import plotting code.
Importing `inverse` now initializes the shared geometry as well as constants.

The old root aliases (`rigid_transform`, `forward_kinematics`,
`constrained_kinematics`, `home_branch_kinematics`, `exact_hip_kinematics`, and
`inverse_kinematics`) were removed. Use direct imports:

```python
from kinematics.geometry import RigidTransform
from kinematics.forward import calculate_frames
from kinematics.closure import solve_constrained_frames
from kinematics.home import home_branch_pose, passive_angles, hip_angles
from kinematics.cayley import exact_hip_pose
from kinematics.inverse import inverse_candidates
from kinematics.workspace import build_intermediate_surface, interpolate_intermediate_surface
```

Run these from the repository root:

```powershell
.\.venv-kinematics\Scripts\python.exe -m kinematics.closure --thetas 10 15 20
.\.venv-kinematics\Scripts\python.exe -m kinematics.workspace axis-limits
.\.venv-kinematics\Scripts\python.exe -m kinematics.workspace yaw-chord
.\.venv-kinematics\Scripts\python.exe -m kinematics.workspace resolution
```

The three workspace commands replace `orientation_axis_limits.py`,
`constant_yaw_chord.py`, and `check_workspace_resolution.py`, respectively.
Shared triangulation previously in `workspace_geometry.py` is also in
`kinematics.workspace`. Cached input/output files retain their original names
and repository-level `plots/` location. Importing the module does not run these
searches or diagnostics.

No equations, tolerances, branch-selection rules, or collision/passive-limit
assumptions changed. Independent propagation, fixed-center closure, continuation,
and Cayley equations remain distinct methods; analytic IK candidates still
require branch verification by the caller.

Validation: `python -m unittest dashboard.tests.test_consolidation dashboard.tests.test_solver_optimization`.
These tests include saved transforms/passive/Euler/feasibility results and
agreement with the preserved pre-optimization closure solver.
