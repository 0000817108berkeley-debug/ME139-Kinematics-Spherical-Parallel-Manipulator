# Spherical wrist linkage dashboard

Run from the repository root after installing the dashboard dependencies:

```powershell
.\.venv-kinematics\Scripts\python.exe -m pip install -r dashboard\requirements.txt
.\.venv-kinematics\Scripts\python.exe -m dashboard.app
```

Open <http://127.0.0.1:8050>. The server binds to loopback only; it is local and
does not deploy or transmit robot data. Live reload is enabled for local development;
saving Python or dashboard asset changes refreshes the running app.

## Views

Forward kinematics, inverse kinematics, and the workspace explorer are shown
together on one responsive page. The mechanism plots retain their camera while
the controls update. Use each Plotly toolbar to orbit or pan, and scroll to
zoom. The shared checkbox toggles the enlarged coordinate frames.
FK and IK sliders use a vertically compact layout; key orientation, solved-angle,
and transform outputs are emphasized in separate bold result cells.

- **Forward kinematics:** the three actuated top/middle/bottom drum angles,
  closure-verified home-connected pose, passive-angle values, frame plot,
  extrinsic world-XYZ orientation, and `T_S_hip` homogeneous transform. Use
  **Animate FK** to ease from the current drum settings into a repeating,
  synchronized one-degree-of-freedom path; click **Pause FK** to stop. All
  three drums sweep together between 0° and 30°. Slider changes update during
  dragging at 0.01° resolution. Animation targets update every 80 ms. FK and IK
  readouts use the same verified pose as the mechanism; the plots update their
  trace coordinates directly instead of queuing full-figure transitions. This
  avoids the growing delay observed at faster update intervals. Manual drags use
  the same direct browser renderer, without a second server callback. Each
  mechanism allows one Plotly update at a time and keeps only the latest pending
  pose, including the final slider position, frame toggles, and invalid targets. The workspace
  marker refreshes every 480 ms during animation and synchronizes on pause.
  The dashboard verifies closure along the path; the source model does not
  include collision checks.
- **Inverse kinematics:** target α, β, γ sliders, analytic drum candidates
  filtered through the repository FK/closure model, SO(3) orientation error,
  and a button to transfer the current FK orientation. The target uses
  `R = Rz(γ) Ry(β) Rx(α)` in degrees. A failed target clears the displayed
  mechanism and numeric outputs instead of showing an unlabeled stale pose.
  **Animate IK** eases from the current verified solution through valid FK
  poses to home, then sweeps the verified pure-γ target path between 0° and
  30°; click **Pause IK** to stop. Slider updates use the same 0.01° resolution
  and 80 ms animation interval.
- **Workspace explorer:** a translucent purple mesh made from the mapped faces
  of the cached 2,197-pose actuator-grid boundary, its mapped edge curves, a
  γ slice with selected and ±1.25° boundary curves, the current FK
  achieved-orientation marker, and three red coordinate guides from the marker
  along α, β, and γ. Axes are α, β, γ in degrees. The samples are
  not a certified continuous workspace boundary; an empty slice does not
  establish unreachability. Its horizontal legend sits below the plot so it
  does not take width from the workspace view.

## Model scope

The adapter calls `home_branch_pose` for FK and verifies every IK candidate
against that same FK with a 0.05° SO(3) angular-distance tolerance. The model
enforces 0°–30° drum limits and the fixed-center/rigid-triangle closure on the
home-connected assembly branch. Source scripts explicitly state that passive
joint limits, collisions, and H-axis/platform orientation closure are not
modeled. The dashboard reports passive angles but does not invent or enforce
unspecified passive limits.
