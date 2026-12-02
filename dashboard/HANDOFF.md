# Dashboard handoff

## Completed

- Initial worktree was clean; original files are untouched.
- Traced drum inputs through `home_branch_pose`, constrained closure, the
  world-from-hip transform, and the workspace plotting convention.
- Confirmed extrinsic world XYZ α/β/γ in degrees and the [0°, 30°] active
  drum range. The existing passive-angle/collision model has no specified
  limits; the dashboard documents this rather than inferring limits.
- Added a local Dash interface, model adapter, cached workspace explorer,
  tests, launch instructions, and dashboard-only dependency manifest.
- Updated the dashboard to show FK, IK, and workspace views together on one
  responsive page; no original project files were modified.
- Replaced the workspace point cloud with a translucent purple mesh of the
  repository-mapped input-cube faces, plus mapped boundary curves and selected
  and thickness-bound γ-slice contours.
- Added FK and IK play/pause animation controls. Both update the sliders and
  plots through callbacks along drum-limit-compliant paths.
- Increased all angle sliders to 0.01° increments. FK/IK animation targets
  update every 80 ms, easing from the current pose before following verified
  paths.
- Consolidated frame axes and origins into 12 plot traces (from 48) and patch
  only changing mechanism coordinates for ordinary manual updates. Animation
  uses client-side `Plotly.restyle` instead of full-figure transitions; the
  workspace marker is throttled during motion and synchronized on pause.
- Moved the workspace legend below the chart, matching the FK/IK plot layout
  and preserving the full plot width.
- Compressed FK/IK slider spacing and highlighted the FK orientation/transform
  and IK solved angles/achieved orientation/transform in distinct bold result
  cells.
- Reduced slider track and handle dimensions and increased plot height to a
  560 px minimum. Plotly orbit, pan, and scroll zoom remain enabled.
- Enlarged mechanism coordinate frames and added a shared on/off toggle.
- Updated README launch and interaction instructions.

## Verification state

- Dashboard dependencies installed in `.venv-kinematics`; the documented
  `python -m dashboard.app` entry point has served HTTP 200 at
  `127.0.0.1:8050`.
- Twelve focused unit tests pass. They compare all original drum, joint, H, and
  hip transforms at home and multiple feasible configurations, and exercise
  plotted frame-axis geometry, transfer, invalid output clearing, wrap handling,
  and workspace callbacks.
- FK → IK → FK validation: 161/161 pass on a deterministic grid plus seeded
  random inputs, including near-limit values. Worst SO(3) error:
  `6.96e-14°`; acceptance tolerance is `0.05°`.
- Browser checks: nonzero FK sliders (10°, 15°, 20°), FK-to-IK transfer,
  changed IK target (15.5° yaw gives 10.5°, 15.5°, 20.5°), γ=20° workspace
  slice (272 cached samples), and an unreachable α=20° target that clears
  stale pose data. Rotating the mechanism plot then dragging an FK slider
  preserved its camera (zero measured component change).
- Fresh-browser checks: the dashboard renders all three view cards; slider
  increments are 0.01°, track/handle render at 4/12 px, and the plot height is
  560 px at the tested viewport. At the 80 ms animation interval, FK produced
  24 distinct readouts/matrices and 22 distinct mechanism plot states in 30
  samples over 3.34 s; IK produced 26 distinct readouts/matrices/plot states
  in 30 samples over 3.37 s. Both paused stably without a growing callback
  backlog. The transferred FK pose was reproduced by IK with 0.000000° SO(3)
  error.
- Browser test of an unreachable combined α/β target cleared the IK plot,
  solved angles, achieved orientation, and transform; transferring the current
  FK orientation restored a verified solution. The γ workspace slider changed
  the plotted slice and sample count; the frame toggle changed the mechanism
  plot from 12 traces to 4.
- Browser orbit drag changed the FK camera eye from `(1.6, 1.6, 1.1)` to
  `(0.109, -2.503, 0.234)`. Scroll zoom further changed it to
  `(0.031, -0.712, 0.067)`.
- Pylance diagnostics are clear for dashboard source and tests. The original
  repository files remain unchanged.
- Workspace callback renders a mesh plus 12 mapped boundary curves, the
  selected γ contour and both thickness bounds; at γ=15° it reports 371
  cached orientations in the slice band.
- Browser geometry check confirmed the workspace canvas spans the full 643 px
  plot width, with its horizontal 469 px legend below the scene instead of
  reserving a right-side column.
- After the compact-control/result-cell styling update, all nine focused tests
  pass, Pylance reports no `app.py` diagnostics, and `git diff --check` passes.
- Browser verification of the latest styling: FK/IK slider tracks render at
  14 px versus 20 px for the unchanged workspace slider, and compact control
  blocks are about 10 px shorter. All five FK/IK result values are in distinct
  result cells and render with bold font weight 700.
- With the live dashboard, moving FK θ₁ to 9.97° updated the closure status,
  orientation, and transform; transferring that pose to IK reproduced the
  achieved orientation with 0.000000° SO(3) error.

## Model limitation

The source model specifies no passive-joint limits, collision checks, or
H-axis/platform orientation closure. These are disclosed in the UI rather than
invented. Workspace bounds remain finite samples, not a certified continuum.
