# Spherical wrist dashboard

Run from the repository root:

```powershell
.\.venv-kinematics\Scripts\python.exe -m dashboard.app
```

Open http://127.0.0.1:8050 . Local-only server with live reload.
Install all dependencies using the root `requirements.txt`; the duplicate
dashboard requirements file has been consolidated into it.

All four views are permanently mounted in a 2x2 grid (one column on narrow
screens): FK, IK, intermediate joint space, and orientation workspace. Large
plot heights are retained; the page can scroll vertically. Shared drum sliders
and Animate FK remain above the grid. Dragging a drum slider pauses motion.
Drag inside any plot to orbit; use the wheel to zoom, including during animation.
The renderer retains the camera throughout coordinate updates. While a plot is
being manipulated, its coordinate redraws are capped at 10 Hz to leave time for
camera input; other plots and the animation clock keep their normal cadence.
Scene reconstruction (frame toggles or a new workspace slice) waits until the
gesture ends. Ordinary mechanism and marker animation continues during a drag.

The intermediate explorer reuses the actual green home-branch surface (469
vertices, 864 triangles), outlines its sampled boundary, and draws a red marker
plus three guides through the exact solved theta4/theta5/theta6 configuration.
The orientation workspace shows the same FK configuration in alpha/beta/gamma.
Static meshes are reused; ordinary motion updates only marker/guide coordinates.
Drum circles and gold radii use the physical drum transform exactly once.

FK animation uses an 18-second phase-offset sinusoidal loop and a 2.4-second C1
entry blend from the current pose. Verified unwrapped peak-to-peak excursions:
alpha 14.683653 degrees; beta 19.508155 degrees; gamma 7.459982 degrees.
The controller permits one FK request at a time, discards superseded responses,
and uses elapsed clock time. One authoritative solve supplies all FK views.
IK retains target sliders and numerical verification; animation/transfer controls
and their timers/state were removed.

Each FK/IK transform is paired with a 6x3 geometric manipulator Jacobian at the
hip origin, expressed in world S. Rows are [vx,vy,vz,wx,wy,wz]; columns correspond
to actuator rates in rad/s. Linear velocity units are mm/s, angular units rad/s.
The fixed hip center gives zero linear rows. The angular block is obtained by
differentiating the solved linkage closure, without extra FK solves or Euler
angle derivatives. Singular/inconsistent velocity closures are reported.
The adjacent 3x3 inverse angular Jacobian maps world angular velocity to drum
rates. This inverts the angular block, since the full 6x3 geometric matrix is
rectangular. Singular or excessively ill-conditioned inverses are withheld.
Transforms, output angles, and both Jacobians are visible above the FK/IK plots
and populated from the verified home pose before browser hydration.

## Checks and recovery

```powershell
.\.venv-kinematics\Scripts\python.exe -m unittest discover -s dashboard/tests
node dashboard/tests/test_renderer.cjs
node dashboard/tests/test_controller.cjs
.\.venv-kinematics\Scripts\python.exe -m dashboard.benchmark --output dashboard/validation/after.json --compare dashboard/validation/baseline-repeat.json
```

48 Python tests and both JavaScript regression suites passed after file consolidation. Node is not on
this shell's PATH; the JS checks were executed using the connected Node runtime.
The JS suites exercise all four graphs during pointer/wheel gestures, camera
preservation, latest-only rendering, release outside the canvas, frame toggles,
slice changes, and the controller's single request loop using mocked Plotly.
Actual browser interaction verification is distinct; see HANDOFF.md.

The December 3 file consolidation reduced project files from 115 to 66
(Python files: 77 to 29). One former test solely checking removed compatibility
aliases was retired; numerical and dashboard behavior checks remain. All 21
pre/post output fingerprints matched exactly: initial layout, callback graph,
FK/IK readouts and traces, invalid-pose outputs, and workspace slices. Live
loopback HTTP checks passed for the page, layout, callback definitions, JS/CSS
assets, and FK API. The benchmark also matched the preserved numerical results.
The app entry point, layout, and browser assets were unchanged.

The original optimization measured median 7.86 -> 6.41 ms and p95 14.48 -> 9.11 ms.
The December 2 consolidation comparison, including the newer inverse-Jacobian
readouts, measured median 17.02 -> 17.27 ms and p95 21.57 -> 21.30 ms. Both pairs
used 450 updates each with an identical workload within the pair, sequentially
on this host. These are backend solve/readout/trace/JSON timings, not displayed
FPS; do not compare absolute values across the two feature sets and sessions.
The consolidation's transforms, passive angles, and feasibility results match
its preserved source checkpoint. Full records are in
`validation/pre-consolidation-2026-12-02.json` and
`validation/post-consolidation-2026-12-02.json`.

Consolidated plotting commands (the old root launchers were removed): [plotting README](../plotting/README.md).
Backend geometry, classes, workspace diagnostics, and solver map: [kinematics README](../kinematics/README.md).
The checkpoint is Git tag `checkpoint/dashboard-before-six-changes-2026-12-01`
at original commit `14ffa42`. Source and generated-data ZIPs are in `.checkpoints/`.
An additional snapshot before the final reorganization is
`.checkpoints/before-final-consolidation-2026-12-02.zip`.
To review the original safely, preserve current changes first, then create a
separate worktree at that tag; do not reset the current working tree blindly.

Model limitations remain unchanged: no collision/passive limits or H-axis
orientation closure; sampled surfaces do not certify continuous reachability.
