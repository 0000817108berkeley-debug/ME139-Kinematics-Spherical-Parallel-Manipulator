# Historical dashboard handoff

This records the earlier dashboard feature work. The December 3 file
consolidation supersedes its file paths and working-tree/server status; see
[the current repository guide](../README.md). The dashboard feature limitations
and incomplete historical browser verification described below remain relevant.

Temporary stopping point requested by user when usage approaches a limit.
Original checkpoint: `checkpoint/dashboard-before-six-changes-2026-12-01`,
commit `14ffa42e2c9213c7167371ebdddcc0de5293903d`. Worktree was clean initially.
Original source/generated-data ZIPs and original request: `.checkpoints/`.
Changes remain uncommitted; no push/deployment. Do not overwrite this work.

## Implemented

- Latest user direction overrides original tab switching: four permanently
  visible panels in 2x2, FK/IK above intermediate/workspace; full-width page,
  560px minimum desktop plots; mobile stacks. No hidden tabs or switching.
- Intermediate mesh reuses the existing sampled relative-input construction,
  outlined boundary, rounded bounds, exact red FK marker and three red guides.
- Smooth phase-offset FK trajectory; physical drum circles/radii in shared renderer.
- One authoritative FK solve via /api/fk; latest-only request/render queues,
  stale response rejection, wall-clock timing, retries, manual-drag pause.
- Optimized exact closure residual/Jacobian; all branch/numerical tests pass.
- Nine equation renderers grouped under plotting/equations with root wrappers;
  pure IK extraction and shared surface generator. Map: plotting/README.md.
- IK animation/transfer controls, callbacks, timers and state removed.
- 6x3 world geometric manipulator Jacobians next to FK/IK 4x4 transforms,
  calculated from the same solved frames; finite-difference checked at 1e-7.

## Verified

33 Python tests pass; renderer and controller JS suites pass via Node runtime.
Live HTTP: /_dash-layout and assets 200; /api/fk returns 14 traces, exact passive
angles and six Jacobian rows at [10,15,20], [15,26,15], [24,15,7]; feasible IK
[1,1,16] returns verified pose and Jacobian through actual Dash callback.
All 9 old equation plotting entrypoints and independent-frame plotting smoked;
full home workspace reuse-samples render passed.
361-point trajectory: alpha/beta/gamma excursions 14.683653/19.508155/7.459982 deg;
max closure ~7.2e-14 mm; fine-continuation frame agreement ~1.1e-13.
864 surface triangle-centroid samples: max coordinate interpolation error
0.008745 deg; marker never projected. Backend median 7.86 -> 6.41 ms; p95 14.48 -> 9.11 ms (450 updates each; same deterministic workload, sequential runs on this host; not displayed FPS).

## Launch and next step

Launch: `.\.venv-kinematics\Scripts\python.exe -m dashboard.app`
Local URL: http://127.0.0.1:8050 . Server was restarted through that entrypoint
and is left running with live reload (launcher PID 4148; reloader child varies).
Tests: `.\.venv-kinematics\Scripts\python.exe -m unittest discover -s dashboard/tests`
JS: `node dashboard/tests/test_renderer.cjs` and `node dashboard/tests/test_controller.cjs`.
Benchmark: commands and JSON results in dashboard/README.md and validation/.

NEXT UNFINISHED: visually verify actual FK play/pause, dragging, simultaneous
marker motion, camera retention, panel/matrix layout and repeated starts/stops;
measure displayed FPS separately if browser tooling becomes available. Browser
host unavailable. Native accessibility showed all four panels and populated IK
Jacobian; FK fields were empty in that one snapshot (possibly during reload), so
check initial client-controller execution in a fresh reload first. Native clicks
failed with 'coordinate input geometry is unavailable'. A fresh Chrome attempt
was then stopped by Computer Use because it could not establish the current URL
confidently; no UI interaction test was completed. Do not label full six-change
acceptance complete until these checks pass. Original model limitations remain.
