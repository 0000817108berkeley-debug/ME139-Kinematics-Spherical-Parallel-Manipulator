"""Repeatable backend benchmark: python -m dashboard.benchmark --output PATH.

Measures solve/readout, trace generation, and JSON response encoding only. It
does not measure browser frame rate, network round trips, or Plotly rendering.
"""
import argparse
import hashlib
import json
import importlib.abc
import importlib.util
import platform
import sys
import zipfile
from pathlib import Path
from time import perf_counter

import numpy as np
from plotly.utils import PlotlyJSONEncoder


def workload(count=150):
    phase = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False)
    return 15.0 + np.array([9.0, 11.0, 8.0]) * np.sin(
        phase[:, None] + np.array([0.0, 2.0 * np.pi / 3, 4.0 * np.pi / 3])
    )


def timing_summary(values):
    values = np.asarray(values)
    return {"median_ms": float(np.median(values)),
            "p95_ms": float(np.percentile(values, 95))}


def numerical_snapshot():
    from dashboard.model import forward_pose, inverse_pose
    cases = [(0, 0, 0), (30, 30, 30), (0, 30, 0), (30, 0, 30),
             (10, 15, 20), (0.1, 29.9, 15.2), (29.9, 0.1, 17)]
    cases.extend(tuple(row) for row in workload()[::30])
    snapshots = []
    for angles in cases:
        pose = forward_pose(*angles)
        snapshots.append({
            "angles_deg": list(angles), "valid": True,
            "passive_angles_deg": pose["passive_angles_deg"].tolist(),
            "euler_xyz_deg": pose["euler_xyz_deg"].tolist(),
            "max_attachment_error_mm": float(pose["max_attachment_error_mm"]),
            "frames": {key: frame.matrix.tolist() for key, frame in pose["frames"].items()
                       if frame is not None},
        })
    feasibility = []
    for angles in [(-1, 0, 0), (31, 0, 0), (0, 30, 30)]:
        try:
            forward_pose(*angles)
            valid = True
        except (RuntimeError, ValueError, np.linalg.LinAlgError):
            valid = False
        feasibility.append({"kind": "fk", "angles_deg": angles, "valid": valid})
    for angles in [(0, 0, 15), (0, 60, 0), (0, 90, 0)]:
        feasibility.append({"kind": "ik", "angles_deg": angles,
                            "valid": bool(inverse_pose(*angles)["valid"])})
    return snapshots, feasibility


def benchmark(repeats=3, count=150):
    from dashboard.app import _forward_outputs
    from dashboard.model import mechanism_trace_data
    angles = workload(count)
    # Warm dependency imports, Python code paths and allocation pools equally.
    for row in angles[:10]:
        pose = _forward_outputs(*row)[0]
        mechanism_trace_data(pose["frames"])
    runs = []
    payload_bytes = []
    for _ in range(repeats):
        measurements = {key: [] for key in ("solve_readouts", "traces", "json", "total")}
        for row in angles:
            start = perf_counter()
            pose, readout, status, orientation, matrix, pose_data = _forward_outputs(*row)
            solved = perf_counter()
            traces = mechanism_trace_data(pose["frames"])
            traced = perf_counter()
            payload = json.dumps([
                readout, status, orientation, matrix, pose_data,
                {"empty": False, "status": status, "traces": traces,
                 "euler_deg": pose_data["euler_deg"], "animated": True, "tick": 1}
            ], cls=PlotlyJSONEncoder, separators=(",", ":"))
            ended = perf_counter()
            for key, duration in [("solve_readouts", solved-start), ("traces", traced-solved),
                                  ("json", ended-traced), ("total", ended-start)]:
                measurements[key].append(1000.0 * duration)
            payload_bytes.append(len(payload.encode()))
        runs.append(measurements)
    snapshots, feasibility = numerical_snapshot()
    root = Path(__file__).resolve().parents[1]
    source_files = ["dashboard/app.py", "dashboard/model.py", "home_branch_kinematics.py"]
    source_files.extend(str(path.relative_to(root)).replace("\\", "/")
                        for path in sorted((root / "kinematics").glob("*.py")))
    return {
        "scope": "Backend solve + readouts + mechanism trace dictionaries + JSON; not displayed FPS",
        "python": platform.python_version(), "platform": platform.platform(),
        "count_per_run": count, "repeats": repeats, "warmup_count": 10,
        "workload": "q = 15 + [9,11,8] * sin(2*pi*i/N + [0,2*pi/3,4*pi/3]); endpoint excluded",
        "source_sha256": {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                          for name in source_files},
        "runs": [{key: timing_summary(value) for key, value in run.items()} for run in runs],
        "aggregate": {key: timing_summary([v for run in runs for v in run[key]])
                      for key in runs[0]},
        "mean_payload_bytes": float(np.mean(payload_bytes)),
        "poses": snapshots, "feasibility": feasibility,
    }


def compare_numerics(reference, actual):
    for old, new in zip(reference["poses"], actual["poses"]):
        np.testing.assert_allclose(new["angles_deg"], old["angles_deg"], atol=0, rtol=0)
        np.testing.assert_allclose(new["passive_angles_deg"], old["passive_angles_deg"], atol=1e-8, rtol=0)
        for key in old["frames"]:
            np.testing.assert_allclose(new["frames"][key], old["frames"][key], atol=1e-8, rtol=0)
    # JSON stores angle tuples as arrays; compare their serialized values.
    assert json.loads(json.dumps(actual["feasibility"])) == reference["feasibility"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--source-archive", type=Path,
                        help="Load preserved source from a ZIP, retaining data paths in this repository")
    args = parser.parse_args()
    archive = None
    if args.source_archive:
        archive = zipfile.ZipFile(args.source_archive)
        root = Path(__file__).resolve().parents[1]

        class ArchivedSource(importlib.abc.MetaPathFinder, importlib.abc.Loader):
            def find_spec(self, fullname, path=None, target=None):
                name = fullname.replace(".", "/")
                for suffix in (".py", "/__init__.py"):
                    if name + suffix in archive.namelist():
                        spec = importlib.util.spec_from_loader(fullname, self,
                                                              is_package=suffix != ".py")
                        spec.loader_state = name + suffix
                        return spec
                return None

            def create_module(self, spec):
                return None

            def exec_module(self, module):
                source_name = module.__spec__.loader_state
                module.__file__ = str(root / source_name)
                exec(compile(archive.read(source_name), module.__file__, "exec"), module.__dict__)

        sys.meta_path.insert(0, ArchivedSource())
    result = benchmark(repeats=args.repeats)
    if archive:
        result["source_archive"] = str(args.source_archive)
        result["source_sha256"] = {
            name: hashlib.sha256(archive.read(name)).hexdigest()
            for name in result["source_sha256"] if name in archive.namelist()
        }
    if args.compare:
        compare_numerics(json.loads(args.compare.read_text()), result)
        result["numerics_match_reference"] = str(args.compare)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["aggregate"], indent=2))


if __name__ == "__main__":
    main()
