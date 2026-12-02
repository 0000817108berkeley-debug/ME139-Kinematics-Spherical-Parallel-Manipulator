"""Deterministic FK → IK → FK validation over a bounded input-space grid."""

from itertools import product

import numpy as np

from dashboard.model import IK_TOLERANCE_DEG, forward_pose, inverse_pose


def verify():
    axis = (0.0, 1.0, 15.0, 29.0, 30.0)
    grid = list(product(axis, repeat=3))
    random = np.random.default_rng(139).uniform(0.0, 30.0, size=(36, 3))
    cases = [np.asarray(q, dtype=float) for q in grid]
    cases.extend(random)
    worst_error = 0.0
    for index, angles in enumerate(cases, start=1):
        pose = forward_pose(*angles)
        result = inverse_pose(*pose["euler_xyz_deg"], previous_angles=angles)
        if not result["valid"]:
            raise AssertionError(
                f"Round trip {index}/{len(cases)} failed at {angles}: {result['message']}"
            )
        error = float(result["orientation_error_deg"])
        if error > IK_TOLERANCE_DEG:
            raise AssertionError(
                f"Round trip {index}/{len(cases)} error {error:.6f}° exceeds tolerance"
            )
        worst_error = max(worst_error, error)
    return {
        "tested": len(cases),
        "passed": len(cases),
        "worst_so3_error_deg": worst_error,
        "tolerance_deg": IK_TOLERANCE_DEG,
        "grid_axis_deg": list(axis),
        "random_seed": 139,
        "includes_near_limit_inputs": True,
    }


if __name__ == "__main__":
    print(verify())
