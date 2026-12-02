"""Shared sampled geometry for home-connected workspace visualizations.

The passive-angle image is two dimensional: common drum rotation cancels
from closure, so the independent parameters are theta2-theta1 and
theta3-theta1. Triangulate that domain before mapping to theta4/5/6; a convex
hull in passive space would incorrectly fill a three-dimensional volume.
"""

import numpy as np
from scipy.spatial import Delaunay


def build_intermediate_surface(samples):
    """Build the existing green surface from [q1..q3, q4..q6, alpha..gamma].

    Angles and relative-input coordinates are degrees. Vertices retain the
    signed, unwrapped passive angles of the sampled home-connected branch.
    Repeated relative inputs must agree, rather than silently choosing one
    assembly mode. No FK is performed here.
    """
    samples = np.asarray(samples, dtype=float)
    if samples.ndim != 2 or samples.shape[1] != 9 or not np.isfinite(samples).all():
        raise ValueError("Expected finite workspace samples with nine angle columns")
    if np.any(samples[:, :3] < 0) or np.any(samples[:, :3] > 30):
        raise ValueError("Workspace drum inputs must lie in [0, 30] degrees")
    relative = np.round(samples[:, 1:3] - samples[:, [0]], 10)
    unique, indices, inverse = np.unique(
        relative, axis=0, return_index=True, return_inverse=True
    )
    passive = samples[:, 3:6]
    if not np.allclose(passive, passive[indices][inverse], atol=1e-7, rtol=0):
        raise ValueError("Common-rotation samples disagree on the passive assembly branch")
    if len(unique) < 3 or np.linalg.matrix_rank(unique - unique[0]) != 2:
        raise ValueError("Passive surface requires a two-dimensional relative-input domain")
    triangulation = Delaunay(unique)
    return {
        "passive_angles": passive[indices].copy(),
        "relative_inputs": unique,
        "sample_indices": indices,
        "triangles": triangulation.simplices,
        "triangulation": triangulation,
    }


def interpolate_intermediate_surface(geometry, drum_angles):
    """Linear sampled-surface estimate, for accuracy checks only.

    The dashboard marker uses the actual solved FK angles, never this
    interpolation or a projection onto the mesh.
    """
    angles = np.asarray(drum_angles, dtype=float)
    if angles.shape != (3,) or not np.isfinite(angles).all():
        raise ValueError("Expected three finite drum angles")
    relative = angles[1:] - angles[0]
    triangulation = geometry["triangulation"]
    simplex = int(triangulation.find_simplex(relative, tol=1e-10))
    if simplex < 0:
        raise ValueError("Drum angle differences are outside the sampled surface")
    transform = triangulation.transform[simplex]
    first_weights = transform[:2] @ (relative - transform[2])
    weights = np.r_[first_weights, 1.0 - first_weights.sum()]
    return weights @ geometry["passive_angles"][triangulation.simplices[simplex]]
