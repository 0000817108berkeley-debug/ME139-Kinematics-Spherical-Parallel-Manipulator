"""Sampled workspace geometry and numerical reachability diagnostics.

The passive-angle image is two dimensional: common drum rotation cancels
from closure, so the independent parameters are theta2-theta1 and
theta3-theta1. Triangulate that domain before mapping to theta4/5/6; a convex
hull in passive space would incorrectly fill a three-dimensional volume.

Run diagnostics with ``python -m kinematics.workspace --help``. Importing this
module does not load samples, run searches, or write reports.
"""
import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import minimize, least_squares
from scipy.spatial import Delaunay

from .home import hip_angles, home_branch_pose


# Shared triangulation and interpolation for standalone plots and dashboard.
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


# Numerical pure-axis extrema on the home-connected branch (degrees).
def orientation_axis_limits():
    @lru_cache(maxsize=4096)
    def evaluate(q):
        return hip_angles(*q)

    def angles(q):
        return evaluate(tuple(np.clip(q,0,30)))

    result = {}
    for axis,name in enumerate(('alpha','beta','gamma')):
        other = [i for i in range(3) if i != axis]
        endpoints=[]
        for sign in (1,-1):
            candidates=[]
            for start in (np.zeros(3),np.full(3,15.),np.full(3,30.)):
                fit=minimize(lambda q:sign*angles(q)[axis],start,
                             method='SLSQP',bounds=[(0,30)]*3,
                             constraints={'type':'eq','fun':lambda q:angles(q)[other]},
                             options={'ftol':1e-10,'maxiter':100})
                euler=angles(fit.x)
                if fit.success and np.max(np.abs(euler[other]))<1e-7:
                    candidates.append((sign*euler[axis],fit.x,euler))
            if not candidates: raise RuntimeError(f'No converged pure-{name} extremum')
            _,q,euler=min(candidates,key=lambda item:item[0])
            endpoints.append({'angle_deg':float(euler[axis]),'drums_deg':q.tolist(),
                              'euler_deg':euler.tolist()})
        result[name]=endpoints
        print('Pure-axis limits:',name,endpoints,flush=True)
    return result


# Search for a long Euler-coordinate chord through the zero-tilt axis.
# Gamma is constant along the chord, not necessarily zero. A straight Euler
# segment is not generally a fixed-axis rotation or an SO(3) geodesic.
# The multistart search is numerical, not a global optimality certificate.
def find_constant_yaw_chord(q, euler):
    grid=np.unique(q[:,0]); n=len(grid)
    interp=RegularGridInterpolator((grid,)*3,euler.reshape(n,n,n,3))
    @lru_cache(maxsize=12000)
    def exact(q):
        return hip_angles(*q)
    def exact_map(q):
        return exact(tuple(np.clip(q,0,30)))
    def solve(start, mapping):
        def ends(x): return mapping(x[:3]),mapping(x[3:])
        def objective(x):
            a,b=ends(x)
            return -np.sum((a[:2]-b[:2])**2)/900.
        def equality(x):
            a,b=ends(x)
            return [(a[2]-b[2])/30.,(a[0]*b[1]-a[1]*b[0])/900.]
        def opposite(x):
            a,b=ends(x)
            return -a[:2]@b[:2]/900.
        fit=minimize(objective,start,method='SLSQP',bounds=[(0,30)]*6,
                     constraints=[{'type':'eq','fun':equality},
                                  {'type':'ineq','fun':opposite}],
                     options={'ftol':1e-11,'maxiter':150})
        if not fit.success or np.max(np.abs(equality(fit.x)))>1e-7 or opposite(fit.x)<-1e-7:
            return None
        return fit
    candidates=[]
    for start in np.random.default_rng(139).uniform(0,30,(36,6)):
        fit=solve(start,lambda x:interp(x).reshape(3))
        if fit is not None: candidates.append(fit)
    if not candidates: raise RuntimeError('No constant-yaw chord candidate found')
    candidates.sort(key=lambda fit:fit.fun)
    refined=[]
    for fit in candidates[:4]:
        result=solve(fit.x,exact_map)
        if result is not None: refined.append(result)
    if not refined: raise RuntimeError('Exact chord refinement failed')
    best=min(refined,key=lambda fit:fit.fun)
    a,b=exact_map(best.x[:3]),exact_map(best.x[3:])
    # Verify interior reachability against full closure, not a convex hull.
    max_error=0.; joint_path=[]
    for t in np.linspace(0,1,41):
        target=(1-t)*a+t*b
        guess=(1-t)*best.x[:3]+t*best.x[3:]
        fit=least_squares(lambda x:exact_map(x)-target,np.clip(guess,1e-10,30-1e-10),
                          bounds=(0,30),xtol=1e-11,ftol=1e-11,gtol=1e-11)
        error=float(np.max(np.abs(exact_map(fit.x)-target)))
        max_error=max(max_error,error); joint_path.append(fit.x.tolist())
    if max_error>1e-6: raise RuntimeError(f'Chord interior failed reachability: {max_error}')
    tilt=lambda p:float(np.rad2deg(np.arccos(np.clip(np.cos(np.deg2rad(p[0]))*np.cos(np.deg2rad(p[1])),-1,1))))
    report={'gamma_deg':float((a[2]+b[2])/2),'endpoints_euler_deg':[a.tolist(),b.tolist()],
            'endpoints_drums_deg':[best.x[:3].tolist(),best.x[3:].tolist()],
            'euler_segment_length_deg':float(np.linalg.norm(a[:2]-b[:2])),
            'endpoint_tilts_from_world_z_deg':[tilt(a),tilt(b)],
            'interior_validation_points':41,'maximum_euler_validation_error_deg':max_error,
            'joint_path_deg':joint_path,
            'method':'36 interpolated multistarts, 4 full-closure refinements; longest found through zero tilt, not certified global maximum'}
    return report


# Compare dense and half-resolution interpolants against independent solves.
def check_resolution():
    folder = Path(__file__).resolve().parents[1] / 'plots'
    data = np.loadtxt(folder/'home_branch_workspace_samples.csv', delimiter=',', skiprows=1)
    axis = np.unique(data[:,0]); n = len(axis)
    values = data[:,3:].reshape(n,n,n,6)
    probes = np.random.default_rng(139).uniform(0,30,(40,3))
    # Include points on each mapped boundary face.
    for i in range(24):
        probes[i,i%3] = 30.*((i//3)%2)
    truth = []
    for q in probes:
        solved = home_branch_pose(*q)
        truth.append(np.r_[solved['passive_angles_deg'],solved['euler_xyz_deg']])
    truth = np.array(truth)
    report = {}
    for stride in (2,1):
        if (n-1)%stride: continue
        grid = axis[::stride]
        interp = RegularGridInterpolator((grid,)*3,values[::stride,::stride,::stride])
        errors = interp(probes)-truth
        report[str(len(grid))+'_per_axis'] = {
            'passive_max_component_error_deg':float(np.max(np.abs(errors[:,:3]))),
            'euler_max_component_error_deg':float(np.max(np.abs(errors[:,3:])))}
    report['validation_points'] = len(probes)
    (folder/'workspace_resolution_check.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


def main(argv=None):
    """Run the original standalone diagnostics with repository-level data paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("axis-limits", help="Find pure-axis orientation extrema")
    commands.add_parser("yaw-chord", help="Find and verify a constant-yaw Euler chord")
    commands.add_parser("resolution", help="Compare cached-grid interpolation resolutions")
    args = parser.parse_args(argv)
    if args.command == "axis-limits":
        orientation_axis_limits()
    elif args.command == "yaw-chord":
        folder = Path(__file__).resolve().parents[1] / 'plots'
        data = np.loadtxt(folder/'home_branch_workspace_samples.csv', delimiter=',', skiprows=1)
        report = find_constant_yaw_chord(data[:, :3], data[:, 6:9])
        (folder/'constant_yaw_chord.json').write_text(json.dumps(report, indent=2))
        print(json.dumps({k: v for k, v in report.items() if k != 'joint_path_deg'}, indent=2))
    else:
        check_resolution()


if __name__ == '__main__':
    main()
