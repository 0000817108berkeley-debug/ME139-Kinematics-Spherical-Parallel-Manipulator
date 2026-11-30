"""Search for a long Euler-coordinate chord through the zero-tilt axis.

Gamma is constant along the chord, not necessarily zero. A straight Euler
segment is not generally a fixed-axis rotation or an SO(3) geodesic.
The multistart search is numerical, not a global optimality certificate.
"""
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import minimize, least_squares
from home_branch_kinematics import hip_angles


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


if __name__=='__main__':
    folder=Path(__file__).resolve().parent/'plots'
    data=np.loadtxt(folder/'home_branch_workspace_samples.csv',delimiter=',',skiprows=1)
    report=find_constant_yaw_chord(data[:,:3],data[:,6:9])
    (folder/'constant_yaw_chord.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='joint_path_deg'},indent=2))
