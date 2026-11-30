"""Numerical pure-axis extrema on the home-connected branch (degrees)."""
from functools import lru_cache
import numpy as np
from scipy.optimize import minimize
from home_branch_kinematics import hip_angles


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
