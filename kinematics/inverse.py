"""Analytic, drum-limited IK candidates for the corrected spherical wrist.

Angles use extrinsic world XYZ degrees. Candidates enforce per-leg geometry and
0-30 degree drum limits only; callers must verify their assembly branch with FK.
This numerical module deliberately has no Matplotlib or rendering dependency.
"""
from itertools import product
import numpy as np
from scipy.spatial.transform import Rotation
from .constants import DRUM_HOME_AZIMUTHS_DEG, DRUM_ANGLE_LIMITS_DEG


def inverse_candidates(alpha,beta,gamma):
    angles=np.array([alpha,beta,gamma],float)
    if not np.isfinite(angles).all():
        raise ValueError('Euler angles must be finite degrees.')
    R=Rotation.from_euler('xyz',angles,degrees=True).as_matrix()
    v=np.array([[-np.sqrt(3)/2,-.5,0],[0,1,0],[np.sqrt(3)/2,-.5,0]])
    points=v@R.T
    candidates=[]
    for (X,Y,Z),phi in zip(points,DRUM_HOME_AZIMUTHS_DEG):
        rho=np.hypot(X,Y)
        if rho<1e-14 or abs(Z)>rho+1e-12:
            return []
        delta=np.rad2deg(np.arctan2(Y,X))
        offset=np.rad2deg(np.arccos(np.clip(Z/rho,-1,1)))
        options=[]
        for sign in (-1,1):
            theta=(delta+sign*offset-phi+180)%360-180
            if DRUM_ANGLE_LIMITS_DEG[0]-1e-9<=theta<=DRUM_ANGLE_LIMITS_DEG[1]+1e-9:
                theta=float(np.clip(theta,*DRUM_ANGLE_LIMITS_DEG))
                if not any(abs(theta-other)<1e-9 for other in options): options.append(theta)
        candidates.append(options)
    return [np.array(q) for q in product(*candidates)]

