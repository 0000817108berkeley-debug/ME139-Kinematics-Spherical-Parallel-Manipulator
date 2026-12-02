"""Exact algebraic closure in Cayley coordinates; numerical home-root evaluation.

The corrected concurrent joint axes imply w_i.T @ R @ v_i = 0.
Here w_i=(-cos(phi_i+theta_i),-sin(phi_i+theta_i),1), and the
home platform unit radii are (-sqrt(3)/2,-1/2,0), (0,1,0),
(sqrt(3)/2,-1/2,0). Substituting the Cayley rotation cancels its
positive denominator and gives three quadratic equations. No fitted
coefficients or passive angles are used. The chart excludes 180-degree
rotations; branch tracking raises on failed or discontinuous roots.
"""
import numpy as np
from scipy.optimize import root
from .constants import DRUM_HOME_AZIMUTHS_DEG, DRUM_ANGLE_LIMITS_DEG, HIP_CENTER_MM


def closure(xyz, q):
    x,y,z=xyz
    c=np.cos(np.deg2rad(np.asarray(q)+DRUM_HOME_AZIMUTHS_DEG))
    s=np.sin(np.deg2rad(np.asarray(q)+DRUM_HOME_AZIMUTHS_DEG))
    r=np.sqrt(3)
    A=1+x*x-y*y-z*z; E=1-x*x+y*y-z*z
    return np.array([
        c[0]*(r*A+2*(x*y-z))+s[0]*(2*r*(x*y+z)+E)-2*r*(x*z-y)-2*(y*z+x),
        -2*c[1]*(x*y-z)-s[1]*E+2*(y*z+x),
        c[2]*(-r*A+2*(x*y-z))+s[2]*(-2*r*(x*y+z)+E)+2*r*(x*z-y)-2*(y*z+x)])


def cayley_rotation(xyz):
    x,y,z=xyz
    return np.array([[1+x*x-y*y-z*z,2*(x*y-z),2*(x*z+y)],
                     [2*(x*y+z),1-x*x+y*y-z*z,2*(y*z-x)],
                     [2*(x*z-y),2*(y*z+x),1-x*x-y*y+z*z]])/(1+x*x+y*y+z*z)


def exact_hip_pose(theta1,theta2,theta3,step_degrees=1.):
    q=np.asarray([theta1,theta2,theta3],dtype=float)
    if not np.isfinite(q).all() or np.any(q<DRUM_ANGLE_LIMITS_DEG[0]) or np.any(q>DRUM_ANGLE_LIMITS_DEG[1]):
        raise ValueError('Inputs must be finite degrees in [0,30].')
    if not np.isfinite(step_degrees) or step_degrees<=0:
        raise ValueError('step_degrees must be positive and finite.')
    xyz=np.zeros(3)
    count=max(1,int(np.ceil(q.max()/step_degrees)))
    for t in np.linspace(0,1,count+1)[1:]:
        fit=root(closure,xyz,args=(t*q,),tol=1e-11)
        if not np.isfinite(fit.x).all() or np.max(abs(closure(fit.x,t*q)))>1e-10:
            raise RuntimeError('Home-root continuation failed.')
        if np.linalg.norm(fit.x-xyz)>.1:
            raise RuntimeError('Root jump: decrease continuation step.')
        xyz=fit.x
    R=cayley_rotation(xyz)
    if R[2,2]<=0:
        raise RuntimeError('Home branch no longer has an upward normal.')
    x,y,z=xyz
    angles=np.rad2deg([np.arctan2(2*(y*z+x),1-x*x-y*y+z*z),
                      np.arctan2(2*(y-x*z),np.hypot(1+x*x-y*y-z*z,2*(x*y+z))),
                      np.arctan2(2*(x*y+z),1+x*x-y*y-z*z)])
    g=np.eye(4); g[:3,:3]=R; g[:3,3]=HIP_CENTER_MM
    return g,angles,xyz
