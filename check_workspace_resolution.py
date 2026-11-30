"""Compare dense and half-resolution interpolants against independent solves."""
from pathlib import Path
import json
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from home_branch_kinematics import home_branch_pose


def check_resolution():
    folder = Path(__file__).resolve().parent / 'plots'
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


if __name__ == '__main__':
    check_resolution()
