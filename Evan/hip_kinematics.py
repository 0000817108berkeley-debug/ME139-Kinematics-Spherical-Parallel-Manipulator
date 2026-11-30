"""
ME 139 - Capstan-driven spherical hip: forward kinematics, inverse kinematics, Jacobian.

Frame: origin at the ball center, measured in Onshape at the home pose (all thetas = 0).
Every joint axis passes through the origin, so each twist is a pure rotation and
e^(xi*theta) reduces to a rotation matrix about omega (Rodrigues' formula).

Chains (product of exponentials, base -> tip):
    p_H1 = R(w_drum1, th1) @ R(w4, th4) @ p_H1_home
    p_H2 = R(w_drum2, th2) @ R(w5, th5) @ p_H2_home
    p_H3 = R(w_drum3, th3) @ R(w6, th6) @ p_H3_home

FK:  given th1..th3, solve th4..th6 so H1, H2, H3 keep their home spacing (~60*sqrt(3) mm)
     AND their centroid stays at the ball center. (Spacing alone is not enough: at the
     home pose it leaves a fake "hip slides up" direction and Newton blows up.) (Newton-Raphson),
     then build R_hip from the three H points and extract Euler angles.
IK:  given R_hip, each H point is known (R_hip @ p_Hi_home); solve each leg for (th_drum, th_passive).
"""

import numpy as np

# ---------------- Measured CAD data (mm, unit axes) ----------------
W_DRUM = np.array([0.0, 0.0, -1.0])            # all three drums share this axis

W_PASSIVE = np.array([                           # theta4, theta5, theta6 joint axes
    [-0.354,  0.612, 0.707],
    [ 0.707,  0.000, 0.707],
    [-0.354, -0.612, 0.707],
])
W_PASSIVE /= np.linalg.norm(W_PASSIVE, axis=1, keepdims=True)  # clean up rounding

P_H_HOME = np.array([                            # H1, H2, H3 at home
    [-51.962, -30.0, 0.0],
    [  0.0,    60.0, 0.0],
    [ 51.962, -30.0, 0.0],
])

# Rigid hip triangle: each pair keeps its home distance (~103.92 mm = 60*sqrt(3))
PAIRS = [(0, 1), (1, 2), (2, 0)]
SIDES = np.array([np.linalg.norm(P_H_HOME[a] - P_H_HOME[b]) for a, b in PAIRS])


# ---------------- Basic tools ----------------
def rot(w, th):
    """Rotation about unit axis w by angle th (Rodrigues) = e^(w_hat * th)."""
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def h_positions(th):
    """th = [th1..th6] (rad) -> 3x3 array of H1, H2, H3 positions."""
    return np.array([
        rot(W_DRUM, th[i]) @ rot(W_PASSIVE[i], th[i + 3]) @ P_H_HOME[i]
        for i in range(3)
    ])


def frame_from_points(P):
    """Orthonormal frame built from the three H points (centroid sits at the origin)."""
    x = P[0] / np.linalg.norm(P[0])
    z = np.cross(P[0], P[1]); z /= np.linalg.norm(z)
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


F_HOME = frame_from_points(P_H_HOME)


def euler_zyx(R):
    """R = Rz(yaw) Ry(pitch) Rx(roll). Returns (roll, pitch, yaw) in rad.
    Map these to adduction / rotation / flexion to match your hip convention."""
    pitch = -np.arcsin(np.clip(R[2, 0], -1, 1))
    roll = np.arctan2(R[2, 1], R[2, 2])
    yaw = np.arctan2(R[1, 0], R[0, 0])
    return np.array([roll, pitch, yaw])


def R_from_euler_zyx(roll, pitch, yaw):
    return rot([0, 0, 1], yaw) @ rot([0, 1, 0], pitch) @ rot([1, 0, 0], roll)


def wrap(a):
    """Wrap angles to (-pi, pi]."""
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def num_jac(f, x, d=1e-6):
    fx = f(x)
    J = np.zeros((len(fx), len(x)))
    for i in range(len(x)):
        xp = x.copy(); xp[i] += d
        J[:, i] = (f(xp) - fx) / d
    return J


def newton(f, x0, tol=1e-8, iters=50):
    x = np.array(x0, float)
    for _ in range(iters):
        r = f(x)
        if np.linalg.norm(r) < tol:
            return x
        x -= np.linalg.lstsq(num_jac(f, x), r, rcond=None)[0]
    raise RuntimeError(f"Newton did not converge (residual {np.linalg.norm(r):.2e})")


# ---------------- Forward kinematics ----------------
def forward_kinematics(th_drums, th_passive_guess=(0, 0, 0)):
    """Drum angles (rad) -> (R_hip, euler(roll, pitch, yaw), passive angles th4..th6).
    Pass the previous passive solution as the guess to stay on the same assembly branch."""
    th_drums = np.asarray(th_drums, float)

    def residual(tp):
        P = h_positions(np.concatenate([th_drums, tp]))
        sides = np.array([np.linalg.norm(P[a] - P[b]) for a, b in PAIRS]) - SIDES
        centroid = P.mean(axis=0) / 60.0   # must stay at the ball center (scaled to ~mm units)
        return np.concatenate([sides, centroid])

    tp = wrap(newton(residual, th_passive_guess))
    P = h_positions(np.concatenate([th_drums, tp]))
    R_hip = frame_from_points(P) @ F_HOME.T
    return R_hip, euler_zyx(R_hip), tp


# ---------------- Inverse kinematics ----------------
def inverse_kinematics(R_hip, guess=np.zeros(6)):
    """R_hip -> all six angles [th1..th6] (rad). Each leg is solved on its own."""
    target = (R_hip @ P_H_HOME.T).T
    th = np.zeros(6)
    for i in range(3):
        def leg(x, i=i):
            return rot(W_DRUM, x[0]) @ rot(W_PASSIVE[i], x[1]) @ P_H_HOME[i] - target[i]
        th[i], th[i + 3] = newton(leg, [guess[i], guess[i + 3]])
    return wrap(th)


# ---------------- Jacobian: drum rates -> hip angular velocity ----------------
def hip_jacobian(th_drums, th_passive_guess=(0, 0, 0), d=1e-3):
    """3x3 J with omega_hip (rad/s, base frame) = J @ theta_dot_drums. Numerical, like ByteWrist."""
    R0, _, tp = forward_kinematics(th_drums, th_passive_guess)
    J = np.zeros((3, 3))
    for i in range(3):
        th = np.array(th_drums, float); th[i] += d
        R1, _, _ = forward_kinematics(th, tp)
        dR = (R1 @ R0.T - (R1 @ R0.T).T) / 2       # skew part of the small rotation
        J[:, i] = np.array([dR[2, 1], dR[0, 2], dR[1, 0]]) / d
    return J


# ---------------- Checks ----------------
if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True)
    deg = np.degrees

    print("Home pose:")
    R, eul, tp = forward_kinematics([0, 0, 0])
    print("  R_hip =\n", R, "\n  roll/pitch/yaw (deg):", deg(eul))

    print("\nFK test, drums = (-10, 10, 0) deg:")
    R, eul, tp = forward_kinematics(np.radians([-10, 10, 0]))
    print("  passive th4..th6 (deg):", deg(tp))
    print("  roll/pitch/yaw (deg):  ", deg(eul))

    print("\nIK round trip (should return the drum angles above):")
    th = inverse_kinematics(R, np.concatenate([np.radians([-10, 10, 0]), tp]))
    print("  drums (deg):", deg(th[:3]), " passive (deg):", deg(th[3:]))

    print("\nYour note: theta_dot = (-1, 1, 0) should spin the hip about ONE axis:")
    J = hip_jacobian([0, 0, 0])
    print("  J =\n", J)
    print("  omega_hip =", J @ np.array([-1, 1, 0]))
    print("  all drums equal (1,1,1) ->", J @ np.array([1, 1, 1]), "(expect pure z spin)")
    print("  det(J) =", round(np.linalg.det(J), 4), "(near 0 = singular pose)")
