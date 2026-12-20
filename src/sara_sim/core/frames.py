"""Coordinate frames, quaternion/Euler kinematics, and NED <-> Three.js transforms.

Conventions (TEKNOFEST 2027 Spec Section 1.4):
- Body frame {b}: origin O_b at full-mission C_G; +x_b forward (nose),
  +y_b starboard, +z_b down.
- Field frame {n} (NED): +x_s from shore to open water, +y_s along shore
  (right-hand rule), +z_s depth downward.
- Attitude: 3-2-1 Euler sequence (yaw psi -> pitch theta -> roll phi);
  positive pitch theta is nose UP.
- Quaternions: scalar-first Hamilton unit quaternions q = [w, x, y, z]
  representing R_b^n (body-to-NED rotation).
- Three.js rendering mapping (Option A, det = +1):
  X_three = x_s, Y_three = -z_s, Z_three = y_s.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

GRAVITY_MPS2: float = 9.80665

# Option A right-handed rotation R_x(+90 deg): det = +1, orthogonal.
NED_TO_THREE_MATRIX: NDArray[np.float64] = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)
THREE_TO_NED_MATRIX: NDArray[np.float64] = NED_TO_THREE_MATRIX.T.copy()

# Unit quaternion corresponding to NED_TO_THREE_MATRIX = R_x(+pi/2).
_SQRT2_HALF = math.sqrt(0.5)
NED_TO_THREE_QUAT: NDArray[np.float64] = np.array(
    [_SQRT2_HALF, _SQRT2_HALF, 0.0, 0.0],
    dtype=np.float64,
)


def skew(v: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return 3x3 skew-symmetric matrix S(v) such that S(v) @ w == cross(v, w)."""
    vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
    return np.array(
        [
            [0.0, -vz, vy],
            [vz, 0.0, -vx],
            [-vy, vx, 0.0],
        ],
        dtype=np.float64,
    )


def wrap_angle_rad(angle_rad: float) -> float:
    """Wrap angle in radians into (-pi, pi]."""
    wrapped = (angle_rad + math.pi) % (2.0 * math.pi) - math.pi
    if wrapped <= -math.pi:
        return math.pi
    return float(wrapped)


def wrap_angle_deg(angle_deg: float) -> float:
    """Wrap angle in degrees into (-180, 180]."""
    wrapped = (angle_deg + 180.0) % 360.0 - 180.0
    if wrapped <= -180.0:
        return 180.0
    return float(wrapped)


def quat_normalize(q: NDArray[np.float64]) -> NDArray[np.float64]:
    """Normalize a scalar-first quaternion [w, x, y, z] to unit norm."""
    q_arr = np.asarray(q, dtype=np.float64)
    norm = float(np.linalg.norm(q_arr))
    if norm <= 0.0:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return q_arr / norm


def quat_conjugate(q: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return conjugate (inverse for unit quaternion) of [w, x, y, z]."""
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def quat_multiply(q1: NDArray[np.float64], q2: NDArray[np.float64]) -> NDArray[np.float64]:
    """Hamilton product q1 (*) q2 for scalar-first quaternions [w, x, y, z]."""
    w1, x1, y1, z1 = float(q1[0]), float(q1[1]), float(q1[2]), float(q1[3])
    w2, x2, y2, z2 = float(q2[0]), float(q2[1]), float(q2[2]), float(q2[3])
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def euler_rad_to_quat(roll_rad: float, pitch_rad: float, yaw_rad: float) -> NDArray[np.float64]:
    """Convert 3-2-1 Euler angles (psi, theta, phi) [rad] to unit quaternion [w, x, y, z]."""
    cr = math.cos(0.5 * roll_rad)
    sr = math.sin(0.5 * roll_rad)
    cp = math.cos(0.5 * pitch_rad)
    sp = math.sin(0.5 * pitch_rad)
    cy = math.cos(0.5 * yaw_rad)
    sy = math.sin(0.5 * yaw_rad)

    q = np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        dtype=np.float64,
    )
    return quat_normalize(q)


def quat_to_euler_rad(q: NDArray[np.float64]) -> tuple[float, float, float]:
    """Convert unit quaternion [w, x, y, z] to 3-2-1 Euler (roll_rad, pitch_rad, yaw_rad)."""
    qn = quat_normalize(q)
    w, x, y, z = float(qn[0]), float(qn[1]), float(qn[2]), float(qn[3])

    sinp = 2.0 * (w * y - z * x)
    if sinp >= 1.0:
        pitch_rad = 0.5 * math.pi
    elif sinp <= -1.0:
        pitch_rad = -0.5 * math.pi
    else:
        pitch_rad = math.asin(sinp)

    # Handle gimbal lock gracefully when |sinp| ~ 1
    if abs(sinp) > 1.0 - 1e-10:
        roll_rad = 0.0
        yaw_rad = math.atan2(-2.0 * (x * y - w * z), 1.0 - 2.0 * (x * x + z * z))
    else:
        roll_rad = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
        yaw_rad = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

    return (roll_rad, pitch_rad, yaw_rad)


def quat_to_rotation_matrix(q: NDArray[np.float64]) -> NDArray[np.float64]:
    """Convert unit quaternion [w, x, y, z] to 3x3 body-to-NED rotation matrix R_b^n."""
    qn = quat_normalize(q)
    w, x, y, z = float(qn[0]), float(qn[1]), float(qn[2]), float(qn[3])
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def euler_rad_to_rotation_matrix(
    roll_rad: float, pitch_rad: float, yaw_rad: float
) -> NDArray[np.float64]:
    """Compute 3x3 body-to-NED rotation matrix R_b^n = R_z(yaw) @ R_y(pitch) @ R_x(roll)."""
    cr, sr = math.cos(roll_rad), math.sin(roll_rad)
    cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
    cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)

    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def quat_derivative(
    q: NDArray[np.float64], omega_body_rad_s: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Compute quaternion time derivative dq/dt = 0.5 * q (*) [0, p, q, r]."""
    omega_quat = np.array(
        [0.0, float(omega_body_rad_s[0]), float(omega_body_rad_s[1]), float(omega_body_rad_s[2])],
        dtype=np.float64,
    )
    return 0.5 * quat_multiply(q, omega_quat)


def euler_rate_matrix(roll_rad: float, pitch_rad: float) -> NDArray[np.float64]:
    """Return 3x3 T_Theta mapping body rates [p, q, r] to [phi_dot, theta_dot, psi_dot]."""
    sr = math.sin(roll_rad)
    cr = math.cos(roll_rad)
    cp = math.cos(pitch_rad)
    if abs(cp) < 1e-8:
        cp = math.copysign(1e-8, cp if cp != 0.0 else 1.0)
    tp = math.sin(pitch_rad) / cp
    return np.array(
        [
            [1.0, sr * tp, cr * tp],
            [0.0, cr, -sr],
            [0.0, sr / cp, cr / cp],
        ],
        dtype=np.float64,
    )


def ned_to_three_vec(v_ned: NDArray[np.float64]) -> NDArray[np.float64]:
    """Transform a 3D vector/position from NED (x_s, y_s, z_s) to Three.js (X, Y_up, Z)."""
    v = np.asarray(v_ned, dtype=np.float64)
    return NED_TO_THREE_MATRIX @ v


def three_to_ned_vec(v_three: NDArray[np.float64]) -> NDArray[np.float64]:
    """Transform a 3D vector/position from Three.js (X, Y_up, Z) to NED (x_s, y_s, z_s)."""
    v = np.asarray(v_three, dtype=np.float64)
    return THREE_TO_NED_MATRIX @ v


def ned_to_three_rot(R_b_n: NDArray[np.float64]) -> NDArray[np.float64]:
    """Transform body-to-NED rotation matrix R_b^n to Three.js world rotation matrix."""
    return NED_TO_THREE_MATRIX @ R_b_n @ THREE_TO_NED_MATRIX


def three_to_ned_rot(R_three: NDArray[np.float64]) -> NDArray[np.float64]:
    """Transform Three.js world rotation matrix back to body-to-NED rotation matrix R_b^n."""
    return THREE_TO_NED_MATRIX @ R_three @ NED_TO_THREE_MATRIX


def ned_to_three_quat(q_ned: NDArray[np.float64]) -> NDArray[np.float64]:
    """Transform body-to-NED unit quaternion [w, x, y, z] to Three.js unit quaternion."""
    q_three = quat_multiply(
        quat_multiply(NED_TO_THREE_QUAT, quat_normalize(q_ned)),
        quat_conjugate(NED_TO_THREE_QUAT),
    )
    return quat_normalize(q_three)


def three_to_ned_quat(q_three: NDArray[np.float64]) -> NDArray[np.float64]:
    """Transform Three.js unit quaternion [w, x, y, z] back to body-to-NED unit quaternion."""
    q_ned = quat_multiply(
        quat_multiply(quat_conjugate(NED_TO_THREE_QUAT), quat_normalize(q_three)),
        NED_TO_THREE_QUAT,
    )
    return quat_normalize(q_ned)


def cross3(a: NDArray[np.float64], b: NDArray[np.float64]) -> NDArray[np.float64]:
    """Exact 3D cross product avoiding NumPy 2.x np.cross axis-normalization overhead."""
    ax, ay, az = float(a[0]), float(a[1]), float(a[2])
    bx, by, bz = float(b[0]), float(b[1]), float(b[2])
    return np.array(
        [ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx],
        dtype=np.float64,
    )
