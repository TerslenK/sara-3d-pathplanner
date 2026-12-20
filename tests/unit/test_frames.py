"""Unit tests for coordinate frames, quaternions, 3-2-1 Euler, and NED <-> Three.js."""

from __future__ import annotations

import math

import numpy as np
import pytest

from sara_sim.core.frames import (
    NED_TO_THREE_MATRIX,
    THREE_TO_NED_MATRIX,
    euler_rad_to_quat,
    euler_rad_to_rotation_matrix,
    euler_rate_matrix,
    ned_to_three_quat,
    ned_to_three_rot,
    ned_to_three_vec,
    quat_derivative,
    quat_normalize,
    quat_to_euler_rad,
    quat_to_rotation_matrix,
    skew,
    three_to_ned_quat,
    three_to_ned_rot,
    three_to_ned_vec,
    wrap_angle_deg,
    wrap_angle_rad,
)


def test_ned_to_three_matrix_proper_right_handed_rotation() -> None:
    det = float(np.linalg.det(NED_TO_THREE_MATRIX))
    assert det == pytest.approx(1.0, abs=1e-12)
    assert np.allclose(NED_TO_THREE_MATRIX @ THREE_TO_NED_MATRIX, np.eye(3), atol=1e-12)
    assert np.allclose(NED_TO_THREE_MATRIX.T, THREE_TO_NED_MATRIX, atol=1e-12)

    # Option A mapping: X = x_s, Y_up = -z_s, Z = y_s
    assert np.allclose(ned_to_three_vec(np.array([1.0, 0.0, 0.0])), [1.0, 0.0, 0.0])
    assert np.allclose(ned_to_three_vec(np.array([0.0, 1.0, 0.0])), [0.0, 0.0, 1.0])
    assert np.allclose(ned_to_three_vec(np.array([0.0, 0.0, 1.0])), [0.0, -1.0, 0.0])


def test_ned_three_round_trip_vectors_rotations_quats() -> None:
    rng = np.random.default_rng(42)
    for _ in range(30):
        v_ned = rng.uniform(-50.0, 50.0, size=3)
        assert np.allclose(three_to_ned_vec(ned_to_three_vec(v_ned)), v_ned, atol=1e-12)

        roll = float(rng.uniform(-math.pi, math.pi))
        pitch = float(rng.uniform(-1.3, 1.3))
        yaw = float(rng.uniform(-math.pi, math.pi))
        q_ned = euler_rad_to_quat(roll, pitch, yaw)
        R_ned = quat_to_rotation_matrix(q_ned)

        R_three = ned_to_three_rot(R_ned)
        q_three = ned_to_three_quat(q_ned)
        assert float(np.linalg.det(R_three)) == pytest.approx(1.0, abs=1e-12)
        assert np.allclose(three_to_ned_rot(R_three), R_ned, atol=1e-12)
        assert np.allclose(quat_to_rotation_matrix(q_three), R_three, atol=1e-12)

        q_back = three_to_ned_quat(q_three)
        # Quaternions q and -q represent identical rotations
        assert abs(float(np.dot(q_back, q_ned))) == pytest.approx(1.0, abs=1e-12)


def test_euler_quat_and_rotation_matrix_conventions() -> None:
    # Positive pitch (+30 deg) => nose UP (-z_s in NED)
    theta = math.radians(30.0)
    R_pitch = euler_rad_to_rotation_matrix(0.0, theta, 0.0)
    nose_ned = R_pitch @ np.array([1.0, 0.0, 0.0])
    assert nose_ned[0] == pytest.approx(math.cos(theta), abs=1e-12)
    assert nose_ned[1] == pytest.approx(0.0, abs=1e-12)
    assert nose_ned[2] == pytest.approx(-math.sin(theta), abs=1e-12)

    # Positive yaw (+90 deg) => nose points starboard (+y_s)
    R_yaw = euler_rad_to_rotation_matrix(0.0, 0.0, math.radians(90.0))
    assert np.allclose(R_yaw @ np.array([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0], atol=1e-12)

    # Positive roll (+90 deg) => starboard (+y_b) points down (+z_s)
    R_roll = euler_rad_to_rotation_matrix(math.radians(90.0), 0.0, 0.0)
    assert np.allclose(R_roll @ np.array([0.0, 1.0, 0.0]), [0.0, 0.0, 1.0], atol=1e-12)


@pytest.mark.parametrize(
    ("roll_deg", "pitch_deg", "yaw_deg"),
    [
        (0.0, 0.0, 0.0),
        (15.0, 30.0, -45.0),
        (-35.0, 45.0, 165.0),
        (120.0, -60.0, -170.0),
        (-175.0, 80.0, 90.0),
    ],
)
def test_euler_quat_round_trip(roll_deg: float, pitch_deg: float, yaw_deg: float) -> None:
    r0, p0, y0 = math.radians(roll_deg), math.radians(pitch_deg), math.radians(yaw_deg)
    q = euler_rad_to_quat(r0, p0, y0)
    assert float(np.linalg.norm(q)) == pytest.approx(1.0, abs=1e-12)
    assert np.allclose(
        quat_to_rotation_matrix(q), euler_rad_to_rotation_matrix(r0, p0, y0), atol=1e-12
    )
    r1, p1, y1 = quat_to_euler_rad(q)
    assert wrap_angle_rad(r1 - r0) == pytest.approx(0.0, abs=1e-11)
    assert p1 == pytest.approx(p0, abs=1e-11)
    assert wrap_angle_rad(y1 - y0) == pytest.approx(0.0, abs=1e-11)


def test_quat_kinematics_matches_pure_pitch_rate() -> None:
    # Constant pitch rate q_rate = +0.5 rad/s for 1.0 s -> pitch = +0.5 rad
    q = euler_rad_to_quat(0.0, 0.0, 0.0)
    omega = np.array([0.0, 0.5, 0.0], dtype=np.float64)
    dt = 0.005
    for _ in range(200):
        k1 = quat_derivative(q, omega)
        k2 = quat_derivative(q + 0.5 * dt * k1, omega)
        k3 = quat_derivative(q + 0.5 * dt * k2, omega)
        k4 = quat_derivative(q + dt * k3, omega)
        q = quat_normalize(q + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4))

    roll, pitch, yaw = quat_to_euler_rad(q)
    assert roll == pytest.approx(0.0, abs=1e-10)
    assert pitch == pytest.approx(0.5, abs=1e-10)
    assert yaw == pytest.approx(0.0, abs=1e-10)


def test_skew_and_angle_wrappers_and_euler_rate_matrix() -> None:
    a = np.array([1.2, -3.4, 5.6])
    b = np.array([-2.1, 0.7, 4.3])
    assert np.allclose(skew(a) @ b, np.cross(a, b), atol=1e-12)
    assert np.allclose(skew(a).T, -skew(a), atol=1e-12)
    assert wrap_angle_deg(190.0) == pytest.approx(-170.0)
    assert wrap_angle_deg(-180.0) == pytest.approx(180.0)
    assert np.allclose(euler_rate_matrix(0.0, 0.0), np.eye(3), atol=1e-12)
