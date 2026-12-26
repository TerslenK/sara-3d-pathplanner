"""Unit & end-to-end tests for Real-World Field Physics and USB-Serial/UDP HIL Bridge."""

from __future__ import annotations

import math
import threading
from pathlib import Path

import numpy as np
import pytest

from sara_sim.config import (
    load_competition_rules,
    load_mission_config,
    load_sensor_suite_config,
    load_vehicle_config,
)
from sara_sim.config.schemas import EnvironmentConfig, SensorPluginConfig
from sara_sim.core.frames import GRAVITY_MPS2, euler_rad_to_quat
from sara_sim.core.types import (
    ActuatorCmd,
    EnvironmentState,
    FSMState,
    PayloadState,
    SensorFrame,
    VehicleState,
    VehicleState3DOF,
)
from sara_sim.gnc import ErrorStateEKF, GNCStack
from sara_sim.hil import (
    ActuatorPacket,
    HILSimulationRunner,
    SensorPacket,
    UdpHILTransport,
    actuator_cmd_to_packet,
    create_inmemory_transport_pair,
    packet_to_actuator_cmd,
    packet_to_sensor_frame,
    parse_hil_line,
    sensor_frame_to_packet,
    serialize_hil_packet,
)
from sara_sim.physics import EnvironmentModel, Plant3DOF, Plant6DOF
from sara_sim.physics.actuators import ActuatorModel, symmetric_elevator_fins_rad
from sara_sim.planning import MissionPlan
from sara_sim.sensors.base import SensorContext
from sara_sim.sensors.imu import ImuAhrsSensor
from sara_sim.sensors.pressure import PressureDepthSensor
from sara_sim.simulation import SimulationRunner

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_battery_sag_esc_deadband_and_swirl_physics() -> None:
    base = load_vehicle_config(REPO_ROOT / "configs/vehicles/default_sara.yaml")
    veh = base.model_copy(
        update={
            "propulsion": base.propulsion.model_copy(
                update={
                    "esc_deadband_rpm": 120.0,
                    "nominal_bus_voltage_v": 16.4,
                    "enable_voltage_coupling": True,
                    "swirl_inflow_factor": 0.20,
                }
            )
        }
    )

    act = ActuatorModel(veh, dt_delay_ref_s=0.005)
    act.reset()

    # Command inside ESC deadband stays at zero RPM
    for _ in range(40):
        act.step_dynamics(ActuatorCmd(prop_rpm_cmd=90.0), 0.005, bus_voltage_v=16.4)
    assert act.prop_rpm == pytest.approx(0.0, abs=1e-9)

    # Full throttle at nominal 16.4 V vs sagged 12.3 V (0.75x)
    for _ in range(400):
        act.step_dynamics(
            ActuatorCmd(prop_rpm_cmd=veh.propulsion.max_rpm), 0.005, bus_voltage_v=16.4
        )
    rpm_full = act.prop_rpm
    t_full, _ = act.propeller_wrench(u_rel_mps=1.5, rho_kg_m3=1025.0)

    for _ in range(400):
        act.step_dynamics(
            ActuatorCmd(prop_rpm_cmd=veh.propulsion.max_rpm), 0.005, bus_voltage_v=12.3
        )
    rpm_sag = act.prop_rpm
    t_sag, _ = act.propeller_wrench(u_rel_mps=1.5, rho_kg_m3=1025.0)

    assert rpm_sag == pytest.approx(0.75 * rpm_full, rel=0.02)
    assert t_sag < 0.65 * t_full

    # Propeller swirl recovery imparts counter-roll moment on neutral fins in 6-DOF,
    # and is zeroed when include_roll_torque=False (preserving 3-DOF vertical symmetry)
    nu_r = np.array([1.5, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    st_6 = act.evaluate_state(nu_r, rho_kg_m3=1025.0, include_roll_torque=True)
    st_3 = act.evaluate_state(nu_r, rho_kg_m3=1025.0, include_roll_torque=False)

    assert st_6.prop_roll_torque_nm < 0.0  # Right-hand prop imparts -K reaction torque
    assert st_6.fin_moments_body_nm[0] > 0.0  # Swirl recovery opposes reaction roll torque
    assert st_3.fin_moments_body_nm[0] == pytest.approx(0.0, abs=1e-12)


def test_fin_hinge_moment_servo_torque_backlash_and_trim_bias() -> None:
    base = load_vehicle_config(REPO_ROOT / "configs/vehicles/default_sara.yaml")
    veh = base.model_copy(
        update={
            "fins": base.fins.model_copy(
                update={
                    "servo_max_torque_nm": 0.20,
                    "servo_backlash_deg": 2.0,
                    "servo_delay_s": 0.0,
                    "servo_time_constant_s": 0.01,
                    "fin_trim_bias_deg": (1.5, 1.0, -0.5, 0.8),
                    "body_interference_factor": 1.25,
                }
            )
        }
    )

    act = ActuatorModel(veh, dt_delay_ref_s=0.005)
    act.reset()

    # 1. Backlash deadzone: commanding +0.6 deg (< half_play = 1.0 deg) moves blade by 0 deg
    cmd_small = ActuatorCmd(fin_deflections_cmd_rad=np.full(4, math.radians(0.6)))
    for _ in range(40):
        act.step_dynamics(cmd_small, 0.005)
    assert np.allclose(act.fin_deflections_rad, 0.0, atol=1e-9)

    # Commanding +6.0 deg drives blade to ~5.0 deg (shaft - half_play)
    cmd_med = ActuatorCmd(fin_deflections_cmd_rad=np.full(4, math.radians(6.0)))
    for _ in range(100):
        act.step_dynamics(cmd_med, 0.005)
    assert np.allclose(np.degrees(act.fin_deflections_rad), 5.0, atol=0.15)

    # 2. Hydrodynamic hinge moment opposes positive deflection
    nu_fast = np.array([2.5, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    st = act.evaluate_state(nu_fast, rho_kg_m3=1025.0)
    assert np.all(st.fin_hinge_moments_nm < -1e-4)

    # 3. Over-torque blowback: applying hinge moment > servo_max_torque pushes fin back
    before_deg = float(np.degrees(act.fin_deflections_rad[0]))
    overload_hinge = np.full(4, -0.50, dtype=np.float64)  # 2.5x servo stall torque
    for _ in range(20):
        act.step_dynamics(cmd_med, 0.005, hinge_moments_nm=overload_hinge)
    after_deg = float(np.degrees(act.fin_deflections_rad[0]))
    assert after_deg < before_deg - 2.0

    # 4. Trim bias generates non-zero fin forces/moments even at zero blade deflection
    act.reset()
    st_zero = act.evaluate_state(nu_fast, rho_kg_m3=1025.0)
    assert np.linalg.norm(st_zero.fin_moments_body_nm) > 0.05

    # 5. Body interference amplifies heave crossflow fin lift
    veh_no_int = base.model_copy(
        update={"fins": base.fins.model_copy(update={"body_interference_factor": 1.0})}
    )
    veh_hi_int = base.model_copy(
        update={"fins": base.fins.model_copy(update={"body_interference_factor": 1.3})}
    )
    nu_heave = np.array([2.0, 0.0, 0.4, 0.0, 0.0, 0.0], dtype=np.float64)
    f_lo, _ = ActuatorModel(veh_no_int).fin_wrench(nu_heave, 1025.0)
    f_hi, _ = ActuatorModel(veh_hi_int).fin_wrench(nu_heave, 1025.0)
    assert abs(float(f_hi[2])) > abs(float(f_lo[2])) * 1.15


def test_nose_tube_free_flooding_and_exact_3dof_6dof_parity() -> None:
    base = load_vehicle_config(REPO_ROOT / "configs/vehicles/default_sara.yaml")
    veh = base.model_copy(
        update={
            "fins": base.fins.model_copy(
                update={
                    "body_interference_factor": 1.2,
                    "servo_max_torque_nm": 0.45,
                }
            ),
            "payload": base.payload.model_copy(
                update={
                    "tube_flood_water_mass_kg": 0.40,
                    "tube_flood_time_constant_s": 0.25,
                    "tube_flood_cg_b_m": (0.36, 0.0, 0.0),
                }
            ),
        }
    )

    p6 = Plant6DOF(veh, EnvironmentModel(EnvironmentConfig()))
    p3 = Plant3DOF(veh, EnvironmentModel(EnvironmentConfig()))
    elev_rad = math.radians(6.0)
    p6.reset(prop_rpm=1800.0, fin_deflections_rad=symmetric_elevator_fins_rad(elev_rad, "X"))
    p3.reset(prop_rpm=1800.0, elevator_rad=elev_rad)

    # Open hatch underwater -> nose tube floods, mass increases & CG shifts forward
    s_sub = VehicleState(
        time_s=0.0,
        pos_ned_m=np.array([10.0, 0.0, 2.5], dtype=np.float64),
        quat_b_to_n=euler_rad_to_quat(0.0, 0.1, 0.0),
        vel_body_mps=np.array([1.8, 0.0, 0.1], dtype=np.float64),
        omega_body_rad_s=np.array([0.0, 0.05, 0.0], dtype=np.float64),
    )
    m_before, cg_before, _ = p6.payload.current_mass_properties()
    for _ in range(120):
        p6.payload.step(s_sub, hatch_open_cmd=True, rocket_release_cmd=False, dt_s=0.01)
        p3.plant_6dof.payload.step(s_sub, hatch_open_cmd=True, rocket_release_cmd=False, dt_s=0.01)
    m_after, cg_after, _ = p6.payload.current_mass_properties()

    assert p6.payload.state.tube_flood_fraction > 0.85
    assert m_after > m_before + 0.30
    assert cg_after[0] > cg_before[0] + 0.005

    # Exact 3-DOF == 6-DOF [0, 2, 4] derivative parity still holds to < 1e-12 while flooded!
    s3 = VehicleState3DOF.from_6dof(s_sub)
    d6, _ = p6.state_derivative(s_sub, include_roll_torque=False)
    d3, _ = p3.state_derivative(s3)
    np.testing.assert_allclose(d3[3:6], d6[[7, 9, 11]], atol=1e-12, rtol=1e-12)

    # Emerge nose into air -> tube drains cleanly
    s_air = VehicleState(
        time_s=2.0,
        pos_ned_m=np.array([10.0, 0.0, 0.05], dtype=np.float64),
        quat_b_to_n=euler_rad_to_quat(0.0, math.radians(35.0), 0.0),
        vel_body_mps=np.array([1.2, 0.0, 0.0], dtype=np.float64),
    )
    for _ in range(150):
        p6.payload.step(s_air, hatch_open_cmd=True, rocket_release_cmd=False, dt_s=0.01)
    assert p6.payload.state.tube_flood_fraction < 0.05


def test_bernoulli_depth_imu_vibration_and_sensor_dropouts() -> None:
    veh = load_vehicle_config(REPO_ROOT / "configs/vehicles/default_sara.yaml")
    env = EnvironmentState()

    # 1. Bernoulli dynamic pressure depth error: delta_z = Cp * u^2 / (2*g)
    p_cfg = SensorPluginConfig(
        sensor_id="depth_test",
        plugin="pressure_depth",
        rate_hz=50.0,
        delay_s=0.0,
        params={
            "lever_arm_b_m": [0.0, 0.0, 0.0],
            "noise_std_m": 0.0,
            "surface_tare_bias_m": 0.0,
            "quantization_m": 0.0,
            "bernoulli_cp": -0.30,
        },
    )
    ps = PressureDepthSensor(p_cfg)
    ps.reset(seed=1)

    s_still = VehicleState(time_s=0.0, pos_ned_m=np.array([0.0, 0.0, 2.0]))
    s_fast = VehicleState(
        time_s=0.02, pos_ned_m=np.array([0.0, 0.0, 2.0]), vel_body_mps=np.array([2.5, 0.0, 0.0])
    )
    f0 = SensorFrame(time_s=0.0)
    f1 = SensorFrame(time_s=0.02)
    ps.update_frame(SensorContext(s_still, np.zeros(3), 0.0, PayloadState(), env, veh), f0, 0.02)
    ps.update_frame(SensorContext(s_fast, np.zeros(3), 0.0, PayloadState(), env, veh), f1, 0.02)

    expected_delta = -0.30 * (2.5 * 2.5) / (2.0 * GRAVITY_MPS2)
    assert f0.depth_m == pytest.approx(2.0, abs=1e-9)
    assert f1.depth_m == pytest.approx(2.0 + expected_delta, abs=1e-6)

    # 2. Dropout holds last valid reading
    p_drop_cfg = p_cfg.model_copy(update={"params": {**p_cfg.params, "dropout_prob": 1.0}})
    ps_drop = PressureDepthSensor(p_drop_cfg)
    ps_drop.reset(seed=2)
    fd0 = SensorFrame(time_s=0.0)
    fd1 = SensorFrame(time_s=0.02)
    ps_drop.update_frame(
        SensorContext(s_still, np.zeros(3), 0.0, PayloadState(), env, veh), fd0, 0.02
    )
    s_deep = VehicleState(time_s=0.02, pos_ned_m=np.array([0.0, 0.0, 4.0]))
    ps_drop.update_frame(
        SensorContext(s_deep, np.zeros(3), 0.0, PayloadState(), env, veh), fd1, 0.02
    )
    assert fd1.depth_m == pytest.approx(fd0.depth_m, abs=1e-9)

    # 3. IMU propeller vibration & motor-current EMI
    imu_cfg = SensorPluginConfig(
        sensor_id="imu_test",
        plugin="imu_ahrs",
        rate_hz=50.0,
        delay_s=0.0,
        params={
            "accel_noise_std_mps2": 0.01,
            "gyro_noise_std_rad_s": 0.001,
            "mag_noise_std_ut": 0.0,
            "enable_thruster_emi": True,
            "thruster_emi_ut_at_max_rpm": [0.0, 0.0, 0.0],
            "current_emi_ut_per_amp": [0.0, 0.2, 0.0],
            "rpm_vibration_accel_mps2": 0.30,
            "rpm_vibration_gyro_rad_s": 0.02,
        },
    )
    imu = ImuAhrsSensor(imu_cfg)
    imu.reset(seed=7)

    acc_idle = []
    acc_high = []
    for k in range(60):
        t = k * 0.02
        fi = SensorFrame(time_s=t, battery_current_a=2.0)
        imu.update_frame(
            SensorContext(VehicleState(time_s=t), np.zeros(3), 0.0, PayloadState(), env, veh),
            fi,
            0.02,
        )
        assert fi.accel_body_mps2 is not None
        acc_idle.append(fi.accel_body_mps2.copy())

    imu.reset(seed=7)
    mag_hi = None
    for k in range(60):
        t = k * 0.02
        fh = SensorFrame(time_s=t, battery_current_a=20.0)
        imu.update_frame(
            SensorContext(VehicleState(time_s=t), np.zeros(3), 2900.0, PayloadState(), env, veh),
            fh,
            0.02,
        )
        assert fh.accel_body_mps2 is not None
        acc_high.append(fh.accel_body_mps2.copy())
        mag_hi = fh.mag_body_ut

    assert float(np.std(acc_high, axis=0)[0]) > 5.0 * float(np.std(acc_idle, axis=0)[0])
    assert mag_hi is not None and float(mag_hi[1]) > 5.0  # Earth Y (2.0 uT) + 20A * 0.2 = 6.0 uT


def test_realistic_field_presets_closed_loop_pass() -> None:
    veh = load_vehicle_config(REPO_ROOT / "configs/vehicles/sara_realistic_field.yaml")
    sensors = load_sensor_suite_config(REPO_ROOT / "configs/sensors/realistic_field_suite.yaml")
    rules = load_competition_rules(REPO_ROOT / "configs/competition_rules/teknofest_2027_sea.json")
    mission = load_mission_config(REPO_ROOT / "configs/missions/z1a_depth_maneuver.json")

    runner = SimulationRunner(
        vehicle=veh,
        mission=mission,
        rules=rules,
        sensor_suite_config=sensors,
        perfect_state=False,
        seed=42,
    )
    res = runner.run()
    assert res.evaluation is not None
    assert res.evaluation.passed is True
    assert res.evaluation.total_score >= 70


def test_hil_protocol_watchdog_and_real_udp_closed_loop() -> None:
    # 1. Wire protocol round-trip
    sf = SensorFrame(
        time_s=1.25,
        depth_m=2.03,
        accel_body_mps2=np.array([0.1, -0.2, -9.8]),
        gyro_body_rad_s=np.array([0.01, 0.02, -0.01]),
        ahrs_euler_rad=np.radians(np.array([1.5, -4.0, 12.0])),
        battery_voltage_v=15.7,
        leak_detected=False,
    )
    pkt = sensor_frame_to_packet(sf, seq=7)
    parsed = parse_hil_line(serialize_hil_packet(pkt))
    assert isinstance(parsed, SensorPacket)
    sf_rt = packet_to_sensor_frame(parsed)
    assert sf_rt.depth_m == pytest.approx(2.03)
    assert sf_rt.ahrs_euler_rad is not None
    np.testing.assert_allclose(np.degrees(sf_rt.ahrs_euler_rad), [1.5, -4.0, 12.0], atol=1e-9)

    cmd = ActuatorCmd(
        prop_rpm_cmd=1750.0,
        fin_deflections_cmd_rad=np.radians(np.array([-3.0, -3.0, 3.0, 3.0])),
    )
    apkt = actuator_cmd_to_packet(cmd, seq=7, fsm_state=FSMState.PATH_FOLLOW)
    aparsed = parse_hil_line(serialize_hil_packet(apkt))
    assert isinstance(aparsed, ActuatorPacket)
    cmd_rt = packet_to_actuator_cmd(aparsed)
    assert cmd_rt.prop_rpm_cmd == pytest.approx(1750.0)
    np.testing.assert_allclose(np.degrees(cmd_rt.fin_deflections_cmd_rad), [-3.0, -3.0, 3.0, 3.0])

    # 2. Watchdog failsafe abort when board stops replying
    veh = load_vehicle_config(REPO_ROOT / "configs/vehicles/sara_realistic_field.yaml")
    sensors = load_sensor_suite_config(REPO_ROOT / "configs/sensors/realistic_field_suite.yaml")
    rules = load_competition_rules(REPO_ROOT / "configs/competition_rules/teknofest_2027_sea.json")
    mission = load_mission_config(REPO_ROOT / "configs/missions/z1a_depth_maneuver.json")

    sim_tr, _ = create_inmemory_transport_pair()
    hil_wd = HILSimulationRunner(
        vehicle=veh,
        mission=mission,
        rules=rules,
        transport=sim_tr,
        sensor_suite_config=sensors,
    )
    res_wd = hil_wd.run(max_sim_time_s=2.0, reply_timeout_s=0.002, max_consecutive_timeouts=3)
    assert res_wd.watchdog_aborted is True
    assert any(ev.code == "HIL_WATCHDOG_ABORT" for ev in res_wd.events)

    # 3. End-to-end closed-loop HIL over REAL localhost UDP sockets!
    sim_udp = UdpHILTransport(listen_host="127.0.0.1", listen_port=0, remote_port=0)
    board_udp = UdpHILTransport(listen_host="127.0.0.1", listen_port=0, remote_port=0)
    sim_port = sim_udp.local_addr[1]
    board_port = board_udp.local_addr[1]
    sim_udp.remote_addr = ("127.0.0.1", board_port)
    board_udp.remote_addr = ("127.0.0.1", sim_port)

    stop_evt = threading.Event()

    def _board_thread() -> None:
        plan = MissionPlan(mission)
        gnc = GNCStack(
            vehicle=veh,
            mission_plan=plan,
            arena=rules.arena,
            water_density_kg_m3=rules.arena.water_density_kg_m3,
        )
        ekf = ErrorStateEKF(pressure_lever_arm_b_m=np.array([0.18, 0.0, 0.0]))
        wp0 = mission.waypoints[0]
        ekf.reset(
            initial_pos_ned_m=np.array([wp0.x_m, wp0.y_m, max(0.05, wp0.z_m)]),
            initial_euler_rad=np.array([0.0, 0.0, np.radians(wp0.heading_deg)]),
        )
        gnc.reset(start_active=True)
        while not stop_evt.is_set():
            line = board_udp.recv_line(timeout_s=0.2)
            if line is None:
                continue
            rx = parse_hil_line(line)
            if not isinstance(rx, SensorPacket):
                continue
            frame = packet_to_sensor_frame(rx)
            est = ekf.step(frame, 0.02)
            out = gnc.step(frame, est, 0.02)
            done = out.fsm_state in {FSMState.COMPLETE, FSMState.ABORT_FAILSAFE}
            tx = actuator_cmd_to_packet(
                out.cmd, seq=rx.seq, fsm_state=out.fsm_state, mission_complete=done
            )
            tx.est_pos_ned_m = (
                float(est.pos_ned_m[0]),
                float(est.pos_ned_m[1]),
                float(est.pos_ned_m[2]),
            )
            board_udp.send_line(serialize_hil_packet(tx))

    t_board = threading.Thread(target=_board_thread, daemon=True)
    t_board.start()
    try:
        hil_udp = HILSimulationRunner(
            vehicle=veh,
            mission=mission,
            rules=rules,
            transport=sim_udp,
            sensor_suite_config=sensors,
            seed=42,
        )
        res_udp = hil_udp.run(reply_timeout_s=1.0, max_consecutive_timeouts=5)
    finally:
        stop_evt.set()
        t_board.join(timeout=2.0)
        sim_udp.close()
        board_udp.close()

    assert res_udp.watchdog_aborted is False
    assert res_udp.dropped_packets == 0
    assert res_udp.packets_received == res_udp.packets_sent
    assert res_udp.packets_received > 100
    assert res_udp.evaluation is not None
    assert res_udp.evaluation.passed is True
    assert res_udp.evaluation.total_score >= 70
