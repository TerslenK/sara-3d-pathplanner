"""Integration tests for noisy SIL (Error-State EKF + currents/waves) and fault injections."""

from __future__ import annotations

from pathlib import Path

from sara_sim.config import (
    EnvironmentConfig,
    load_competition_rules,
    load_mission_config,
    load_sensor_suite_config,
    load_vehicle_config,
)
from sara_sim.core.types import FaultCode, FSMState, SensorFrame
from sara_sim.simulation import SimulationRunner

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_noisy_sil_t1_with_ekf_currents_and_waves_passes() -> None:
    veh = load_vehicle_config(REPO_ROOT / "configs/vehicles/default_sara.yaml")
    rules = load_competition_rules(REPO_ROOT / "configs/competition_rules/teknofest_2027_sea.json")
    mission = load_mission_config(REPO_ROOT / "configs/missions/t1_basic_nav.json")
    s_cfg = load_sensor_suite_config(REPO_ROOT / "configs/sensors/default_suite.yaml")

    env_cfg = EnvironmentConfig(
        water_density_kg_m3=1025.0,
        enable_current=True,
        constant_current_ned_mps=(0.06, -0.04, 0.0),
        enable_gusts=True,
        gust_sigma_ned_mps=(0.02, 0.02, 0.005),
        enable_waves=True,
        wave_amplitude_m=0.08,
        wave_period_s=4.5,
    )
    runner = SimulationRunner(
        vehicle=veh,
        mission=mission,
        rules=rules,
        environment_config=env_cfg,
        perfect_state=False,
        sensor_suite_config=s_cfg,
        seed=101,
    )
    res = runner.run(run_id="t1_noisy_ekf")

    assert res.evaluation is not None
    ev = res.evaluation
    assert ev.valid is True
    assert ev.aborted is False
    assert ev.passed is True
    assert ev.total_score >= 150, f"Noisy T1 failed ({ev.total_score}/300): {ev.criteria}"

    # Verify telemetry genuinely distinguishes noisy meas_* vs filtered est_* vs truth true_*
    mid = res.telemetry[len(res.telemetry) // 2]
    assert mid.meas_depth_m != mid.true_z_m
    assert mid.est_z_m != mid.true_z_m
    assert mid.est_cov_trace > 0.0


def test_noisy_sil_t2_with_ekf_and_current_passes_launch() -> None:
    veh = load_vehicle_config(REPO_ROOT / "configs/vehicles/default_sara.yaml")
    rules = load_competition_rules(REPO_ROOT / "configs/competition_rules/teknofest_2027_sea.json")
    mission = load_mission_config(REPO_ROOT / "configs/missions/t2_basic_launch.json")
    s_cfg = load_sensor_suite_config(REPO_ROOT / "configs/sensors/default_suite.yaml")

    env_cfg = EnvironmentConfig(
        water_density_kg_m3=1025.0,
        enable_current=True,
        constant_current_ned_mps=(0.05, 0.03, 0.0),
    )
    runner = SimulationRunner(
        vehicle=veh,
        mission=mission,
        rules=rules,
        environment_config=env_cfg,
        perfect_state=False,
        sensor_suite_config=s_cfg,
        seed=202,
    )
    res = runner.run(run_id="t2_noisy_ekf")

    assert res.evaluation is not None
    ev = res.evaluation
    assert ev.valid is True
    assert ev.aborted is False
    assert ev.passed is True
    assert ev.total_score >= 150, f"Noisy T2 failed ({ev.total_score}/300): {ev.criteria}"
    assert res.final_payload.hatch_collision is False
    assert res.final_payload.rocket_attached is False
    assert res.final_payload.rocket_flight is not None
    assert res.final_payload.rocket_flight.impacted is True


def test_fault_injection_leak_immediate_cutoff_latch_and_passive_surface() -> None:
    veh = load_vehicle_config(REPO_ROOT / "configs/vehicles/default_sara.yaml")
    rules = load_competition_rules(REPO_ROOT / "configs/competition_rules/teknofest_2027_sea.json")
    mission = load_mission_config(REPO_ROOT / "configs/missions/t2_basic_launch.json")
    s_cfg = load_sensor_suite_config(REPO_ROOT / "configs/sensors/default_suite.yaml")

    # Inject transient leak pulse during level cruise at t in [9.0, 9.5] s, then clear (Rule 3.5.38)
    def inject_leak(t: float, frame: SensorFrame) -> None:
        if 9.0 <= t <= 9.5:
            frame.leak_detected = True

    runner = SimulationRunner(
        vehicle=veh,
        mission=mission,
        rules=rules,
        perfect_state=False,
        sensor_suite_config=s_cfg,
        seed=11,
    )
    res = runner.run(
        run_id="fault_leak",
        post_complete_settle_s=9.0,
        fault_injector=inject_leak,
    )

    assert res.evaluation is not None
    assert res.evaluation.aborted is True
    assert res.evaluation.passed is False
    assert res.evaluation.abort_fault == FaultCode.LEAK_DETECTED

    post_leak = [r for r in res.telemetry if r.time_s >= 9.04]
    assert len(post_leak) > 50
    # Must remain permanently latched in ABORT_FAILSAFE even after leak clears at t=9.5 s
    assert all(r.fsm_state == FSMState.ABORT_FAILSAFE.value for r in post_leak)
    assert all(r.cmd_emergency_cutoff == 1 for r in post_leak)
    assert all(r.cmd_prop_rpm == 0.0 for r in post_leak)
    assert all(r.cmd_hatch_open == 0 and r.cmd_rocket_release == 0 for r in post_leak)
    assert res.final_payload.rocket_attached is True
    # Positive net buoyancy (+3 N) passively lifts SARA toward surface after power cut
    depth_at_leak = post_leak[0].true_z_m
    assert post_leak[-1].true_z_m < depth_at_leak - 0.35


def test_fault_injection_geofence_breach_aborts_safely() -> None:
    veh = load_vehicle_config(REPO_ROOT / "configs/vehicles/default_sara.yaml")
    rules = load_competition_rules(REPO_ROOT / "configs/competition_rules/teknofest_2027_sea.json")
    tight_rules = rules.model_copy(
        update={"arena": rules.arena.model_copy(update={"x_max_m": 22.0})}
    )
    mission = load_mission_config(REPO_ROOT / "configs/missions/t1_basic_nav.json")
    s_cfg = load_sensor_suite_config(REPO_ROOT / "configs/sensors/default_suite.yaml")

    runner = SimulationRunner(
        vehicle=veh,
        mission=mission,
        rules=tight_rules,
        perfect_state=False,
        sensor_suite_config=s_cfg,
        seed=22,
    )
    res = runner.run(run_id="fault_geofence", post_complete_settle_s=1.5)

    assert res.evaluation is not None
    assert res.evaluation.aborted is True
    assert res.evaluation.passed is False
    assert res.evaluation.abort_fault == FaultCode.GEOFENCE_BREACH
    # Pre-abort 10 m start score preserved per Rule 4.1.11
    c_map = {c.code: c.points for c in res.evaluation.criteria}
    assert c_map["T1.1"] > 0


def test_fault_injection_hatch_interlock_blocks_rocket_release() -> None:
    veh = load_vehicle_config(REPO_ROOT / "configs/vehicles/default_sara.yaml")
    rules = load_competition_rules(REPO_ROOT / "configs/competition_rules/teknofest_2027_sea.json")
    mission = load_mission_config(REPO_ROOT / "configs/missions/t2_basic_launch.json")
    s_cfg = load_sensor_suite_config(REPO_ROOT / "configs/sensors/default_suite.yaml")

    # Jam physical hatch limit switch False even while hatch_open_cmd is commanded True
    def jam_hatch_switch(t: float, frame: SensorFrame) -> None:
        frame.hatch_limit_switch_open = False

    runner = SimulationRunner(
        vehicle=veh,
        mission=mission,
        rules=rules,
        perfect_state=False,
        sensor_suite_config=s_cfg,
        seed=33,
    )
    res = runner.run(
        run_id="fault_hatch_interlock",
        max_sim_time_s=32.0,
        fault_injector=jam_hatch_switch,
    )

    # FSM must reach HATCH_OPEN, NEVER command rocket_release_cmd, and avoid hatch collision
    states_visited = {r.fsm_state for r in res.telemetry}
    assert FSMState.HATCH_OPEN.value in states_visited
    assert FSMState.ROCKET_RELEASE.value not in states_visited
    assert all(r.cmd_rocket_release == 0 for r in res.telemetry)
    assert res.final_payload.rocket_attached is True
    assert res.final_payload.hatch_collision is False


def test_fault_injection_low_battery_cutoff() -> None:
    veh = load_vehicle_config(REPO_ROOT / "configs/vehicles/default_sara.yaml")
    rules = load_competition_rules(REPO_ROOT / "configs/competition_rules/teknofest_2027_sea.json")
    mission = load_mission_config(REPO_ROOT / "configs/missions/t1_basic_nav.json")
    s_cfg = load_sensor_suite_config(REPO_ROOT / "configs/sensors/default_suite.yaml")

    def inject_low_batt(t: float, frame: SensorFrame) -> None:
        if t >= 5.0:
            frame.battery_voltage_v = 12.4

    runner = SimulationRunner(
        vehicle=veh,
        mission=mission,
        rules=rules,
        perfect_state=False,
        sensor_suite_config=s_cfg,
        seed=44,
    )
    res = runner.run(
        run_id="fault_low_batt", post_complete_settle_s=1.0, fault_injector=inject_low_batt
    )

    assert res.evaluation is not None
    assert res.evaluation.aborted is True
    assert res.evaluation.abort_fault == FaultCode.LOW_BATTERY
    assert res.telemetry[-1].cmd_emergency_cutoff == 1
