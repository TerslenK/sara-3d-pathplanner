"""Unit and closed-loop tests for PathPlanner-style Custom Named Command Markers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sara_sim.config.loader import (
    load_competition_rules,
    load_mission_config,
    load_sensor_suite_config,
    load_vehicle_config,
)
from sara_sim.config.schemas import EventMarkerConfig
from sara_sim.core.types import FSMState
from sara_sim.gnc import (
    CommandContext,
    CommandResult,
    NamedCommandRegistry,
    generate_command_stubs,
    load_command_module,
    named_commands,
)
from sara_sim.simulation.runner import SimulationRunner

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_named_command_registry_lifecycle_and_external_module(tmp_path: Path) -> None:
    reg = NamedCommandRegistry()
    seen: list[CommandContext] = []

    @reg.command("ping_sonar")
    def _ping(ctx: CommandContext) -> CommandResult:
        seen.append(ctx)
        return CommandResult(
            speed_override_mps=float(ctx.params.get("speed_mps", 1.5)),
            log_detail=f"ping@{ctx.params.get('freq_khz', 0)}kHz",
        )

    reg.register("dict_cmd", lambda ctx: {"depth_override_m": 2.4, "log_detail": "dict_ok"})

    assert reg.has("ping_sonar")
    assert reg.list_commands() == ["dict_cmd", "ping_sonar"]

    ctx = CommandContext(
        time_s=4.5,
        marker_name="sonar_m1",
        command_name="ping_sonar",
        event_type="CUSTOM",
        arc_length_m=15.0,
        pos_ned_m=np.array([15.0, 0.0, 2.0]),
        vel_body_mps=np.array([1.8, 0.0, 0.0]),
        euler_deg=(0.0, 0.0, 0.0),
        fsm_state=FSMState.PATH_FOLLOW,
        params={"freq_khz": 200, "speed_mps": 1.4},
    )
    ran, res = reg.execute("ping_sonar", ctx)
    assert ran is True
    assert res is not None
    assert res.speed_override_mps == pytest.approx(1.4)
    assert res.log_detail == "ping@200kHz"
    assert len(seen) == 1

    ran2, res2 = reg.execute("dict_cmd", ctx)
    assert ran2 is True and res2 is not None
    assert res2.depth_override_m == pytest.approx(2.4)
    assert res2.log_detail == "dict_ok"

    ran_missing, res_missing = reg.execute("not_registered", ctx)
    assert ran_missing is False and res_missing is None

    reg.unregister("ping_sonar")
    assert not reg.has("ping_sonar")
    reg.clear()
    assert reg.list_commands() == []

    # Verify loading an external user-written Python file binds onto global named_commands
    ext_file = tmp_path / "my_robot_commands.py"
    ext_file.write_text(
        "from sara_sim.gnc import CommandContext, CommandResult, named_commands\n"
        "@named_commands.command('ext_test_marker_cmd')\n"
        "def ext_fn(ctx: CommandContext) -> CommandResult:\n"
        "    return CommandResult(log_detail=f'ext:{ctx.params.get(\"val\")}')\n",
        encoding="utf-8",
    )
    try:
        load_command_module(ext_file)
        assert named_commands.has("ext_test_marker_cmd")
        ok, ext_res = named_commands.execute(
            "ext_test_marker_cmd",
            CommandContext(
                time_s=1.0,
                marker_name="m",
                command_name="ext_test_marker_cmd",
                event_type="CUSTOM",
                arc_length_m=5.0,
                pos_ned_m=np.zeros(3),
                vel_body_mps=np.zeros(3),
                euler_deg=(0.0, 0.0, 0.0),
                fsm_state=FSMState.PATH_FOLLOW,
                params={"val": 42},
            ),
        )
        assert ok is True and ext_res is not None
        assert ext_res.log_detail == "ext:42"
    finally:
        named_commands.unregister("ext_test_marker_cmd")


def test_codegen_stubs_python_and_cpp() -> None:
    mission = load_mission_config(REPO_ROOT / "configs/missions/z1a_depth_maneuver.json")
    mission = mission.model_copy(
        update={
            "event_markers": [
                *mission.event_markers,
                EventMarkerConfig(
                    name="drop_dye_marker",
                    event_type="CUSTOM",
                    command_name="drop_dye_pack",
                    color="#f472b6",
                    trigger_mode="arc_length",
                    arc_length_m=14.0,
                    params={"pwm_us": 1900, "hold_s": 0.5, "confirm": True},
                ),
            ]
        }
    )

    py_file, py_count, py_code = generate_command_stubs(mission, language="python")
    assert py_file.endswith("_commands.py")
    assert py_count >= 1
    assert '@named_commands.command("drop_dye_pack")' in py_code
    assert 'ctx.params.get("pwm_us", 1900)' in py_code
    # Must be syntactically valid Python
    compile(py_code, py_file, "exec")

    cpp_file, cpp_count, cpp_code = generate_command_stubs(mission, language="cpp")
    assert cpp_file.endswith("_commands.hpp")
    assert cpp_count == py_count
    assert 'cmds["drop_dye_pack"]' in cpp_code
    assert '"pwm_us": 1900' in cpp_code


def test_closed_loop_custom_marker_execution_and_interlock() -> None:
    vehicle = load_vehicle_config(REPO_ROOT / "configs/vehicles/default_sara.yaml")
    sensors = load_sensor_suite_config(REPO_ROOT / "configs/sensors/default_suite.yaml")
    rules = load_competition_rules(REPO_ROOT / "configs/competition_rules/teknofest_2027_sea.json")
    base_mission = load_mission_config(REPO_ROOT / "configs/missions/z1a_depth_maneuver.json")

    custom_marker = EventMarkerConfig(
        name="deploy_beacon_pin",
        event_type="CUSTOM",
        command_name="deploy_beacon",
        color="#c084fc",
        trigger_mode="arc_length",
        arc_length_m=13.5,
        params={"beacon_id": 7, "new_speed_mps": 1.65},
    )
    mission = base_mission.model_copy(
        update={"event_markers": [*base_mission.event_markers, custom_marker]}
    )

    registry = NamedCommandRegistry()
    invocations: list[CommandContext] = []

    @registry.command("deploy_beacon")
    def _deploy_beacon(ctx: CommandContext) -> CommandResult:
        invocations.append(ctx)
        # Deliberately request rocket release underwater to prove TEKNOFEST interlock blocks it
        return CommandResult(
            speed_override_mps=float(ctx.params["new_speed_mps"]),
            hatch_open_cmd=True,
            rocket_release_cmd=True,
            log_detail=f"beacon_{ctx.params['beacon_id']}_fired",
        )

    runner = SimulationRunner(
        vehicle=vehicle,
        mission=mission,
        sensor_suite_config=sensors,
        rules=rules,
        perfect_state=True,
        command_registry=registry,
    )
    res = runner.run()

    assert len(invocations) == 1
    assert invocations[0].command_name == "deploy_beacon"
    assert invocations[0].params["beacon_id"] == 7
    assert invocations[0].arc_length_m >= 13.5
    assert invocations[0].pos_ned_m[2] > 1.2

    event_codes = [ev.code for ev in res.events]
    assert "EVENT_CUSTOM" in event_codes
    assert "COMMAND_deploy_beacon" in event_codes
    assert any("beacon_7_fired" in ev.detail for ev in res.events)

    # Underwater hatch/rocket commands from custom handlers MUST remain blocked by safety interlock
    assert res.final_payload.rocket_attached is True
    assert res.final_payload.hatch_fully_open is False
    assert res.evaluation is not None
    assert res.evaluation.passed is True
