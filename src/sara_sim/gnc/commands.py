"""PathPlanner-style Named Command registry and code-stub generator for custom mission markers.

Workflow:
1. Author custom markers, trigger zones, and parameters visually in the 3D Web GUI.
2. Export the mission JSON and/or auto-generated Python/C++ command stubs.
3. Implement your external robot functions elsewhere and bind them by name:

    from sara_sim.gnc import named_commands, CommandContext, CommandResult

    @named_commands.command("deploy_beacon")
    def deploy_beacon(ctx: CommandContext) -> CommandResult | None:
        print(f"Firing beacon at s={ctx.arc_length_m:.1f} m with {ctx.params}")
        return CommandResult(speed_override_mps=1.2, log_detail="beacon_released")
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from sara_sim.config.schemas import EventMarkerConfig, MissionConfig
from sara_sim.core.types import FSMState


@dataclass(frozen=True, slots=True)
class CommandContext:
    """Read-only runtime snapshot passed to user-coded marker command functions."""

    time_s: float
    marker_name: str
    command_name: str
    event_type: str
    arc_length_m: float
    pos_ned_m: NDArray[np.float64]
    vel_body_mps: NDArray[np.float64]
    euler_deg: tuple[float, float, float]
    fsm_state: FSMState
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class CommandResult:
    """Optional GNC/mission overrides returned by a user-coded marker handler."""

    speed_override_mps: float | None = None
    depth_override_m: float | None = None
    clear_speed_override: bool = False
    clear_depth_override: bool = False
    hatch_open_cmd: bool = False
    rocket_release_cmd: bool = False
    mission_stop: bool = False
    log_detail: str = ""


CommandHandler = Callable[[CommandContext], CommandResult | dict[str, Any] | None]


class NamedCommandRegistry:
    """Decoupled name -> Python callable registry for custom mission event markers."""

    def __init__(self) -> None:
        self._handlers: dict[str, CommandHandler] = {}

    def register(self, name: str, handler: CommandHandler) -> None:
        """Bind a marker command name to a callable ``handler(ctx)``."""
        key = name.strip()
        if not key:
            raise ValueError("Command name cannot be empty.")
        self._handlers[key] = handler

    def unregister(self, name: str) -> None:
        """Remove a previously registered command handler if present."""
        self._handlers.pop(name.strip(), None)

    def clear(self) -> None:
        """Remove all registered command handlers."""
        self._handlers.clear()

    def command(self, name: str) -> Callable[[CommandHandler], CommandHandler]:
        """Decorator registering a function under ``name``."""

        def _decorator(fn: CommandHandler) -> CommandHandler:
            self.register(name, fn)
            return fn

        return _decorator

    def has(self, name: str) -> bool:
        return name in self._handlers

    def list_commands(self) -> list[str]:
        return sorted(self._handlers.keys())

    def execute(self, name: str, ctx: CommandContext) -> tuple[bool, CommandResult | None]:
        """Execute handler registered under ``name``. Returns (was_registered, CommandResult)."""
        fn = self._handlers.get(name)
        if fn is None:
            return (False, None)
        raw = fn(ctx)
        if raw is None:
            return (True, CommandResult())
        if isinstance(raw, CommandResult):
            return (True, raw)
        if isinstance(raw, dict):
            return (
                True,
                CommandResult(
                    speed_override_mps=raw.get("speed_override_mps"),
                    depth_override_m=raw.get("depth_override_m"),
                    clear_speed_override=bool(raw.get("clear_speed_override", False)),
                    clear_depth_override=bool(raw.get("clear_depth_override", False)),
                    hatch_open_cmd=bool(raw.get("hatch_open_cmd", False)),
                    rocket_release_cmd=bool(raw.get("rocket_release_cmd", False)),
                    mission_stop=bool(raw.get("mission_stop", False)),
                    log_detail=str(raw.get("log_detail", "")),
                ),
            )
        return (True, CommandResult(log_detail=str(raw)))


# Global singleton registry analogous to FRC PathPlanner NamedCommands
named_commands = NamedCommandRegistry()


def load_command_module(module_or_path: str | Path) -> Any:
    """Import a user Python module/file so its ``@named_commands.command`` decorators execute."""
    p = Path(module_or_path)
    if p.exists() and p.suffix == ".py":
        spec = importlib.util.spec_from_file_location(p.stem, p)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load command module from {p}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    return importlib.import_module(str(module_or_path))


def _sanitize_ident(raw: str) -> str:
    cleaned = re.sub(r"[^0-9a-zA-Z_]+", "_", raw.strip()).strip("_")
    if not cleaned:
        return "custom_command"
    if cleaned[0].isdigit():
        cleaned = f"cmd_{cleaned}"
    return cleaned.lower()


def _marker_command_key(mk: EventMarkerConfig) -> str:
    return (mk.command_name or mk.name).strip() or "custom_command"


def _describe_trigger(mk: EventMarkerConfig) -> str:
    if mk.trigger_mode == "arc_length":
        return f"arc_length s={mk.arc_length_m or 0.0:.2f} m"
    if mk.trigger_mode == "sphere":
        c = mk.center_ned_m or (0.0, 0.0, 0.0)
        return f"sphere center=({c[0]:.2f}, {c[1]:.2f}, {c[2]:.2f}) r={mk.radius_m or 1.5:.2f} m"
    c = mk.center_ned_m or (0.0, 0.0, 0.0)
    n = mk.plane_normal_ned or (1.0, 0.0, 0.0)
    return (
        f"plane center=({c[0]:.2f}, {c[1]:.2f}, {c[2]:.2f}) "
        f"normal=({n[0]:.2f}, {n[1]:.2f}, {n[2]:.2f})"
    )


def generate_command_stubs(
    mission: MissionConfig,
    language: Literal["python", "cpp"] = "python",
) -> tuple[str, int, str]:
    """Generate ready-to-edit external handler boilerplate for all markers in ``mission``.

    Returns (suggested_filename, unique_command_count, source_code).
    """
    unique_markers: dict[str, EventMarkerConfig] = {}
    for mk in mission.event_markers:
        key = _marker_command_key(mk)
        if key not in unique_markers:
            unique_markers[key] = mk

    safe_mid = _sanitize_ident(mission.mission_id)

    if language == "python":
        lines = [
            f'"""External Named Command handlers for SARA mission `{mission.mission_id}`.',
            "",
            "Design waypoints & markers in the SARA 3D Web GUI, then implement your",
            "hardware/autonomy logic below. Import this file before running SIL or onboard.",
            '"""',
            "",
            "from __future__ import annotations",
            "",
            "from sara_sim.gnc import CommandContext, CommandResult, named_commands",
            "",
        ]
        if not unique_markers:
            lines.extend(
                [
                    "@named_commands.command('my_custom_action')",
                    "def my_custom_action(ctx: CommandContext) -> CommandResult | None:",
                    '    """Add markers in the 3D Web GUI to auto-generate handlers here."""',
                    "    msg = f'Triggered at s={ctx.arc_length_m:.2f} m'",
                    "    return CommandResult(log_detail=msg)",
                    "",
                ]
            )
        else:
            for cmd_key, mk in unique_markers.items():
                fn_name = _sanitize_ident(cmd_key)
                trig = _describe_trigger(mk)
                params_json = json.dumps(mk.params)
                lines.extend(
                    [
                        f'@named_commands.command("{cmd_key}")',
                        f"def {fn_name}(ctx: CommandContext) -> CommandResult | None:",
                        f'    """Marker `{mk.name}` ({mk.event_type}) | {trig}',
                        f"    GUI params: {params_json}",
                        '    """',
                    ]
                )
                for p_key, p_val in mk.params.items():
                    var_name = _sanitize_ident(p_key)
                    lines.append(f'    {var_name} = ctx.params.get("{p_key}", {p_val!r})')
                lines.extend(
                    [
                        "    # TODO: Implement your custom AUV / payload / hardware action here",
                        f'    msg = f"{cmd_key} @ s={{ctx.arc_length_m:.2f}} m"',
                        "    return CommandResult(log_detail=msg)",
                        "",
                    ]
                )
        return (f"{safe_mid}_commands.py", len(unique_markers), "\n".join(lines))

    # C++ / Arduino / ROS2-friendly onboard header/stub
    lines = [
        f"// External Named Command handlers for SARA mission: {mission.mission_id}",
        "// Design waypoints & markers in the SARA 3D Web GUI, export mission JSON,",
        "// and bind each marker command name to your onboard C++ / MCU functions here.",
        "",
        "#pragma once",
        "#include <functional>",
        "#include <string>",
        "#include <unordered_map>",
        "",
        "struct MarkerContext {",
        "  double time_s;",
        "  double arc_length_m;",
        "  double x_m, y_m, z_m;        // NED field frame [m]",
        "  double roll_deg, pitch_deg, yaw_deg;",
        "  std::string params_json;     // Raw JSON params from mission file",
        "};",
        "",
        "using MarkerHandler = std::function<void(const MarkerContext&)>;",
        "",
        "inline void registerMissionCommands(",
        "    std::unordered_map<std::string, MarkerHandler>& cmds) {",
    ]
    if not unique_markers:
        lines.extend(
            [
                '  cmds["my_custom_action"] = [](const MarkerContext& ctx) {',
                "    // Add markers in the 3D Web GUI to auto-generate bindings here.",
                "    (void)ctx;",
                "  };",
            ]
        )
    else:
        for cmd_key, mk in unique_markers.items():
            trig = _describe_trigger(mk)
            params_json = json.dumps(mk.params)
            lines.extend(
                [
                    f"  // Marker '{mk.name}' ({mk.event_type}) | {trig}",
                    f"  // GUI params: {params_json}",
                    f'  cmds["{cmd_key}"] = [](const MarkerContext& ctx) {{',
                    "    // TODO: Implement your onboard hardware / actuator logic here",
                    "    (void)ctx;",
                    "  };",
                    "",
                ]
            )
    lines.append("}")
    lines.append("")
    return (f"{safe_mid}_commands.hpp", len(unique_markers), "\n".join(lines))
