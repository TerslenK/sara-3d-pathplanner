"""Command-line interface for SARA SIL runs, E2/E5/E6 reporting, validation & schema export."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Literal, cast

from sara_sim.analysis import (
    DEFAULT_CALIBRATION_PARAMS,
    run_e2_verification,
    run_e5_sweep,
    run_e6_replay,
    run_system_id,
)
from sara_sim.analysis.e5_sensitivity import load_sweep_yaml
from sara_sim.config import (
    export_json_schemas,
    load_competition_rules,
    load_mission_config,
    load_sensor_suite_config,
    load_vehicle_config,
)
from sara_sim.hil import (
    GuiHilStreamPublisher,
    HILSimulationRunner,
    SerialHILTransport,
    UdpHILTransport,
)
from sara_sim.physics import analyze_stl_hull, apply_cad_hull_to_vehicle
from sara_sim.planning import CubicSpline3D, mirror_mission_turn_direction
from sara_sim.simulation import SimulationRunner


def _cmd_run(args: argparse.Namespace) -> int:
    vehicle = load_vehicle_config(args.vehicle)
    if args.layout:
        vehicle = vehicle.model_copy(
            update={"fins": vehicle.fins.model_copy(update={"layout": args.layout})}
        )
    rules = load_competition_rules(args.rules)
    if args.strict_literal:
        rules = rules.model_copy(update={"strict_literal_table": True})
    mission = load_mission_config(args.mission)
    if args.turn:
        mission = mirror_mission_turn_direction(
            mission, cast(Literal["port", "starboard"], args.turn)
        )
    sensor_cfg = load_sensor_suite_config(args.sensors) if not args.ideal else None

    runner = SimulationRunner(
        vehicle=vehicle,
        mission=mission,
        rules=rules,
        perfect_state=bool(args.ideal),
        sensor_suite_config=sensor_cfg,
        seed=args.seed,
    )
    res = runner.run(run_id=args.run_id, csv_output_path=args.output_csv)

    ev = res.evaluation
    if ev is not None:
        status = "PASS" if ev.passed else "FAIL"
        print(
            f"[{status}] {ev.mission_type} Score: {ev.total_score}/{ev.max_score} "
            f"(valid={ev.valid}, aborted={ev.aborted}, t_scored={ev.scored_duration_s:.2f}s)"
        )
        for c in ev.criteria:
            print(f"  {c.code}: {c.points:>2}/{c.max_points:<2} | {c.detail}")
    if args.output_csv:
        print(f"Telemetry saved to: {args.output_csv}")
    return 0 if (ev is None or ev.passed) else 2


def _cmd_e2(args: argparse.Namespace) -> int:
    vehicle = load_vehicle_config(args.vehicle)
    report = run_e2_verification(
        vehicle=vehicle,
        output_dir=args.output_dir,
        water_density_kg_m3=args.density,
    )
    print(
        f"E2 Verification Complete ({report.vehicle_id}, layout={report.fin_layout}): "
        f"open_loop_stable={report.all_open_loop_stable}, "
        f"t2_breach_pitch={report.t2_3dof_breach_pitch_deg:.1f} deg, "
        f"yt={report.t2_3dof_ascent_time_s:.2f} s"
    )
    for k, v in report.artifacts.items():
        print(f"  {k}: {v}")
    return 0


def _cmd_e5(args: argparse.Namespace) -> int:
    sweep_cfg = load_sweep_yaml(args.sweep)
    vehicle = load_vehicle_config(sweep_cfg["vehicle_config"])
    mission = load_mission_config(sweep_cfg["mission_config"])
    rules = load_competition_rules(sweep_cfg["rules_config"])
    perfect_state = bool(args.ideal or sweep_cfg.get("perfect_state", False))
    sensor_cfg = (
        load_sensor_suite_config(sweep_cfg["sensor_config"])
        if (not perfect_state and sweep_cfg.get("sensor_config"))
        else None
    )
    params = {k: (float(v["low"]), float(v["high"])) for k, v in sweep_cfg["parameters"].items()}
    report = run_e5_sweep(
        vehicle=vehicle,
        mission=mission,
        rules=rules,
        output_dir=args.output_dir,
        parameters=params,
        mode=cast(Literal["oat", "lhs", "both"], args.mode),
        lhs_samples=args.samples,
        sensor_cfg=sensor_cfg,
        perfect_state=perfect_state,
        seed=int(sweep_cfg.get("seed", 2027)),
        workers=args.workers,
        sweep_id=str(sweep_cfg.get("sweep_id", "e5_sweep")),
    )
    print(
        f"E5 Sweep Complete ({report.n_runs} runs): pass_rate={100.0 * report.pass_rate:.1f}%, "
        f"mean_score={report.mean_score:.1f} [{report.min_score}..{report.max_score}]"
    )
    for k, v in report.artifacts.items():
        print(f"  {k}: {v}")
    return 0


def _cmd_e6(args: argparse.Namespace) -> int:
    mission = load_mission_config(args.mission)
    report = run_e6_replay(
        mission=mission,
        sil_csv_path=args.sil_csv,
        output_dir=args.output_dir,
        real_csv_path=args.real_csv,
        real_mapping_path=args.mapping,
    )
    print(
        f"E6 Replay Complete ({report.mission_id}): "
        f"SIL ct_rmse={report.sil_metrics.cross_track_rmse_m:.3f} m, "
        f"depth_mae={report.sil_metrics.depth_mae_m:.3f} m, "
        f"fin_sat={report.sil_metrics.fin_saturation_pct:.1f}%"
    )
    if report.real_metrics is not None:
        print(
            f"  Real CSV: ct_rmse={report.real_metrics.cross_track_rmse_m:.3f} m, "
            f"depth_mae={report.real_metrics.depth_mae_m:.3f} m"
        )
    for k, v in report.artifacts.items():
        print(f"  {k}: {v}")
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    vehicle = load_vehicle_config(args.vehicle)
    rules = load_competition_rules(args.rules)
    mission = load_mission_config(args.mission)
    if args.sensors:
        load_sensor_suite_config(args.sensors)

    spline = CubicSpline3D(mission.waypoints)
    report = spline.validate_feasibility(vehicle.limits, arena=rules.arena)
    summary = {
        "vehicle_id": vehicle.vehicle_id,
        "mission_id": mission.mission_id,
        "feasible": report.feasible,
        "total_length_m": round(report.total_length_m, 2),
        "min_turn_radius_m": round(report.min_turn_radius_m, 2),
        "max_abs_pitch_deg": round(report.max_abs_pitch_deg, 2),
        "violation_count": len(report.violations),
    }
    print(json.dumps(summary, indent=2))
    return 0 if report.feasible else 1


def _cmd_export_schemas(args: argparse.Namespace) -> int:
    written = export_json_schemas(Path(args.output_dir))
    for name, path in written.items():
        print(f"Exported {name} -> {path}")
    return 0


def _cmd_hil(args: argparse.Namespace) -> int:
    vehicle = load_vehicle_config(args.vehicle)
    rules = load_competition_rules(args.rules)
    mission = load_mission_config(args.mission)
    sensor_cfg = load_sensor_suite_config(args.sensors)

    if args.transport == "udp":
        transport = UdpHILTransport(
            listen_host=args.listen_host,
            listen_port=args.listen_port,
            remote_host=args.remote_host,
            remote_port=args.remote_port,
        )
        print(
            f"SARA HIL UDP listening on {args.listen_host}:{args.listen_port} "
            f"-> board at {args.remote_host}:{args.remote_port}"
        )
    else:
        if not args.serial_port:
            print("Error: --serial-port is required when --transport serial", file=sys.stderr)
            return 2
        transport = SerialHILTransport(
            port=args.serial_port,
            baudrate=args.baudrate,
            timeout_s=args.timeout_s,
        )
        print(f"SARA HIL Serial connected on {args.serial_port} @ {args.baudrate} baud")

    publisher = (
        GuiHilStreamPublisher(args.gui_url, frame_stride=args.gui_stride) if args.gui_url else None
    )
    if publisher is not None:
        publisher.push_reset(mission.mission_id, vehicle.vehicle_id)

    with transport:
        runner = HILSimulationRunner(
            vehicle=vehicle,
            mission=mission,
            rules=rules,
            transport=transport,
            sensor_suite_config=sensor_cfg,
            seed=args.seed,
        )
        res = runner.run(
            run_id=args.run_id,
            max_sim_time_s=args.max_duration_s,
            reply_timeout_s=args.timeout_s,
            realtime=bool(args.realtime),
            csv_output_path=args.output_csv,
            on_frame=publisher.push_frame if publisher is not None else None,
        )

    if publisher is not None:
        publisher.push_complete(res.metadata)
        publisher.close()

    print(
        f"HIL Complete: rx={res.packets_received}/{res.packets_sent}, "
        f"dropped={res.dropped_packets}, mean_rtt={res.mean_rtt_ms:.2f} ms, "
        f"max_rtt={res.max_rtt_ms:.2f} ms, watchdog_aborted={res.watchdog_aborted}"
    )
    if res.evaluation is not None:
        status = "PASS" if res.evaluation.passed else "FAIL"
        print(
            f"[{status}] {res.evaluation.mission_type} Score: "
            f"{res.evaluation.total_score}/{res.evaluation.max_score}"
        )
    if args.output_csv:
        print(f"Telemetry saved to: {args.output_csv}")
    return (
        0 if (not res.watchdog_aborted and (res.evaluation is None or res.evaluation.passed)) else 2
    )


def _cmd_calibrate(args: argparse.Namespace) -> int:
    vehicle = load_vehicle_config(args.vehicle)
    params = (
        [p.strip() for p in args.params.split(",") if p.strip()]
        if args.params
        else list(DEFAULT_CALIBRATION_PARAMS)
    )
    report = run_system_id(
        vehicle=vehicle,
        real_csv_path=args.real_csv,
        mapping_path=args.mapping,
        params_to_fit=params,
        sample_stride=args.stride,
        max_nfev=args.max_evals,
        output_dir=args.output_dir,
    )
    print(
        f"System-ID Complete ({report.vehicle_id}): "
        f"cost {report.before_metrics.weighted_cost:.4f} -> "
        f"{report.after_metrics.weighted_cost:.4f} ({report.cost_improvement_pct:+.1f}%), "
        f"depth RMSE {report.before_metrics.depth_rmse_m:.3f} -> "
        f"{report.after_metrics.depth_rmse_m:.3f} m"
    )
    for k, v in report.fitted_params.items():
        print(f"  {k}: {report.initial_params[k]:.4f} -> {v:.4f}")
    for k, v in report.artifacts.items():
        print(f"  {k}: {v}")
    return 0


def _cmd_import_cad(args: argparse.Namespace) -> int:
    import yaml

    base = load_vehicle_config(args.base_vehicle)
    cad = analyze_stl_hull(args.stl, n_stations=args.stations)
    veh = apply_cad_hull_to_vehicle(
        base,
        cad,
        vehicle_id=args.vehicle_id,
        mesh_stl_path=str(Path(args.stl)),
    )
    out_path = Path(args.output_yaml)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        yaml.safe_dump(veh.model_dump(mode="json"), sort_keys=False),
        encoding="utf-8",
    )
    print(
        f"CAD Imported ({cad.triangle_count} tris, scale={cad.unit_scale_applied}): "
        f"L={cad.length_m:.3f} m, D={cad.max_diameter_m:.3f} m, "
        f"V={cad.displaced_volume_m3 * 1000.0:.2f} L -> {out_path}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sara-sim",
        description="SARA 3D PathPlanner & Underwater AUV Simulator CLI (TEKNOFEST 2027).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # run
    p_run = sub.add_parser("run", help="Run a closed-loop 6-DOF SIL mission.")
    p_run.add_argument("--mission", default="configs/missions/t1_basic_nav.json")
    p_run.add_argument("--vehicle", default="configs/vehicles/default_sara.yaml")
    p_run.add_argument("--rules", default="configs/competition_rules/teknofest_2027_sea.json")
    p_run.add_argument("--sensors", default="configs/sensors/default_suite.yaml")
    p_run.add_argument("--ideal", action="store_true", help="Use perfect_state=True bypass.")
    p_run.add_argument("--layout", choices=["X", "+"], default=None)
    p_run.add_argument("--turn", choices=["port", "starboard"], default=None)
    p_run.add_argument("--strict-literal", action="store_true")
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument("--run-id", default="cli_sil_run")
    p_run.add_argument("--output-csv", default=None)
    p_run.set_defaults(func=_cmd_run)

    # e2
    p_e2 = sub.add_parser("e2", help="Run TEKNOFEST E2 3-DOF verification & plots.")
    p_e2.add_argument("--vehicle", default="configs/vehicles/default_sara.yaml")
    p_e2.add_argument("--density", type=float, default=1025.0)
    p_e2.add_argument("--output-dir", default="outputs/e2")
    p_e2.set_defaults(func=_cmd_e2)

    # e5
    p_e5 = sub.add_parser("e5", help="Run TEKNOFEST E5 parametric sensitivity sweep.")
    p_e5.add_argument("--sweep", default="configs/sweeps/e5_default_sweep.yaml")
    p_e5.add_argument("--mode", choices=["oat", "lhs", "both"], default="oat")
    p_e5.add_argument("--samples", type=int, default=8, help="LHS sample count.")
    p_e5.add_argument("--workers", type=int, default=1)
    p_e5.add_argument("--ideal", action="store_true")
    p_e5.add_argument("--output-dir", default="outputs/e5")
    p_e5.set_defaults(func=_cmd_e5)

    # e6
    p_e6 = sub.add_parser("e6", help="Run TEKNOFEST E6 post-mission log comparison & plots.")
    p_e6.add_argument("--mission", required=True)
    p_e6.add_argument("--sil-csv", required=True)
    p_e6.add_argument("--real-csv", default=None)
    p_e6.add_argument("--mapping", default=None)
    p_e6.add_argument("--output-dir", default="outputs/e6")
    p_e6.set_defaults(func=_cmd_e6)

    # validate
    p_val = sub.add_parser("validate", help="Validate configs and mission spline feasibility.")
    p_val.add_argument("--mission", default="configs/missions/t1_basic_nav.json")
    p_val.add_argument("--vehicle", default="configs/vehicles/default_sara.yaml")
    p_val.add_argument("--rules", default="configs/competition_rules/teknofest_2027_sea.json")
    p_val.add_argument("--sensors", default="configs/sensors/default_suite.yaml")
    p_val.set_defaults(func=_cmd_validate)

    # export-schemas
    p_exp = sub.add_parser("export-schemas", help="Export Pydantic v2 JSON Schemas.")
    p_exp.add_argument("--output-dir", default="outputs/schemas")
    p_exp.set_defaults(func=_cmd_export_schemas)

    # hil
    p_hil = sub.add_parser(
        "hil",
        help="Run Hardware-in-the-Loop (HIL) bridge over UDP or USB-Serial.",
    )
    p_hil.add_argument("--transport", choices=["udp", "serial"], default="udp")
    p_hil.add_argument("--listen-host", default="127.0.0.1")
    p_hil.add_argument("--listen-port", type=int, default=9001)
    p_hil.add_argument("--remote-host", default="127.0.0.1")
    p_hil.add_argument("--remote-port", type=int, default=9002)
    p_hil.add_argument("--serial-port", default=None, help="e.g. COM5 or /dev/ttyACM0")
    p_hil.add_argument("--baudrate", type=int, default=115200)
    p_hil.add_argument("--realtime", action="store_true", help="Pace simulation at 1x wall clock.")
    p_hil.add_argument("--timeout-s", type=float, default=0.25)
    p_hil.add_argument("--max-duration-s", type=float, default=None)
    p_hil.add_argument("--mission", default="configs/missions/z1a_depth_maneuver.json")
    p_hil.add_argument("--vehicle", default="configs/vehicles/sara_realistic_field.yaml")
    p_hil.add_argument("--rules", default="configs/competition_rules/teknofest_2027_sea.json")
    p_hil.add_argument("--sensors", default="configs/sensors/realistic_field_suite.yaml")
    p_hil.add_argument("--seed", type=int, default=42)
    p_hil.add_argument("--run-id", default="hil_run")
    p_hil.add_argument("--output-csv", default=None)
    p_hil.add_argument(
        "--gui-url",
        default=None,
        help="Optional FastAPI URL (e.g. http://127.0.0.1:8000) for live 3D HIL viewing.",
    )
    p_hil.add_argument("--gui-stride", type=int, default=2)
    p_hil.set_defaults(func=_cmd_hil)

    # calibrate (Auto System-ID)
    p_cal = sub.add_parser(
        "calibrate",
        help="Auto System-ID: fit SARA physics parameters to a real pool/sea CSV log.",
    )
    p_cal.add_argument("--real-csv", required=True)
    p_cal.add_argument("--mapping", default=None, help="Optional YAML column-mapping adapter.")
    p_cal.add_argument("--vehicle", default="configs/vehicles/default_sara.yaml")
    p_cal.add_argument("--params", default=None, help="Comma-separated params to fit.")
    p_cal.add_argument("--stride", type=int, default=2)
    p_cal.add_argument("--max-evals", type=int, default=45)
    p_cal.add_argument("--output-dir", default="outputs/calibration")
    p_cal.set_defaults(func=_cmd_calibrate)

    # import-cad (.STL hull slicer)
    p_cad = sub.add_parser(
        "import-cad",
        help="Slice a CAD .STL hull mesh into exact SARA geometry & free-surface stations.",
    )
    p_cad.add_argument("--stl", required=True, help="Path to binary or ASCII .STL hull file.")
    p_cad.add_argument("--base-vehicle", default="configs/vehicles/default_sara.yaml")
    p_cad.add_argument("--vehicle-id", default="sara_cad_hull")
    p_cad.add_argument("--stations", type=int, default=21)
    p_cad.add_argument("--output-yaml", default="configs/vehicles/sara_cad_hull.yaml")
    p_cad.set_defaults(func=_cmd_import_cad)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
