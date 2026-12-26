"""Example external board autopilot (Raspberry Pi / Jetson / PC) speaking SARA UDP HIL.

Usage (two terminals):
  Terminal 1 (External autopilot board):
      uv run python examples/hil/python_udp_autopilot.py

  Terminal 2 (SARA 6-DOF Physics + Realistic Sensors):
      uv run sara-sim hil --transport udp --mission configs/missions/z1a_depth_maneuver.json
"""

from __future__ import annotations

import argparse

import numpy as np

from sara_sim.config import load_competition_rules, load_mission_config, load_vehicle_config
from sara_sim.core.types import FSMState
from sara_sim.gnc import ErrorStateEKF, GNCStack
from sara_sim.hil import (
    SensorPacket,
    UdpHILTransport,
    actuator_cmd_to_packet,
    packet_to_sensor_frame,
    parse_hil_line,
    serialize_hil_packet,
)
from sara_sim.planning import MissionPlan


def main() -> None:
    parser = argparse.ArgumentParser(description="External UDP HIL autopilot example for SARA.")
    parser.add_argument("--listen-host", default="127.0.0.1")
    parser.add_argument("--listen-port", type=int, default=9002)
    parser.add_argument("--sim-host", default="127.0.0.1")
    parser.add_argument("--sim-port", type=int, default=9001)
    parser.add_argument("--mission", default="configs/missions/z1a_depth_maneuver.json")
    parser.add_argument("--vehicle", default="configs/vehicles/sara_realistic_field.yaml")
    parser.add_argument("--rules", default="configs/competition_rules/teknofest_2027_sea.json")
    parser.add_argument("--dt-s", type=float, default=0.02)
    args = parser.parse_args()

    vehicle = load_vehicle_config(args.vehicle)
    mission = load_mission_config(args.mission)
    rules = load_competition_rules(args.rules)

    plan = MissionPlan(mission)
    gnc = GNCStack(
        vehicle=vehicle,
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

    print(
        f"External HIL Autopilot ready on {args.listen_host}:{args.listen_port} "
        f"(waiting for SARA simulator on {args.sim_host}:{args.sim_port})..."
    )
    with UdpHILTransport(
        listen_host=args.listen_host,
        listen_port=args.listen_port,
        remote_host=args.sim_host,
        remote_port=args.sim_port,
    ) as link:
        while True:
            line = link.recv_line(timeout_s=5.0)
            if line is None:
                continue
            pkt = parse_hil_line(line)
            if not isinstance(pkt, SensorPacket):
                continue

            sf = packet_to_sensor_frame(pkt)
            est = ekf.step(sf, args.dt_s)
            out = gnc.step(sf, est, args.dt_s)

            done = out.fsm_state in {FSMState.COMPLETE, FSMState.ABORT_FAILSAFE}
            act_pkt = actuator_cmd_to_packet(
                out.cmd,
                seq=pkt.seq,
                fsm_state=out.fsm_state,
                mission_complete=done,
            )
            act_pkt.est_pos_ned_m = (
                float(est.pos_ned_m[0]),
                float(est.pos_ned_m[1]),
                float(est.pos_ned_m[2]),
            )
            act_pkt.est_vel_body_mps = (
                float(est.vel_body_mps[0]),
                float(est.vel_body_mps[1]),
                float(est.vel_body_mps[2]),
            )
            act_pkt.est_euler_deg = (
                float(np.degrees(est.euler_rad[0])),
                float(np.degrees(est.euler_rad[1])),
                float(np.degrees(est.euler_rad[2])),
            )
            link.send_line(serialize_hil_packet(act_pkt))
            if done:
                print(f"Mission ended in state {out.fsm_state.value} at t={pkt.time_s:.2f}s")
                break


if __name__ == "__main__":
    main()
