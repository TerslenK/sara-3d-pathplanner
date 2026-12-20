"""Integration tests for FastAPI REST endpoints, CSV log upload, and live WebSocket SIL stream."""

from __future__ import annotations

from api.main import app
from fastapi.testclient import TestClient


def test_api_presets_rules_vehicle_mission_and_spline_eval() -> None:
    client = TestClient(app)

    assert client.get("/api/health").json()["status"] == "ok"

    presets = client.get("/api/presets").json()
    assert "t1_basic_nav" in presets["missions"]
    assert "t2_basic_launch" in presets["missions"]
    assert "default_sara" in presets["vehicles"]
    assert "teknofest_2027_sea" in presets["rules"]
    assert "default_sd_mapping" in presets["log_mappings"]

    rules = client.get("/api/rules/teknofest_2027_sea").json()
    assert rules["arena"]["x_max_m"] == 70.0

    veh = client.get("/api/vehicles/default_sara").json()
    assert veh["fins"]["layout"] == "X"

    t1 = client.get("/api/missions/t1_basic_nav").json()
    assert t1["mission_type"] == "T1"

    mirrored = client.post(
        "/api/missions/mirror", json={"mission": t1, "target_direction": "port"}
    ).json()
    assert mirrored["turn_direction"] == "port"
    assert mirrored["waypoints"][3]["y_m"] == -t1["waypoints"][3]["y_m"]

    sp = client.post(
        "/api/spline/evaluate",
        json={
            "waypoints": t1["waypoints"],
            "vehicle_id": "default_sara",
            "arena_preset": "teknofest_2027_sea",
            "sample_step_m": 0.5,
        },
    ).json()
    assert sp["feasible"] is True
    assert sp["violation_count"] == 0
    assert len(sp["points"]) > 50


def test_api_simulate_t2_and_real_log_import() -> None:
    client = TestClient(app)
    t2 = client.get("/api/missions/t2_basic_launch").json()

    resp = client.post(
        "/api/simulate",
        json={
            "mission": t2,
            "vehicle_id": "default_sara",
            "fin_layout": "X",
            "perfect_state": True,
            "seed": 42,
            "frame_stride": 4,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["evaluation"]["passed"] is True
    assert data["evaluation"]["total_score"] >= 240
    assert len(data["frames"]) > 40
    assert any(f["rocket_impacted"] == 1 for f in data["frames"])

    # Test real SD-card CSV upload with default_sd_mapping adapter
    sd_csv = (
        "# vehicle: SARA-Test\n"
        "timestamp_ms,state,fault_code,baro_depth_mm,imu_roll_rad,imu_pitch_rad,imu_yaw_rad,"
        "nav_x_m,nav_y_m,nav_z_m,nav_u_mps,thruster_rpm_cmd,batt_v,leak_flag\n"
        "0,DIVE_CORRIDOR,NONE,100,0,0,0,0.0,0.0,0.1,0.5,1200,16.2,0\n"
        "5000,PATH_FOLLOW,NONE,2000,0,0,0,10.0,0.2,2.0,1.8,1900,16.0,0\n"
    )
    upload = client.post(
        "/api/logs/import",
        files={"file": ("pool.csv", sd_csv.encode("utf-8"), "text/csv")},
        data={"mapping_id": "default_sd_mapping", "frame_stride": "1"},
    )
    assert upload.status_code == 200
    up_data = upload.json()
    assert up_data["frame_count"] == 2
    assert up_data["frames"][1]["est_x_m"] == 10.0
    assert up_data["frames"][1]["meas_depth_m"] == 2.0


def test_api_websocket_live_sil_streaming() -> None:
    client = TestClient(app)
    t2 = client.get("/api/missions/t2_basic_launch").json()

    frames_seen = 0
    completed = False
    with client.websocket_connect("/api/ws/simulate") as ws:
        ws.send_json(
            {
                "mission": t2,
                "vehicle_id": "default_sara",
                "perfect_state": True,
                "frame_stride": 10,
                "step_delay_ms": 0,
            }
        )
        while True:
            msg = ws.receive_json()
            if msg["type"] == "frame":
                frames_seen += 1
                if frames_seen == 5:
                    # Exercise stop control cleanly
                    ws.send_json({"action": "stop"})
            elif msg["type"] == "complete":
                completed = True
                break

    assert frames_seen >= 5
    assert completed is True


def test_api_vehicle_overrides_jonswap_and_e2_e5_analytics() -> None:
    client = TestClient(app)

    # All 4 Zorlu mission presets are exposed cleanly
    presets = client.get("/api/presets").json()
    for mid in ("z1a_depth_maneuver", "z1b_figure8", "z1_chained_nav", "z2_advanced_launch"):
        assert mid in presets["missions"]

    # Simulate Z1-A with JONSWAP irregular waves, wind, and live vehicle_overrides
    z1a = client.get("/api/missions/z1a_depth_maneuver").json()
    sim = client.post(
        "/api/simulate",
        json={
            "mission": z1a,
            "vehicle_id": "default_sara",
            "fin_layout": "X",
            "vehicle_overrides": {"drag_scale": 1.05, "max_rpm": 3000.0},
            "perfect_state": True,
            "enable_waves": True,
            "wave_model": "jonswap",
            "significant_wave_height_m": 0.18,
            "wind_ned_mps": [2.0, -1.0, 0.0],
            "seed": 17,
            "frame_stride": 5,
        },
    )
    assert sim.status_code == 200
    sim_data = sim.json()
    assert sim_data["evaluation"]["mission_type"] == "Z1-A"
    assert sim_data["evaluation"]["passed"] is True
    assert sim_data["evaluation"]["total_score"] >= 85

    # In-GUI E2 3-DOF analytics endpoint
    e2_resp = client.post(
        "/api/analytics/e2",
        json={
            "vehicle_id": "default_sara",
            "fin_layout": "X",
            "vehicle_overrides": {"drag_scale": 1.0},
            "water_density_kg_m3": 1025.0,
        },
    )
    assert e2_resp.status_code == 200
    e2 = e2_resp.json()
    assert e2["all_open_loop_stable"] is True
    assert len(e2["trim_points"]) == 6
    assert len(e2["step_series"]["time_s"]) > 20
    assert len(e2["t2_ascent_series"]["x_m"]) > 20

    # In-GUI E5 OAT sensitivity sweep endpoint (fast 1-parameter check)
    e5_resp = client.post(
        "/api/analytics/e5",
        json={
            "mission": z1a,
            "vehicle_id": "default_sara",
            "perfect_state": True,
            "parameters": {"drag_scale": [0.9, 1.1]},
            "seed": 42,
        },
    )
    assert e5_resp.status_code == 200
    e5 = e5_resp.json()
    assert e5["n_runs"] == 3
    assert e5["pass_rate"] >= 0.99
    assert len(e5["oat_sensitivity"]) == 1


def test_api_custom_markers_codegen_and_simulate() -> None:
    client = TestClient(app)
    z1a = client.get("/api/missions/z1a_depth_maneuver").json()
    z1a["event_markers"].append(
        {
            "name": "sonar_ping_marker",
            "event_type": "CUSTOM",
            "command_name": "fire_sonar_ping",
            "color": "#ec4899",
            "trigger_mode": "arc_length",
            "arc_length_m": 12.0,
            "params": {"freq_khz": 200, "gain": 1.5},
        }
    )

    py_resp = client.post(
        "/api/missions/codegen",
        json={"mission": z1a, "language": "python"},
    )
    assert py_resp.status_code == 200
    py_data = py_resp.json()
    assert py_data["language"] == "python"
    assert py_data["filename"].endswith("_commands.py")
    assert '@named_commands.command("fire_sonar_ping")' in py_data["code"]
    compile(py_data["code"], py_data["filename"], "exec")

    cpp_resp = client.post(
        "/api/missions/codegen",
        json={"mission": z1a, "language": "cpp"},
    )
    assert cpp_resp.status_code == 200
    cpp_data = cpp_resp.json()
    assert cpp_data["language"] == "cpp"
    assert cpp_data["filename"].endswith("_commands.hpp")
    assert 'cmds["fire_sonar_ping"]' in cpp_data["code"]

    sim_resp = client.post(
        "/api/simulate",
        json={
            "mission": z1a,
            "vehicle_id": "default_sara",
            "perfect_state": True,
            "frame_stride": 5,
        },
    )
    assert sim_resp.status_code == 200
    sim = sim_resp.json()
    assert any(ev["code"] == "EVENT_CUSTOM" for ev in sim["events"])
    assert any("fire_sonar_ping" in ev["detail"] for ev in sim["events"])
    assert sim["evaluation"]["passed"] is True
