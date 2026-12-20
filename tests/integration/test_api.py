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
