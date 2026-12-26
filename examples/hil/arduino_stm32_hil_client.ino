// SARA Hardware-in-the-Loop (HIL) USB-Serial Client for Arduino / Teensy / STM32
//
// Wire Protocol (115200 baud, NDJSON):
//   PC -> MCU: {"type":"sensor","seq":42,"time_s":0.84,"depth_m":1.98,"ahrs_euler_deg":[0.1,-2.5,0.4],"leak_detected":false,...}\n
//   MCU -> PC: {"type":"actuator","seq":42,"prop_rpm_cmd":1850.0,"fin_deflections_deg":[-2.0,-2.0,2.0,2.0],"hatch_open_cmd":false,"rocket_release_cmd":false,"emergency_cutoff":false,"fsm_state":"PATH_FOLLOW"}\n
//
// Pair on PC with:
//   uv sync --extra hil
//   uv run sara-sim hil --transport serial --serial-port COM5 --baudrate 115200 --realtime

#include <Arduino.h>
#include <ArduinoJson.h>

static constexpr float TARGET_DEPTH_M = 2.0f;
static constexpr float CRUISE_RPM = 1850.0f;
static constexpr float MAX_FIN_DEG = 20.0f;

String rxLine;

static float clampf(float x, float lo, float hi) {
  return (x < lo) ? lo : ((x > hi) ? hi : x);
}

void setup() {
  Serial.begin(115200);
  rxLine.reserve(512);
}

void loop() {
  while (Serial.available() > 0) {
    char c = static_cast<char>(Serial.read());
    if (c == '\n') {
      if (rxLine.length() > 2) {
        StaticJsonDocument<512> inDoc;
        DeserializationError err = deserializeJson(inDoc, rxLine);
        if (!err && strcmp(inDoc["type"] | "", "sensor") == 0) {
          uint32_t seq = inDoc["seq"] | 0;
          float depth_m = inDoc["depth_m"] | 0.0f;
          float roll_deg = inDoc["ahrs_euler_deg"][0] | 0.0f;
          float pitch_deg = inDoc["ahrs_euler_deg"][1] | 0.0f;
          float yaw_deg = inDoc["ahrs_euler_deg"][2] | 0.0f;
          bool leak = inDoc["leak_detected"] | false;
          float batt_v = inDoc["battery_voltage_v"] | 16.4f;

          // TEKNOFEST Rule 3.5.35 safety cutoff on leak or critical battery
          bool emergency = leak || (batt_v < 13.0f);

          // Simple cascaded depth -> pitch -> X-tail fin controller example
          float depth_err = TARGET_DEPTH_M - depth_m;
          float target_pitch_deg = clampf(-12.0f * depth_err, -20.0f, 20.0f);
          float pitch_cmd = clampf(0.85f * (target_pitch_deg - pitch_deg), -MAX_FIN_DEG, MAX_FIN_DEG);
          float roll_cmd = clampf(-0.45f * roll_deg, -8.0f, 8.0f);
          float yaw_cmd = clampf(-0.55f * yaw_deg, -10.0f, 10.0f);

          // X-tail fin mixing (Fin 1..4 CW from top looking forward)
          float f1 = clampf(-pitch_cmd + roll_cmd + yaw_cmd, -MAX_FIN_DEG, MAX_FIN_DEG);
          float f2 = clampf(-pitch_cmd + roll_cmd - yaw_cmd, -MAX_FIN_DEG, MAX_FIN_DEG);
          float f3 = clampf( pitch_cmd + roll_cmd - yaw_cmd, -MAX_FIN_DEG, MAX_FIN_DEG);
          float f4 = clampf( pitch_cmd + roll_cmd + yaw_cmd, -MAX_FIN_DEG, MAX_FIN_DEG);

          StaticJsonDocument<320> outDoc;
          outDoc["type"] = "actuator";
          outDoc["seq"] = seq;
          outDoc["prop_rpm_cmd"] = emergency ? 0.0f : CRUISE_RPM;
          JsonArray fins = outDoc.createNestedArray("fin_deflections_deg");
          fins.add(emergency ? 0.0f : f1);
          fins.add(emergency ? 0.0f : f2);
          fins.add(emergency ? 0.0f : f3);
          fins.add(emergency ? 0.0f : f4);
          outDoc["hatch_open_cmd"] = false;
          outDoc["rocket_release_cmd"] = false;
          outDoc["emergency_cutoff"] = emergency;
          outDoc["fsm_state"] = emergency ? "ABORT_FAILSAFE" : "PATH_FOLLOW";

          serializeJson(outDoc, Serial);
          Serial.println();
        }
      }
      rxLine = "";
    } else if (c != '\r') {
      rxLine += c;
    }
  }
}
