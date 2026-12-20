# SARA 3D PathPlanner & Underwater AUV Simulator (TEKNOFEST 2027)

Modular, open-source 3D PathPlanner and Software-in-the-Loop (SIL) AUV simulator for **SARA** (*Su Altı Roket Aracı*) competing in the **TEKNOFEST 2027 Underwater Rocket Competition**.

## Engineering Conventions
- **Units:** Strict SI throughout (`m`, `kg`, `N`, `s`); angles explicitly distinguish `_rad` vs. `_deg`.
- **Body Frame ($\{b\}$):** Origin $O_b$ at full-mission $C_G$; $+x_b$ forward (nose), $+y_b$ starboard, $+z_b$ down.
- **Field Frame ($\{n\}$, NED):** $+x_s$ shore to open water, $+y_s$ along shore (right-hand rule), $+z_s$ depth downward.
- **Attitude:** Internal unit-quaternion propagation (`[w, x, y, z]`) mapped to 3-2-1 Euler ($\psi$-$\theta$-$\phi$); positive pitch $\theta$ is nose up.
- **Three.js Rendering Mapping (Option A, $\det = +1$):** $X = x_s,\; Y = -z_s,\; Z = y_s$.

## Quick Start (Python 3.12 + `uv`)
```bash
uv sync --python 3.12 --extra api --extra dev
uv run ruff check src api tests
uv run pytest

# CLI usage
uv run sara-sim validate --mission configs/missions/t1_basic_nav.json
uv run sara-sim run --mission configs/missions/t1_basic_nav.json --output-csv outputs/t1.csv
uv run sara-sim run --mission configs/missions/t2_basic_launch.json --output-csv outputs/t2.csv
uv run sara-sim e2 --output-dir outputs/e2
uv run sara-sim e5 --mode oat --workers 4 --output-dir outputs/e5
uv run sara-sim e6 --mission configs/missions/t1_basic_nav.json --sil-csv outputs/t1.csv --output-dir outputs/e6
uv run sara-sim export-schemas --output-dir outputs/schemas
```

## 3D Mission Editor & Web GUI (Phase 2)
Start the FastAPI simulation backend and the Vite + React Three Fiber frontend in two terminals:

```bash
# Terminal 1: FastAPI REST & WebSocket SIL API (http://127.0.0.1:8000)
uv run sara-api

# Terminal 2: React Three Fiber 3D Mission Editor (http://localhost:5173)
cd web
npm install
npm run dev
```

Frontend verification commands (`web/`):
```bash
npm run typecheck
npm test
npm run build
```

## Architecture & Highlights
- **High-Fidelity 6-DOF & Exact 3-DOF Fossen Plant (`src/sara_sim/physics/`):**
  - Internal quaternion propagation with fixed-step RK4 and exact `[0, 2, 4]` vertical-plane 3-DOF projection (`< 1e-12` slice parity).
  - Myring/REMUS-100 baseline + ANSYS/Star-CCM+ CSV CFD swap interface (`csv_cfd_table`), ITTC-1957 Reynolds-dependent skin friction + Hoerner form factor, viscous slender-body lift, and Rule 3.4.22 tail propeller shroud stabilization & axial drag.
  - $K_T(J)/K_Q(J)$ propeller with axial roll reaction torque, Smogeli free-surface ventilation loss, momentum-theory fin suction inflow, and hot-swappable `X`/`+` 4-fin airfoil stall + servo lag/delay/slew dynamics.
  - Airy Froude-Krylov + wave-diffraction orbital inertia, shallow Kelvin wave-making drag, near-surface suction & water-entry slamming, above-water aerodynamic drag, solid seabed contact/friction, and nose hatch + wind-coupled 3-DOF model rocket ballistics.
- **Decoupled GNC, Estimator & Safety Stack (`src/sara_sim/gnc/`, `src/sara_sim/sensors/`):**
  - Clean `SensorFrame -> Estimator -> GNC -> ActuatorCmd` boundary ready for custom plugins and HIL bridges.
  - 3D cubic splines, curvature-feedforward + vertically damped 3D ILOS guidance, dynamic-pressure $1/u^2$ gain-scheduled PIDs with anti-windup, `X`/`+` priority allocation, 12-state Joseph-form Error-State EKF with lever-arm pressure compensation & NIS sanity gating, onboard 1-DOF hydrodynamic surge observer, shaft-power 4S LiPo discharge/sag, and Rule 3.5/3.7 latched fault aborts & hatch interlocks.
- **TEKNOFEST 2027 Scorer & E2/E5/E6 Analytics (`src/sara_sim/simulation/`, `src/sara_sim/analysis/`):**
  - Config-driven T1/T2 rulebook evaluator (`competition_rules.json` with `strict_literal_table` mode) plus automated headless **E2** (3-DOF verification), **E5** (parallel OAT/LHS sensitivity sweeps), and **E6** (planned vs. SIL vs. real SD-card CSV replay).
- **PathPlanner-Inspired 3D Mission Editor (`api/`, `web/`):**
  - FastAPI REST + live WebSocket SIL backend paired with a full-bleed React Three Fiber editor featuring `Basic | Advanced` progressive disclosure, 3D ghost AUV previews at every waypoint with interactive **Move (`T`)** & **Rotate (`R`)** gizmos, waypoint locking, animated Fresnel water with dynamic Kelvin V-wakes / breach splashes / propeller bubbles, anti-aliased 1 m/5 m/10 m NED grid, wall-clock accurate playback (`0.25x`–`4x`), live TEKNOFEST scorecards, and simultaneous multi-track real CSV overlay.

## License
[MIT License](LICENSE)
