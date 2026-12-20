"""Config-driven TEKNOFEST 2027 Temel (T1/T2) & Zorlu (Z1-A/Z1-B/Z1/Z2) rule & score evaluator.

Honors official rules:
- Rules 4.1.7 / 6.2.6: First 10 m validity gate (fail => 0 pts, invalid run).
- Rules 6.2.7 / 6.4.1: First 10 m transit excluded from cruise depth error & mission timer.
- Rule 6.2.8: Positive and negative depth deviations do not cancel (time-weighted MAE).
- Rule 6.2.11: Highest-scoring matching criterion band is selected.
- Rule 6.5.4 / 6.7: Negative net buoyancy deducts 5 pts from finish zone score (floored at 0).
- Rules 6.6.5-6.6.6: Rocket separation & flight require surface nose, open hatch, no collision.
- Rules 6.7-6.9: Zorlu Z1-A (4 m depth), Z1-B (opposite-loop figure-8 around 40/50 m buoys),
  Z1 chained (300 s single timer), and Z2 (5 m dive / 6 m hard max, +45 deg, 4x4 m target square).
- Configurable ``strict_literal_table`` flag handles PDF Table 6.3-6.7 edge cases cleanly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from sara_sim.config.schemas import CompetitionRulesConfig, ScoringBand, TimeBand
from sara_sim.core.frames import wrap_angle_deg
from sara_sim.core.types import FaultCode, FSMState
from sara_sim.telemetry.logger import TelemetryRow


@dataclass(frozen=True, slots=True)
class CriterionScore:
    """Detailed evaluation for one TEKNOFEST scoring criterion (e.g., T1.1 or T2.4)."""

    code: str
    points: int
    max_points: int
    metric_value: float | None
    metric_unit: str
    detail: str


@dataclass(slots=True)
class MissionEvaluation:
    """Complete TEKNOFEST 2027 mission scoring and pass/fail breakdown."""

    mission_type: str
    valid: bool
    passed: bool
    aborted: bool
    timed_out: bool
    total_score: int
    max_score: int
    pass_threshold: int
    scored_duration_s: float
    strict_literal_table: bool
    abort_fault: FaultCode = FaultCode.NONE
    criteria: list[CriterionScore] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _in_any_range(value: float, ranges: list[tuple[float, float]], tol: float = 1e-9) -> bool:
    return any((lo - tol) <= value <= (hi + tol) for lo, hi in ranges)


def _score_bands(value: float, bands: list[ScoringBand]) -> int:
    """Select the highest applicable band score per TEKNOFEST Rule 6.2.11."""
    best = 0
    for band in bands:
        if _in_any_range(value, band.ranges):
            best = max(best, band.points)
    return best


def _score_time(duration_s: float, time_bands: list[TimeBand]) -> int:
    for band in sorted(time_bands, key=lambda b: b.max_time_s):
        if duration_s <= band.max_time_s + 1e-9:
            return band.points
    return 0


def _evaluate_common_start(
    rows: list[TelemetryRow],
    rules: CompetitionRulesConfig,
    code: str,
) -> tuple[CriterionScore, float | None, int | None]:
    """Evaluate T1.1 / T2.1 first-10 m validity gate and return (score, t_cross_10m, cross_idx)."""
    cs = rules.common_start
    x_gate = cs.corridor_length_m

    cross_idx: int | None = None
    for i, row in enumerate(rows):
        if row.true_x_m >= x_gate:
            cross_idx = i
            break

    if cross_idx is None:
        return (
            CriterionScore(
                code=code,
                points=0,
                max_points=cs.full_both_criteria_pts,
                metric_value=None,
                metric_unit="m",
                detail="Vehicle never reached the 10 m start line.",
            ),
            None,
            None,
        )

    # Linear interpolation to exact x = 10.0 m crossing
    r1 = rows[cross_idx]
    if cross_idx > 0 and r1.true_x_m > rows[cross_idx - 1].true_x_m:
        r0 = rows[cross_idx - 1]
        frac = (x_gate - r0.true_x_m) / (r1.true_x_m - r0.true_x_m)
        t_cross = r0.time_s + frac * (r1.time_s - r0.time_s)
        h_cross = r0.true_z_m + frac * (r1.true_z_m - r0.true_z_m)
        dyaw = wrap_angle_deg(r1.true_yaw_deg - r0.true_yaw_deg)
        yaw_cross = wrap_angle_deg(r0.true_yaw_deg + frac * dyaw)
    else:
        t_cross = r1.time_s
        h_cross = r1.true_z_m
        yaw_cross = r1.true_yaw_deg

    w_deg = abs(wrap_angle_deg(yaw_cross - 0.0))

    h_full = cs.full_depth_range_m[0] <= h_cross <= cs.full_depth_range_m[1]
    w_full = w_deg <= cs.full_heading_dev_max_deg

    h_part_ranges = [cs.partial_depth_range_literal_m]
    if not rules.strict_literal_table:
        h_part_ranges.append(cs.partial_depth_range_shallow_m)
    h_part = _in_any_range(h_cross, h_part_ranges)
    w_part = cs.partial_heading_dev_range_deg[0] <= w_deg <= cs.partial_heading_dev_range_deg[1]

    # Pick highest applicable scoring rule (Rule 6.2.11)
    pts = 0
    if h_full and w_full:
        pts = cs.full_both_criteria_pts
    else:
        if h_full or w_full:
            pts = max(pts, cs.full_single_criterion_pts)
        if h_part and w_part:
            pts = max(pts, cs.partial_both_criteria_pts)
        if not rules.strict_literal_table and (h_full or h_part) and (w_full or w_part):
            pts = max(pts, cs.partial_both_criteria_pts)
        if h_part or w_part:
            pts = max(pts, cs.partial_single_criterion_pts)

    return (
        CriterionScore(
            code=code,
            points=pts,
            max_points=cs.full_both_criteria_pts,
            metric_value=h_cross,
            metric_unit="m",
            detail=f"At x=10 m: h={h_cross:.2f} m, |dpsi|={w_deg:.1f} deg.",
        ),
        t_cross,
        cross_idx,
    )


def _find_mission_end(rows: list[TelemetryRow]) -> tuple[float, bool, FaultCode, int]:
    """Return (end_time_s, aborted, abort_fault, end_idx) when mission completes or aborts."""
    for i, r in enumerate(rows):
        if r.fsm_state == FSMState.ABORT_FAILSAFE.value:
            fault = FaultCode(r.active_fault) if r.active_fault else FaultCode.NONE
            return (r.time_s, True, fault, i)
        if r.fsm_state == FSMState.COMPLETE.value:
            return (r.time_s, False, FaultCode.NONE, i)
    return (rows[-1].time_s, False, FaultCode.NONE, len(rows) - 1)


def _time_weighted_abs_depth_error(
    rows: list[TelemetryRow], target_depth_m: float
) -> tuple[float, float]:
    """Return (time_weighted_mae_m, time_weighted_mean_depth_m) over ``rows`` (Rule 6.2.8)."""
    if len(rows) == 0:
        return (float("inf"), 0.0)
    if len(rows) == 1:
        return (abs(rows[0].true_z_m - target_depth_m), rows[0].true_z_m)

    total_dt = 0.0
    sum_abs_err = 0.0
    sum_depth = 0.0
    for i in range(1, len(rows)):
        dt = max(0.0, rows[i].time_s - rows[i - 1].time_s)
        z_mid = 0.5 * (rows[i].true_z_m + rows[i - 1].true_z_m)
        sum_abs_err += abs(z_mid - target_depth_m) * dt
        sum_depth += z_mid * dt
        total_dt += dt
    if total_dt <= 1e-12:
        return (abs(rows[0].true_z_m - target_depth_m), rows[0].true_z_m)
    return (sum_abs_err / total_dt, sum_depth / total_dt)


def evaluate_t1(
    rows: list[TelemetryRow],
    rules: CompetitionRulesConfig,
    net_buoyancy_n: float = 3.0,
) -> MissionEvaluation:
    """Evaluate TEKNOFEST 2027 Temel Gorev T1 (300 pts max, 150 pass threshold)."""
    t1 = rules.t1
    if not rows:
        return MissionEvaluation(
            mission_type="T1",
            valid=False,
            passed=False,
            aborted=True,
            timed_out=False,
            total_score=0,
            max_score=t1.max_points,
            pass_threshold=t1.pass_threshold_points,
            scored_duration_s=0.0,
            strict_literal_table=rules.strict_literal_table,
            notes=["Empty telemetry log."],
        )

    t_end, aborted, abort_fault, idx_end = _find_mission_end(rows)
    c_start, t_10m, idx_10m = _evaluate_common_start(rows[: idx_end + 1], rules, code="T1.1")
    t_scored = max(0.0, t_end - t_10m) if t_10m is not None else t_end
    timed_out = t_scored > t1.max_duration_s or abort_fault == FaultCode.MISSION_TIMEOUT

    if c_start.points == 0 or t_10m is None or idx_10m is None or idx_10m > idx_end:
        return MissionEvaluation(
            mission_type="T1",
            valid=False,
            passed=False,
            aborted=aborted,
            timed_out=timed_out,
            total_score=0,
            max_score=t1.max_points,
            pass_threshold=t1.pass_threshold_points,
            scored_duration_s=t_scored,
            strict_literal_table=rules.strict_literal_table,
            abort_fault=abort_fault,
            criteria=[c_start],
            notes=["First 10 m validity gate failed (Rules 4.1.7 / 6.2.6): total score = 0."],
        )

    active_rows = rows[idx_10m : idx_end + 1]

    # T1.2 Outbound to 50 m turnaround start
    turn_start_idx: int | None = None
    turn_start_x: float | None = None
    for k, r in enumerate(active_rows):
        if r.true_x_m >= 25.0 and abs(wrap_angle_deg(r.true_yaw_deg)) >= 20.0:
            turn_start_idx = k
            turn_start_x = r.true_x_m
            break
    pts_t12 = (
        _score_bands(turn_start_x, t1.outbound_turn_x_bands) if turn_start_x is not None else 0
    )
    c_t12 = CriterionScore(
        code="T1.2",
        points=pts_t12,
        max_points=70,
        metric_value=turn_start_x,
        metric_unit="m",
        detail=(
            f"Turn initiated at x={turn_start_x:.2f} m."
            if turn_start_x is not None
            else "No outbound U-turn detected."
        ),
    )

    # T1.3 Return 180 deg maneuver (requires actual shoreward progress per Rule 6.5.2)
    pts_t13 = 0
    return_dev_deg: float | None = None
    if turn_start_idx is not None:
        post_turn = active_rows[turn_start_idx:]
        max_x_idx = max(range(len(post_turn)), key=lambda i: post_turn[i].true_x_m)
        max_x = post_turn[max_x_idx].true_x_m
        return_leg = post_turn[max_x_idx:]
        shore_progress_m = max_x - min(r.true_x_m for r in return_leg) if return_leg else 0.0
        aligned_return = [
            r for r in return_leg if abs(wrap_angle_deg(r.true_yaw_deg - 180.0)) <= 45.0
        ]
        if shore_progress_m >= 5.0 and aligned_return:
            devs = [abs(wrap_angle_deg(r.true_yaw_deg - 180.0)) for r in aligned_return]
            return_dev_deg = sum(devs) / len(devs)
            rb = t1.return_heading_dev_bands_deg
            full_rng = (
                rb.full_range_literal_deg
                if rules.strict_literal_table
                else rb.full_range_continuous_deg
            )
            if full_rng[0] - 1e-9 <= return_dev_deg <= full_rng[1] + 1e-9:
                pts_t13 = rb.full_points
            pts_t13 = max(pts_t13, _score_bands(return_dev_deg, rb.partial_bands))
    c_t13 = CriterionScore(
        code="T1.3",
        points=pts_t13,
        max_points=50,
        metric_value=return_dev_deg,
        metric_unit="deg",
        detail=(
            f"Mean return heading dev from 180 deg: {return_dev_deg:.2f} deg."
            if return_dev_deg is not None
            else "Insufficient shoreward return progress."
        ),
    )

    # T1.4 Return to 15 m finish & safe shutdown (surfacing + negative buoyancy penalty)
    completed_safely = (not aborted) and (rows[idx_end].fsm_state == FSMState.COMPLETE.value)
    post_end_rows = rows[idx_end:]
    surfaced_at_finish = (
        any(r.true_z_m <= 0.35 for r in post_end_rows) or rows[idx_end].true_z_m <= 0.35
    )
    finish_x = rows[idx_end].true_x_m
    if completed_safely and surfaced_at_finish:
        pts_t14 = _score_bands(finish_x, t1.finish_zone.x_bands_m)
        if net_buoyancy_n < 0.0 and pts_t14 > 0:
            pts_t14 = max(0, pts_t14 - t1.finish_zone.negative_buoyancy_penalty_pts)
    else:
        pts_t14 = 0
    c_t14 = CriterionScore(
        code="T1.4",
        points=pts_t14,
        max_points=70,
        metric_value=finish_x,
        metric_unit="m",
        detail=(
            f"Finish x={finish_x:.2f} m, safe_shutdown={completed_safely}, "
            f"surfaced={surfaced_at_finish}, F_net={net_buoyancy_n:+.1f} N."
        ),
    )

    # T1.5 Cruise depth tracking at 2 m (excluding first 10 m and final finish ascent)
    cruise_rows = [
        r
        for r in active_rows
        if r.fsm_state == FSMState.PATH_FOLLOW.value
        and abs(r.ref_z_m - t1.cruise_depth.target_depth_m) <= 0.15
    ]
    if not cruise_rows:
        cruise_rows = active_rows
    mae_z, mean_z = _time_weighted_abs_depth_error(cruise_rows, t1.cruise_depth.target_depth_m)
    if rules.strict_literal_table:
        pts_t15 = _score_bands(mean_z, t1.cruise_depth.literal_depth_bands_m)
    else:
        pts_t15 = _score_bands(mae_z, t1.cruise_depth.continuous_abs_error_bands_m)
    c_t15 = CriterionScore(
        code="T1.5",
        points=pts_t15,
        max_points=55,
        metric_value=mae_z,
        metric_unit="m",
        detail=f"Cruise time-weighted depth MAE={mae_z:.3f} m (mean z={mean_z:.3f} m).",
    )

    # T1.6 Time score
    pts_t16 = (
        _score_time(t_scored, rules.time_bands_temel) if (completed_safely and not timed_out) else 0
    )
    c_t16 = CriterionScore(
        code="T1.6",
        points=pts_t16,
        max_points=25,
        metric_value=t_scored,
        metric_unit="s",
        detail=f"Scored mission duration (post-10 m): {t_scored:.2f} s.",
    )

    criteria = [c_start, c_t12, c_t13, c_t14, c_t15, c_t16]
    total = sum(c.points for c in criteria)
    passed = (not aborted) and (not timed_out) and (total >= t1.pass_threshold_points)

    return MissionEvaluation(
        mission_type="T1",
        valid=True,
        passed=passed,
        aborted=aborted,
        timed_out=timed_out,
        total_score=total,
        max_score=t1.max_points,
        pass_threshold=t1.pass_threshold_points,
        scored_duration_s=t_scored,
        strict_literal_table=rules.strict_literal_table,
        abort_fault=abort_fault,
        criteria=criteria,
    )


def evaluate_t2(
    rows: list[TelemetryRow],
    rules: CompetitionRulesConfig,
) -> MissionEvaluation:
    """Evaluate TEKNOFEST 2027 Temel Gorev T2 (300 pts max, 150 pass threshold)."""
    t2 = rules.t2
    if not rows:
        return MissionEvaluation(
            mission_type="T2",
            valid=False,
            passed=False,
            aborted=True,
            timed_out=False,
            total_score=0,
            max_score=t2.max_points,
            pass_threshold=t2.pass_threshold_points,
            scored_duration_s=0.0,
            strict_literal_table=rules.strict_literal_table,
            notes=["Empty telemetry log."],
        )

    t_end, aborted, abort_fault, idx_end = _find_mission_end(rows)
    c_start, t_10m, idx_10m = _evaluate_common_start(rows[: idx_end + 1], rules, code="T2.1")
    t_scored = max(0.0, t_end - t_10m) if t_10m is not None else t_end
    timed_out = t_scored > t2.max_duration_s or abort_fault == FaultCode.MISSION_TIMEOUT

    if c_start.points == 0 or t_10m is None or idx_10m is None or idx_10m > idx_end:
        return MissionEvaluation(
            mission_type="T2",
            valid=False,
            passed=False,
            aborted=aborted,
            timed_out=timed_out,
            total_score=0,
            max_score=t2.max_points,
            pass_threshold=t2.pass_threshold_points,
            scored_duration_s=t_scored,
            strict_literal_table=rules.strict_literal_table,
            abort_fault=abort_fault,
            criteria=[c_start],
            notes=["First 10 m validity gate failed (Rules 4.1.7 / 6.2.6): total score = 0."],
        )

    active_rows = rows[idx_10m : idx_end + 1]

    # T2.2 Cruise to 30 m dive start
    dive_idx: int | None = None
    for k, r in enumerate(active_rows):
        if r.true_x_m >= 18.0 and (r.true_z_m >= 2.25 or r.ref_z_m >= 2.25):
            dive_idx = k
            break
    dive_start_x = active_rows[dive_idx].true_x_m if dive_idx is not None else None
    pre_dive_rows = active_rows[:dive_idx] if dive_idx is not None else active_rows
    cruise_ez, _ = _time_weighted_abs_depth_error(pre_dive_rows, 2.0)

    ob = t2.outbound_dive_start
    pts_t22 = 0
    if dive_start_x is not None:
        if (
            ob.full_x_range_m[0] <= dive_start_x <= ob.full_x_range_m[1]
            and cruise_ez <= ob.full_abs_ez_max_m
        ):
            pts_t22 = max(pts_t22, ob.full_points)
        p1_ez = (
            ob.partial1_abs_ez_literal_m
            if rules.strict_literal_table
            else ob.partial1_abs_ez_continuous_m
        )
        if (ob.partial1_x_range_m[0] <= dive_start_x <= ob.partial1_x_range_m[1]) or (
            p1_ez[0] <= cruise_ez <= p1_ez[1]
        ):
            pts_t22 = max(pts_t22, ob.partial1_points)
        if (ob.partial2_x_range_m[0] <= dive_start_x <= ob.partial2_x_range_m[1]) or (
            ob.partial2_abs_ez_range_m[0] <= cruise_ez <= ob.partial2_abs_ez_range_m[1]
        ):
            pts_t22 = max(pts_t22, ob.partial2_points)
    c_t22 = CriterionScore(
        code="T2.2",
        points=pts_t22,
        max_points=40,
        metric_value=dive_start_x,
        metric_unit="m",
        detail=(
            f"Dive start x={dive_start_x:.2f} m, outbound depth MAE={cruise_ez:.3f} m."
            if dive_start_x is not None
            else "No 3 m dive segment detected."
        ),
    )

    # T2.3 Dive to 3 m depth
    max_z_idx = max(range(len(active_rows)), key=lambda i: active_rows[i].true_z_m)
    z_max = active_rows[max_z_idx].true_z_m
    z_diff = abs(z_max - t2.dive_depth.target_depth_m)
    pts_t23 = _score_bands(z_diff, t2.dive_depth.abs_diff_bands_m)
    c_t23 = CriterionScore(
        code="T2.3",
        points=pts_t23,
        max_points=50,
        metric_value=z_max,
        metric_unit="m",
        detail=f"z_max={z_max:.3f} m (|z_max - 3 m|={z_diff:.3f} m).",
    )

    # Identify launch ascent start and first surface breach
    ascent_start_idx: int | None = None
    for k, r in enumerate(active_rows):
        if r.fsm_state == FSMState.LAUNCH_ASCENT.value:
            ascent_start_idx = k
            break
    if ascent_start_idx is None:
        ascent_start_idx = max_z_idx

    breach_row: TelemetryRow | None = None
    for r in active_rows[ascent_start_idx:]:
        if r.true_z_m <= 0.30:
            breach_row = r
            break

    # T2.4 Surfacing body pitch angle (+30 deg target)
    surf_pitch_deg = breach_row.true_pitch_deg if breach_row is not None else None
    pts_t24 = (
        _score_bands(surf_pitch_deg, t2.surfacing_pitch_deg.bands_deg)
        if surf_pitch_deg is not None
        else 0
    )
    c_t24 = CriterionScore(
        code="T2.4",
        points=pts_t24,
        max_points=50,
        metric_value=surf_pitch_deg,
        metric_unit="deg",
        detail=(
            f"Surfacing body pitch theta={surf_pitch_deg:.2f} deg."
            if surf_pitch_deg is not None
            else "Vehicle did not breach surface during launch ascent."
        ),
    )

    # T2.5 Controlled ascent time yt (from ascent start/bottom to first surface breach)
    yt_s: float | None = None
    pts_t25 = 0
    if breach_row is not None:
        yt_s = max(0.0, breach_row.time_s - active_rows[ascent_start_idx].time_s)
        bands_t25 = (
            t2.ascent_time_s.literal_bands_s
            if rules.strict_literal_table
            else t2.ascent_time_s.continuous_bands_s
        )
        pts_t25 = _score_bands(yt_s, bands_t25)
    c_t25 = CriterionScore(
        code="T2.5",
        points=pts_t25,
        max_points=15,
        metric_value=yt_s,
        metric_unit="s",
        detail=(
            f"Controlled ascent time yt={yt_s:.2f} s."
            if yt_s is not None
            else "No controlled ascent completion."
        ),
    )

    # T2.6 Hatch opening
    max_hatch = max(r.hatch_open_frac for r in rows)
    if max_hatch >= 0.99:
        pts_t26 = t2.hatch_points.full_open
    elif max_hatch >= 0.60:
        pts_t26 = t2.hatch_points.partial_open
    else:
        pts_t26 = 0
    c_t26 = CriterionScore(
        code="T2.6",
        points=pts_t26,
        max_points=15,
        metric_value=max_hatch,
        metric_unit="frac",
        detail=f"Max physical hatch opening fraction={max_hatch:.2f}.",
    )

    # T2.7 Rocket separation (Rules 6.6.5-6.6.6: surface nose, fully open hatch, no collision)
    had_collision = any(r.hatch_collision == 1 for r in rows)
    separated = any(r.rocket_attached == 0 for r in rows)
    clean_sep = (
        separated and (not had_collision) and (max_hatch >= 0.99) and (breach_row is not None)
    )
    pts_t27 = t2.separation_points.clean_separation if clean_sep else 0
    c_t27 = CriterionScore(
        code="T2.7",
        points=pts_t27,
        max_points=50,
        metric_value=1.0 if clean_sep else 0.0,
        metric_unit="bool",
        detail=(
            f"separated={separated}, hatch_collision={had_collision}, "
            f"full_hatch={max_hatch >= 0.99}."
        ),
    )

    # T2.8 Rocket flight distance mr_x (non-energetic model rocket ballistic range)
    impacted_rows = [r for r in rows if r.rocket_impacted == 1]
    mr_x = impacted_rows[-1].rocket_mr_x_m if impacted_rows else None
    in_safety_zone = False
    if impacted_rows and clean_sep:
        imp_r = impacted_rows[-1]
        in_safety_zone = (
            not math.isnan(imp_r.rocket_pos_x_m)
            and imp_r.rocket_pos_x_m <= rules.arena.x_max_m
            and rules.arena.y_min_m <= imp_r.rocket_pos_y_m <= rules.arena.y_max_m
            and imp_r.rocket_mr_x_m <= rules.arena.rocket_safety_radius_m
        )
    pts_t28 = (
        _score_bands(mr_x, t2.rocket_flight_distance_m)
        if (clean_sep and mr_x is not None and in_safety_zone)
        else 0
    )
    c_t28 = CriterionScore(
        code="T2.8",
        points=pts_t28,
        max_points=25,
        metric_value=mr_x,
        metric_unit="m",
        detail=(
            f"Rocket horizontal flight distance mr_x={mr_x:.2f} m (in_safe_zone={in_safety_zone})."
            if mr_x is not None
            else "Model rocket did not complete ballistic flight."
        ),
    )

    # T2.9 Time score
    completed_safely = (not aborted) and (rows[idx_end].fsm_state == FSMState.COMPLETE.value)
    pts_t29 = (
        _score_time(t_scored, rules.time_bands_temel) if (completed_safely and not timed_out) else 0
    )
    c_t29 = CriterionScore(
        code="T2.9",
        points=pts_t29,
        max_points=25,
        metric_value=t_scored,
        metric_unit="s",
        detail=f"Scored mission duration (post-10 m): {t_scored:.2f} s.",
    )

    criteria = [c_start, c_t22, c_t23, c_t24, c_t25, c_t26, c_t27, c_t28, c_t29]
    total = sum(c.points for c in criteria)
    passed = (not aborted) and (not timed_out) and (total >= t2.pass_threshold_points)

    return MissionEvaluation(
        mission_type="T2",
        valid=True,
        passed=passed,
        aborted=aborted,
        timed_out=timed_out,
        total_score=total,
        max_score=t2.max_points,
        pass_threshold=t2.pass_threshold_points,
        scored_duration_s=t_scored,
        strict_literal_table=rules.strict_literal_table,
        abort_fault=abort_fault,
        criteria=criteria,
    )


def _evaluate_z1a_start(
    rows: list[TelemetryRow],
    rules: CompetitionRulesConfig,
) -> tuple[CriterionScore, float | None, int | None]:
    """Evaluate Z1-A.1 (Table 6.5: 30 full / 10 one-full or both-partial / 3 single-partial)."""
    c_base, t_10m, cross_idx = _evaluate_common_start(rows, rules, code="Z1-A.1")
    if t_10m is None or cross_idx is None:
        return (c_base, None, None)
    # Table 6.5 uses 10 pts for both-partial (vs 15 in T1/T2) and 2.5 -> 3 pts for one-partial
    pts = c_base.points
    if pts == rules.common_start.partial_both_criteria_pts:
        pts = 10
    elif pts == rules.common_start.partial_single_criterion_pts:
        pts = 3
    return (
        CriterionScore(
            code="Z1-A.1",
            points=pts,
            max_points=30,
            metric_value=c_base.metric_value,
            metric_unit="m",
            detail=c_base.detail,
        ),
        t_10m,
        cross_idx,
    )


def evaluate_z1a(
    rows: list[TelemetryRow],
    rules: CompetitionRulesConfig,
    net_buoyancy_n: float = 3.0,
    chained: bool = False,
) -> MissionEvaluation:
    """Evaluate TEKNOFEST 2027 Zorlu Gorev Z1-A (Table 6.5, 100 pts max; 75 solo / 50 chained)."""
    z1a = rules.z1a
    pass_thr = z1a.pass_threshold_chained_points if chained else z1a.pass_threshold_solo_points
    max_dur = rules.z1b.max_duration_chained_s if chained else z1a.max_duration_solo_s

    if not rows:
        return MissionEvaluation(
            mission_type="Z1-A",
            valid=False,
            passed=False,
            aborted=True,
            timed_out=False,
            total_score=0,
            max_score=z1a.max_points,
            pass_threshold=pass_thr,
            scored_duration_s=0.0,
            strict_literal_table=rules.strict_literal_table,
            notes=["Empty telemetry log."],
        )

    t_end, aborted, abort_fault, idx_end = _find_mission_end(rows)
    c_start, t_10m, idx_10m = _evaluate_z1a_start(rows[: idx_end + 1], rules)
    t_scored = max(0.0, t_end - t_10m) if t_10m is not None else t_end
    timed_out = t_scored > max_dur or abort_fault == FaultCode.MISSION_TIMEOUT

    if c_start.points == 0 or t_10m is None or idx_10m is None or idx_10m > idx_end:
        return MissionEvaluation(
            mission_type="Z1-A",
            valid=False,
            passed=False,
            aborted=aborted,
            timed_out=timed_out,
            total_score=0,
            max_score=z1a.max_points,
            pass_threshold=pass_thr,
            scored_duration_s=t_scored,
            strict_literal_table=rules.strict_literal_table,
            abort_fault=abort_fault,
            criteria=[c_start],
            notes=["First 10 m validity gate failed: total score = 0."],
        )

    active_rows = rows[idx_10m : idx_end + 1]
    # In chained Z1, bound Z1-A depth maneuver to outbound transit before entering x >= 32 m
    if chained:
        z1a_end = len(active_rows)
        for k, r in enumerate(active_rows):
            if r.true_x_m >= z1a.finish_zone_x_m + 2.0:
                z1a_end = k + 1
                break
        z1a_rows = active_rows[: max(1, z1a_end)]
    else:
        z1a_rows = active_rows

    # Z1-A.2 Dive to 4 m target depth (30 pts)
    max_z_idx = max(range(len(z1a_rows)), key=lambda i: z1a_rows[i].true_z_m)
    z_max = z1a_rows[max_z_idx].true_z_m
    z_diff = abs(z_max - z1a.target_dive_depth_m)
    dive_bands = (
        z1a.dive_abs_diff_bands_literal_m
        if rules.strict_literal_table
        else z1a.dive_abs_diff_bands_continuous_m
    )
    pts_a2 = _score_bands(z_diff, dive_bands)
    c_a2 = CriterionScore(
        code="Z1-A.2",
        points=pts_a2,
        max_points=30,
        metric_value=z_max,
        metric_unit="m",
        detail=f"z_max={z_max:.3f} m (|z_max - {z1a.target_dive_depth_m:.1f} m|={z_diff:.3f} m).",
    )

    # Z1-A.3 Return to 2 m depth at 30 m zone (30 pts)
    z_son: float | None = None
    post_dive = z1a_rows[max_z_idx:]
    for k, r in enumerate(post_dive):
        if r.true_x_m >= z1a.finish_zone_x_m:
            if k > 0 and r.true_x_m > post_dive[k - 1].true_x_m:
                r0 = post_dive[k - 1]
                frac = (z1a.finish_zone_x_m - r0.true_x_m) / (r.true_x_m - r0.true_x_m)
                z_son = r0.true_z_m + frac * (r.true_z_m - r0.true_z_m)
            else:
                z_son = r.true_z_m
            break
    if z_son is None and post_dive:
        z_son = post_dive[-1].true_z_m
    z_ret_diff = abs(z_son - z1a.target_return_depth_m) if z_son is not None else float("inf")
    pts_a3 = _score_bands(z_ret_diff, z1a.return_depth_abs_diff_bands_m) if z_son is not None else 0
    c_a3 = CriterionScore(
        code="Z1-A.3",
        points=pts_a3,
        max_points=30,
        metric_value=z_son,
        metric_unit="m",
        detail=(
            f"Depth at x={z1a.finish_zone_x_m:.0f} m: z_son={z_son:.3f} m "
            f"(|e_z|={z_ret_diff:.3f} m)."
            if z_son is not None
            else "Vehicle did not reach 30 m return-to-2 m zone."
        ),
    )

    # ZS1-A.4 Solo 30 m finish & safe shutdown (25 pts; seamless pass-through when chained)
    completed_safely = (not aborted) and (rows[idx_end].fsm_state == FSMState.COMPLETE.value)
    if chained:
        passed_30m = any(r.true_x_m >= z1a.finish_zone_x_m for r in post_dive)
        pts_a4 = 25 if (passed_30m and not aborted) else 0
        if net_buoyancy_n < 0.0 and pts_a4 > 0:
            pts_a4 = max(0, pts_a4 - z1a.negative_buoyancy_penalty_pts)
        finish_x = (
            z1a.finish_zone_x_m if passed_30m else (post_dive[-1].true_x_m if post_dive else 0.0)
        )
        a4_detail = f"Chained transition across x=30 m={passed_30m}, F_net={net_buoyancy_n:+.1f} N."
    else:
        post_end_rows = rows[idx_end:]
        surfaced = any(r.true_z_m <= 0.35 for r in post_end_rows) or rows[idx_end].true_z_m <= 0.35
        finish_x = rows[idx_end].true_x_m
        if completed_safely and surfaced:
            pts_a4 = _score_bands(finish_x, z1a.finish_x_bands_m)
            if net_buoyancy_n < 0.0 and pts_a4 > 0:
                pts_a4 = max(0, pts_a4 - z1a.negative_buoyancy_penalty_pts)
        else:
            pts_a4 = 0
        a4_detail = (
            f"Solo finish x={finish_x:.2f} m, safe_shutdown={completed_safely}, "
            f"surfaced={surfaced}, F_net={net_buoyancy_n:+.1f} N."
        )
    c_a4 = CriterionScore(
        code="ZS1-A.4",
        points=pts_a4,
        max_points=25,
        metric_value=finish_x,
        metric_unit="m",
        detail=a4_detail,
    )

    criteria = [c_start, c_a2, c_a3, c_a4]
    raw_sum = sum(c.points for c in criteria)
    total = min(z1a.max_points, raw_sum)
    notes: list[str] = []
    if raw_sum > z1a.max_points:
        notes.append(
            f"PDF Table 6.5 row sum ({raw_sum}) capped to official Z1-A maximum ({z1a.max_points})."
        )
    passed = (not aborted) and (not timed_out) and (total >= pass_thr)

    return MissionEvaluation(
        mission_type="Z1-A",
        valid=True,
        passed=passed,
        aborted=aborted,
        timed_out=timed_out,
        total_score=total,
        max_score=z1a.max_points,
        pass_threshold=pass_thr,
        scored_duration_s=t_scored,
        strict_literal_table=rules.strict_literal_table,
        abort_fault=abort_fault,
        criteria=criteria,
        notes=notes,
    )


def evaluate_z1b(
    rows: list[TelemetryRow],
    rules: CompetitionRulesConfig,
    net_buoyancy_n: float = 3.0,
    chained: bool = False,
) -> MissionEvaluation:
    """Evaluate TEKNOFEST 2027 Zorlu Gorev Z1-B Figure-8 (Table 6.6, 200 pts max)."""
    z1b = rules.z1b
    pass_thr = z1b.pass_threshold_chained_points if chained else z1b.pass_threshold_solo_points
    max_dur = z1b.max_duration_chained_s if chained else z1b.max_duration_solo_s
    time_bands = rules.time_bands_z1_chained if chained else rules.time_bands_temel

    if not rows:
        return MissionEvaluation(
            mission_type="Z1-B",
            valid=False,
            passed=False,
            aborted=True,
            timed_out=False,
            total_score=0,
            max_score=z1b.max_points,
            pass_threshold=pass_thr,
            scored_duration_s=0.0,
            strict_literal_table=rules.strict_literal_table,
            notes=["Empty telemetry log."],
        )

    t_end, aborted, abort_fault, idx_end = _find_mission_end(rows)
    c_start, t_10m, idx_10m = _evaluate_common_start(rows[: idx_end + 1], rules, code="Z1-B.1")
    t_scored = max(0.0, t_end - t_10m) if t_10m is not None else t_end
    timed_out = t_scored > max_dur or abort_fault == FaultCode.MISSION_TIMEOUT

    if c_start.points == 0 or t_10m is None or idx_10m is None or idx_10m > idx_end:
        return MissionEvaluation(
            mission_type="Z1-B",
            valid=False,
            passed=False,
            aborted=aborted,
            timed_out=timed_out,
            total_score=0,
            max_score=z1b.max_points,
            pass_threshold=pass_thr,
            scored_duration_s=t_scored,
            strict_literal_table=rules.strict_literal_table,
            abort_fault=abort_fault,
            criteria=[c_start],
            notes=["First 10 m validity gate failed: total score = 0."],
        )

    active_rows = rows[idx_10m : idx_end + 1]
    bx1, by1 = z1b.buoy1_xy_m
    bx2, by2 = z1b.buoy2_xy_m
    x_mid = 0.5 * (bx1 + bx2)
    y_mid = 0.5 * (by1 + by2)

    # Extract figure-8 region from first crossing of entry_x_m to last crossing of entry_x_m
    entry_indices = [k for k, r in enumerate(active_rows) if r.true_x_m >= z1b.entry_x_m]
    if len(entry_indices) >= 2:
        fig8_start = entry_indices[0]
        fig8_end = entry_indices[-1]
        fig8_rows = active_rows[fig8_start : fig8_end + 1]
    else:
        fig8_start = 0
        fig8_end = 0
        fig8_rows = []

    # Half-space signed winding angles around Buoy 1 (x <= x_mid) & Buoy 2 (x > x_mid)
    alpha1_deg = 0.0
    alpha2_deg = 0.0
    crossings: list[tuple[float, float]] = []  # (y_cross, yaw_deg)
    for k in range(1, len(fig8_rows)):
        r0 = fig8_rows[k - 1]
        r1 = fig8_rows[k]
        xm = 0.5 * (r0.true_x_m + r1.true_x_m)
        if xm <= x_mid:
            th0 = math.degrees(math.atan2(r0.true_y_m - by1, r0.true_x_m - bx1))
            th1 = math.degrees(math.atan2(r1.true_y_m - by1, r1.true_x_m - bx1))
            alpha1_deg += wrap_angle_deg(th1 - th0)
        else:
            th0 = math.degrees(math.atan2(r0.true_y_m - by2, r0.true_x_m - bx2))
            th1 = math.degrees(math.atan2(r1.true_y_m - by2, r1.true_x_m - bx2))
            alpha2_deg += wrap_angle_deg(th1 - th0)

        # Detect interior midpoint crossings across x = x_mid between buoys
        dx0 = r0.true_x_m - x_mid
        dx1 = r1.true_x_m - x_mid
        if (dx0 <= 0.0 < dx1) or (dx1 <= 0.0 < dx0):
            frac = abs(dx0) / max(abs(dx1 - dx0), 1e-9)
            yc = r0.true_y_m + frac * (r1.true_y_m - r0.true_y_m)
            if abs(yc - y_mid) <= 4.0:
                crossings.append((yc, r1.true_yaw_deg))

    a1 = abs(alpha1_deg)
    a2 = abs(alpha2_deg)
    opposite_dirs = (alpha1_deg * alpha2_deg) < 0.0
    max_x_fig8 = max((r.true_x_m for r in fig8_rows), default=0.0)
    within_fwd_bound = max_x_fig8 <= z1b.forward_boundary_x_m + 1e-6

    def _buoy_partial_pts(ang_deg: float) -> int:
        if ang_deg >= 325.0:
            return 20
        if ang_deg >= 250.0:
            return 20
        if ang_deg >= 175.0:
            return 15
        return 0

    both_full_opposite = (
        a1 >= 325.0 and a2 >= 325.0 and opposite_dirs and within_fwd_bound and len(crossings) >= 2
    )
    if both_full_opposite:
        pts_b2 = 30
    elif within_fwd_bound and opposite_dirs and (a1 >= 175.0 or a2 >= 175.0):
        pts_b2 = min(30, _buoy_partial_pts(a1) + _buoy_partial_pts(a2))
    elif within_fwd_bound and (a1 >= 175.0 or a2 >= 175.0):
        # Rule 6.8.11: same-direction loops score at most one buoy
        pts_b2 = max(_buoy_partial_pts(a1), _buoy_partial_pts(a2))
    else:
        pts_b2 = 0

    c_b2 = CriterionScore(
        code="Z1-B.2",
        points=pts_b2,
        max_points=30,
        metric_value=min(a1, a2),
        metric_unit="deg",
        detail=(
            f"Buoy1={alpha1_deg:+.0f} deg, Buoy2={alpha2_deg:+.0f} deg, "
            f"opposite={opposite_dirs}, max_x={max_x_fig8:.1f} m."
        ),
    )

    # Z1-B.3 Crossing transition between buoys (10 pts)
    pts_b3 = 0
    if len(crossings) >= 2:
        max_yc = max(abs(c[0] - y_mid) for c in crossings[:2])
        yaw_sep = abs(wrap_angle_deg(crossings[1][1] - crossings[0][1]))
        pts_b3 = 10 if (max_yc <= 2.2 and 35.0 <= yaw_sep <= 175.0) else 5
    elif len(crossings) == 1:
        pts_b3 = 5
    c_b3 = CriterionScore(
        code="Z1-B.3",
        points=pts_b3,
        max_points=10,
        metric_value=float(len(crossings)),
        metric_unit="crossings",
        detail=f"Detected {len(crossings)} midpoint crossings near ({x_mid:.0f}, {y_mid:.0f}) m.",
    )

    # Z1-B.4 Route deviation e + Max loop diameter D (20 + 20 = 40 pts; requires >=180 deg)
    pts_b4 = 0
    route_dev_m = float("inf")
    max_diam_m = float("inf")
    if fig8_rows and max(a1, a2) >= 175.0:
        errs = sorted(abs(r.ref_cross_track_err_m) for r in fig8_rows)
        route_dev_m = errs[min(len(errs) - 1, int(0.95 * len(errs)))]
        pts_e = (
            20
            if route_dev_m <= z1b.route_dev_full_max_m
            else (10 if route_dev_m <= z1b.route_dev_partial_max_m else 0)
        )

        # Measure each buoy's loop diameter independently over its symmetric buoy lobe
        b1_pts = [r for r in fig8_rows if bx1 - 5.0 <= r.true_x_m <= x_mid]
        b2_pts = [r for r in fig8_rows if r.true_x_m >= x_mid]
        d1 = 0.0
        if b1_pts:
            dy1 = max(r.true_y_m for r in b1_pts) - min(r.true_y_m for r in b1_pts)
            lobe1 = [
                math.hypot(r.true_x_m - bx1, r.true_y_m - by1)
                for r in b1_pts
                if abs(r.true_y_m - by1) >= 2.0
            ]
            d1 = max(dy1, 2.0 * max(lobe1, default=0.0))
        d2 = 0.0
        if b2_pts:
            dx2 = max(r.true_x_m for r in b2_pts) - min(r.true_x_m for r in b2_pts)
            dy2 = max(r.true_y_m for r in b2_pts) - min(r.true_y_m for r in b2_pts)
            d2 = max(dx2, dy2)
        max_diam_m = max(d1, d2)
        pts_d = (
            20
            if max_diam_m <= z1b.loop_diam_full_max_m
            else (10 if max_diam_m <= z1b.loop_diam_partial_max_m else 0)
        )
        pts_b4 = pts_e + pts_d

    c_b4 = CriterionScore(
        code="Z1-B.4",
        points=pts_b4,
        max_points=40,
        metric_value=max_diam_m if math.isfinite(max_diam_m) else None,
        metric_unit="m",
        detail=(
            f"Route dev e95={route_dev_m:.2f} m, max loop diameter D={max_diam_m:.2f} m."
            if math.isfinite(max_diam_m)
            else "Encirclement < 180 deg: route & diameter score = 0."
        ),
    )

    # Z1-B.5 Figure-8 depth tracking at 2 m (45 pts)
    fig8_ez, fig8_mean_z = _time_weighted_abs_depth_error(fig8_rows, z1b.target_depth_m)
    if both_full_opposite and fig8_ez <= z1b.depth_full_max_err_m:
        pts_b5 = 45
    elif pts_b2 > 0 and fig8_ez <= z1b.depth_partial_max_err_m:
        pts_b5 = 30
    else:
        pts_b5 = 0
    c_b5 = CriterionScore(
        code="Z1-B.5",
        points=pts_b5,
        max_points=45,
        metric_value=fig8_ez if math.isfinite(fig8_ez) else None,
        metric_unit="m",
        detail=(
            f"Figure-8 depth MAE={fig8_ez:.3f} m (mean z={fig8_mean_z:.3f} m)."
            if math.isfinite(fig8_ez)
            else "No figure-8 segment recorded."
        ),
    )

    # Z1-B.6 Return to 20 m finish zone & safe shutdown (20 pts)
    completed_safely = (not aborted) and (rows[idx_end].fsm_state == FSMState.COMPLETE.value)
    post_end_rows = rows[idx_end:]
    surfaced = any(r.true_z_m <= 0.35 for r in post_end_rows) or rows[idx_end].true_z_m <= 0.35
    finish_x = rows[idx_end].true_x_m
    shore_return_ok = (len(fig8_rows) > 0) and (max_x_fig8 - finish_x >= 10.0)
    if completed_safely and surfaced and shore_return_ok:
        pts_b6 = _score_bands(finish_x, z1b.finish_x_bands_m)
        if net_buoyancy_n < 0.0 and pts_b6 > 0:
            pts_b6 = max(0, pts_b6 - rules.t1.finish_zone.negative_buoyancy_penalty_pts)
    else:
        pts_b6 = 0
    c_b6 = CriterionScore(
        code="Z1-B.6",
        points=pts_b6,
        max_points=20,
        metric_value=finish_x,
        metric_unit="m",
        detail=(
            f"Finish x={finish_x:.2f} m, shore_return={shore_return_ok}, "
            f"safe_shutdown={completed_safely}, surfaced={surfaced}."
        ),
    )

    # Z1-B.7 Time score (25 pts)
    pts_b7 = _score_time(t_scored, time_bands) if (completed_safely and not timed_out) else 0
    c_b7 = CriterionScore(
        code="Z1-B.7",
        points=pts_b7,
        max_points=25,
        metric_value=t_scored,
        metric_unit="s",
        detail=f"Scored duration (post-10 m): {t_scored:.2f} s (limit {max_dur:.0f} s).",
    )

    criteria = [c_start, c_b2, c_b3, c_b4, c_b5, c_b6, c_b7]
    total = sum(c.points for c in criteria)
    passed = (not aborted) and (not timed_out) and (total >= pass_thr)

    return MissionEvaluation(
        mission_type="Z1-B",
        valid=True,
        passed=passed,
        aborted=aborted,
        timed_out=timed_out,
        total_score=total,
        max_score=z1b.max_points,
        pass_threshold=pass_thr,
        scored_duration_s=t_scored,
        strict_literal_table=rules.strict_literal_table,
        abort_fault=abort_fault,
        criteria=criteria,
    )


def evaluate_z1_chained(
    rows: list[TelemetryRow],
    rules: CompetitionRulesConfig,
    net_buoyancy_n: float = 3.0,
) -> MissionEvaluation:
    """Evaluate chained TEKNOFEST 2027 Z1 (Z1-A 100 + Z1-B 200 = 300 pts, 300 s timer)."""
    ev_a = evaluate_z1a(rows, rules, net_buoyancy_n=net_buoyancy_n, chained=True)
    ev_b = evaluate_z1b(rows, rules, net_buoyancy_n=net_buoyancy_n, chained=True)

    valid = ev_a.valid and ev_b.valid
    aborted = ev_a.aborted or ev_b.aborted
    timed_out = ev_a.timed_out or ev_b.timed_out
    total = (ev_a.total_score + ev_b.total_score) if valid else 0
    passed = (
        valid
        and (not aborted)
        and (not timed_out)
        and (ev_a.total_score >= rules.z1a.pass_threshold_chained_points)
        and (ev_b.total_score >= rules.z1b.pass_threshold_chained_points)
    )
    notes = list(ev_a.notes) + list(ev_b.notes)
    notes.append(
        f"Chained breakdown: Z1-A={ev_a.total_score}/100 (pass>=50), "
        f"Z1-B={ev_b.total_score}/200 (pass>=100)."
    )
    return MissionEvaluation(
        mission_type="Z1",
        valid=valid,
        passed=passed,
        aborted=aborted,
        timed_out=timed_out,
        total_score=total,
        max_score=rules.z1a.max_points + rules.z1b.max_points,
        pass_threshold=(
            rules.z1a.pass_threshold_chained_points + rules.z1b.pass_threshold_chained_points
        ),
        scored_duration_s=ev_b.scored_duration_s,
        strict_literal_table=rules.strict_literal_table,
        abort_fault=ev_b.abort_fault if ev_b.abort_fault != FaultCode.NONE else ev_a.abort_fault,
        criteria=ev_a.criteria + ev_b.criteria,
        notes=notes,
    )


def evaluate_z2(
    rows: list[TelemetryRow],
    rules: CompetitionRulesConfig,
) -> MissionEvaluation:
    """Evaluate TEKNOFEST 2027 Zorlu Gorev Z2 Advanced Launch (Table 6.7, 300 pts max)."""
    z2 = rules.z2
    if not rows:
        return MissionEvaluation(
            mission_type="Z2",
            valid=False,
            passed=False,
            aborted=True,
            timed_out=False,
            total_score=0,
            max_score=z2.max_points,
            pass_threshold=z2.pass_threshold_points,
            scored_duration_s=0.0,
            strict_literal_table=rules.strict_literal_table,
            notes=["Empty telemetry log."],
        )

    t_end, aborted, abort_fault, idx_end = _find_mission_end(rows)
    c_start, t_10m, idx_10m = _evaluate_common_start(rows[: idx_end + 1], rules, code="Z2.1")
    t_scored = max(0.0, t_end - t_10m) if t_10m is not None else t_end
    timed_out = t_scored > z2.max_duration_s or abort_fault == FaultCode.MISSION_TIMEOUT

    if c_start.points == 0 or t_10m is None or idx_10m is None or idx_10m > idx_end:
        return MissionEvaluation(
            mission_type="Z2",
            valid=False,
            passed=False,
            aborted=aborted,
            timed_out=timed_out,
            total_score=0,
            max_score=z2.max_points,
            pass_threshold=z2.pass_threshold_points,
            scored_duration_s=t_scored,
            strict_literal_table=rules.strict_literal_table,
            abort_fault=abort_fault,
            criteria=[c_start],
            notes=["First 10 m validity gate failed: total score = 0."],
        )

    active_rows = rows[idx_10m : idx_end + 1]

    # Z2.2 Approach cruise depth tracking at 2 m prior to 5 m dive (30 pts)
    dive_idx: int | None = None
    for k, r in enumerate(active_rows):
        if r.true_x_m >= 20.0 and (r.true_z_m >= 2.35 or r.ref_z_m >= 2.35):
            dive_idx = k
            break
    pre_dive_rows = active_rows[:dive_idx] if dive_idx is not None else active_rows
    cruise_ez, _ = _time_weighted_abs_depth_error(pre_dive_rows, 2.0)
    pts_z22 = _score_bands(cruise_ez, z2.approach_depth_bands_m)
    c_z22 = CriterionScore(
        code="Z2.2",
        points=pts_z22,
        max_points=30,
        metric_value=cruise_ez,
        metric_unit="m",
        detail=f"Approach 2 m cruise depth MAE={cruise_ez:.3f} m.",
    )

    # Z2.3 Dive to 5 m depth — HARD MAX 6.0 m (Rule 4.6.2: > 6.0 m scores 0 pts!) (40 pts)
    max_z_idx = max(range(len(active_rows)), key=lambda i: active_rows[i].true_z_m)
    z_max = active_rows[max_z_idx].true_z_m
    z_diff = abs(z_max - z2.target_dive_depth_m)
    exceeded_hard_max = z_max > z2.hard_max_depth_m + 1e-6
    pts_z23 = 0 if exceeded_hard_max else _score_bands(z_diff, z2.dive_abs_diff_bands_m)
    c_z23 = CriterionScore(
        code="Z2.3",
        points=pts_z23,
        max_points=40,
        metric_value=z_max,
        metric_unit="m",
        detail=(
            f"HARD MAX BREACH: z_max={z_max:.3f} m > {z2.hard_max_depth_m:.1f} m (Rule 4.6.2 -> 0)."
            if exceeded_hard_max
            else f"z_max={z_max:.3f} m (|z_max - {z2.target_dive_depth_m:.1f} m|={z_diff:.3f} m)."
        ),
    )

    # Locate launch ascent start & surface breach
    ascent_start_idx: int | None = None
    for k, r in enumerate(active_rows):
        if r.fsm_state == FSMState.LAUNCH_ASCENT.value:
            ascent_start_idx = k
            break
    if ascent_start_idx is None:
        ascent_start_idx = max_z_idx

    breach_idx: int | None = None
    for k in range(ascent_start_idx, len(active_rows)):
        if active_rows[k].true_z_m <= 0.30:
            breach_idx = k
            break
    breach_row = active_rows[breach_idx] if breach_idx is not None else None

    # Z2.4 Surfacing body pitch angle (+45 deg target) (40 pts)
    surf_pitch_deg = breach_row.true_pitch_deg if breach_row is not None else None
    pitch_bands = (
        z2.surfacing_pitch_bands_literal_deg
        if rules.strict_literal_table
        else z2.surfacing_pitch_bands_continuous_deg
    )
    pts_z24 = _score_bands(surf_pitch_deg, pitch_bands) if surf_pitch_deg is not None else 0
    c_z24 = CriterionScore(
        code="Z2.4",
        points=pts_z24,
        max_points=40,
        metric_value=surf_pitch_deg,
        metric_unit="deg",
        detail=(
            f"Surfacing body pitch theta={surf_pitch_deg:.2f} deg "
            f"(target +{z2.target_pitch_deg:.0f} deg)."
            if surf_pitch_deg is not None
            else "Vehicle did not breach surface during Z2 launch ascent."
        ),
    )

    # Z2.5 Breach inside concentric 4x4 m / 6x6 m / 8x8 m target square at C_G (40 pts)
    tx, ty = z2.target_square_center_xy_m
    pts_z25 = 0
    cheb_err: float | None = None
    if breach_row is not None:
        dx_sq = abs(breach_row.true_x_m - tx)
        dy_sq = abs(breach_row.true_y_m - ty)
        cheb_err = max(dx_sq, dy_sq)
        if cheb_err <= 0.5 * z2.target_square_full_side_m + 1e-9:
            pts_z25 = 40
        elif cheb_err <= 0.5 * z2.target_square_partial1_side_m + 1e-9:
            pts_z25 = 30
        elif cheb_err <= 0.5 * z2.target_square_partial2_side_m + 1e-9:
            pts_z25 = 20
    c_z25 = CriterionScore(
        code="Z2.5",
        points=pts_z25,
        max_points=40,
        metric_value=cheb_err,
        metric_unit="m",
        detail=(
            f"Breach C_G ({breach_row.true_x_m:.2f}, {breach_row.true_y_m:.2f}) m vs target "
            f"({tx:.1f}, {ty:.1f}) m -> box half-err={cheb_err:.2f} m."
            if (breach_row is not None and cheb_err is not None)
            else "No surface breach inside target square."
        ),
    )

    # Z2.6 Controlled smooth surfacing (roll stability during ascent/breach) (20 pts)
    pts_z26 = 0
    max_ascent_roll: float | None = None
    if breach_idx is not None:
        ascent_slice = active_rows[ascent_start_idx : breach_idx + 1]
        max_ascent_roll = max((abs(r.true_roll_deg) for r in ascent_slice), default=0.0)
        if max_ascent_roll <= z2.smooth_surface_roll_full_deg:
            pts_z26 = 20
        elif max_ascent_roll <= z2.smooth_surface_roll_partial_deg:
            pts_z26 = 10
    c_z26 = CriterionScore(
        code="Z2.6",
        points=pts_z26,
        max_points=20,
        metric_value=max_ascent_roll,
        metric_unit="deg",
        detail=(
            f"Max ascent/breach |roll|={max_ascent_roll:.2f} deg."
            if max_ascent_roll is not None
            else "No controlled surfacing recorded."
        ),
    )

    # Z2.7 Hatch opening (20 pts)
    max_hatch = max(r.hatch_open_frac for r in rows)
    had_collision = any(r.hatch_collision == 1 for r in rows)
    if max_hatch >= 0.99 and not had_collision:
        pts_z27 = z2.hatch_full_points
    elif max_hatch >= 0.60 and not had_collision:
        pts_z27 = z2.hatch_partial_points
    elif max_hatch >= 0.60 and had_collision:
        pts_z27 = z2.hatch_obstructed_points
    else:
        pts_z27 = 0
    c_z27 = CriterionScore(
        code="Z2.7",
        points=pts_z27,
        max_points=20,
        metric_value=max_hatch,
        metric_unit="frac",
        detail=f"Max hatch fraction={max_hatch:.2f}, collision={had_collision}.",
    )

    # Z2.8 Rocket separation & flight start (20 pts)
    separated = any(r.rocket_attached == 0 for r in rows)
    clean_sep = (
        separated and (not had_collision) and (max_hatch >= 0.99) and (breach_row is not None)
    )
    if clean_sep:
        pts_z28 = z2.separation_clean_points
    elif separated and had_collision:
        pts_z28 = z2.separation_obstructed_points
    else:
        pts_z28 = 0
    c_z28 = CriterionScore(
        code="Z2.8",
        points=pts_z28,
        max_points=20,
        metric_value=1.0 if clean_sep else 0.0,
        metric_unit="bool",
        detail=f"separated={separated}, collision={had_collision}, full_hatch={max_hatch >= 0.99}.",
    )

    # Z2.9 Rocket flight distance d_Z2 (35 pts)
    impacted_rows = [r for r in rows if r.rocket_impacted == 1]
    mr_x = impacted_rows[-1].rocket_mr_x_m if impacted_rows else None
    in_safety_zone = False
    if impacted_rows and clean_sep:
        imp_r = impacted_rows[-1]
        in_safety_zone = (
            not math.isnan(imp_r.rocket_pos_x_m)
            and imp_r.rocket_pos_x_m <= rules.arena.x_max_m
            and rules.arena.y_min_m <= imp_r.rocket_pos_y_m <= rules.arena.y_max_m
            and imp_r.rocket_mr_x_m <= rules.arena.rocket_safety_radius_m
        )
    flight_bands = (
        z2.rocket_flight_bands_literal_m
        if rules.strict_literal_table
        else z2.rocket_flight_bands_continuous_m
    )
    pts_z29 = (
        _score_bands(mr_x, flight_bands)
        if (clean_sep and mr_x is not None and in_safety_zone)
        else 0
    )
    c_z29 = CriterionScore(
        code="Z2.9",
        points=pts_z29,
        max_points=35,
        metric_value=mr_x,
        metric_unit="m",
        detail=(
            f"Rocket horizontal distance d_Z2={mr_x:.2f} m (in_safe_zone={in_safety_zone})."
            if mr_x is not None
            else "Model rocket did not complete flight."
        ),
    )

    # Z2.10 Time score (25 pts)
    completed_safely = (not aborted) and (rows[idx_end].fsm_state == FSMState.COMPLETE.value)
    pts_z210 = (
        _score_time(t_scored, rules.time_bands_temel) if (completed_safely and not timed_out) else 0
    )
    c_z210 = CriterionScore(
        code="Z2.10",
        points=pts_z210,
        max_points=25,
        metric_value=t_scored,
        metric_unit="s",
        detail=f"Scored mission duration (post-10 m): {t_scored:.2f} s.",
    )

    criteria = [c_start, c_z22, c_z23, c_z24, c_z25, c_z26, c_z27, c_z28, c_z29, c_z210]
    total = sum(c.points for c in criteria)
    passed = (not aborted) and (not timed_out) and (total >= z2.pass_threshold_points)

    return MissionEvaluation(
        mission_type="Z2",
        valid=True,
        passed=passed,
        aborted=aborted,
        timed_out=timed_out,
        total_score=total,
        max_score=z2.max_points,
        pass_threshold=z2.pass_threshold_points,
        scored_duration_s=t_scored,
        strict_literal_table=rules.strict_literal_table,
        abort_fault=abort_fault,
        criteria=criteria,
    )


def evaluate_mission(
    mission_type: str,
    rows: list[TelemetryRow],
    rules: CompetitionRulesConfig,
    net_buoyancy_n: float = 3.0,
) -> MissionEvaluation:
    """Dispatch rule evaluation for Temel (T1/T2) and Zorlu (Z1-A/Z1-B/Z1/Z2) missions."""
    if mission_type == "T1":
        return evaluate_t1(rows, rules, net_buoyancy_n=net_buoyancy_n)
    if mission_type == "T2":
        return evaluate_t2(rows, rules)
    if mission_type == "Z1-A":
        return evaluate_z1a(rows, rules, net_buoyancy_n=net_buoyancy_n, chained=False)
    if mission_type == "Z1-B":
        return evaluate_z1b(rows, rules, net_buoyancy_n=net_buoyancy_n, chained=False)
    if mission_type == "Z1":
        return evaluate_z1_chained(rows, rules, net_buoyancy_n=net_buoyancy_n)
    if mission_type == "Z2":
        return evaluate_z2(rows, rules)
    raise ValueError(f"Rule evaluator supports T1, T2, Z1-A, Z1-B, Z1, Z2 (got '{mission_type}').")
