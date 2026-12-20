"""Config-driven TEKNOFEST 2027 Temel Gorev (T1 & T2) rule & score evaluator.

Honors official rules:
- Rules 4.1.7 / 6.2.6: First 10 m validity gate (fail => 0 pts, invalid run).
- Rules 6.2.7 / 6.4.1: First 10 m transit excluded from cruise depth error & mission timer.
- Rule 6.2.8: Positive and negative depth deviations do not cancel (time-weighted MAE).
- Rule 6.2.11: Highest-scoring matching criterion band is selected.
- Rule 6.5.4: Negative net buoyancy deducts 5 pts from T1.4 (floored at 0).
- Rules 6.6.5-6.6.6: Rocket separation & flight require surface nose, open hatch, no collision.
- Configurable ``strict_literal_table`` flag handles PDF Table 6.3/6.4 edge cases cleanly
  for T1.1/T2.1, T1.3, T1.5, T2.2, and T2.5.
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


def evaluate_mission(
    mission_type: str,
    rows: list[TelemetryRow],
    rules: CompetitionRulesConfig,
    net_buoyancy_n: float = 3.0,
) -> MissionEvaluation:
    """Dispatch rule evaluation for T1 or T2 missions."""
    if mission_type == "T1":
        return evaluate_t1(rows, rules, net_buoyancy_n=net_buoyancy_n)
    if mission_type == "T2":
        return evaluate_t2(rows, rules)
    raise ValueError(f"Rule evaluator currently supports T1 and T2 (got '{mission_type}').")
