from __future__ import annotations

import math
import time

from .config import SteeringConfig
from .hud_reader import get_character_profile
from .models import DirectionScore, Entity, PerceptionState, SteeringDecision
from .planner import TacticalPathPlanner

_SQRT2_INV = 1.0 / math.sqrt(2.0)

# 8 compass directions + IDLE, matching WASD bindings
DIRECTIONS: list[tuple[str, float, float, tuple[str, ...]]] = [
    ("N", 0.0, -1.0, ("w",)),
    ("NE", _SQRT2_INV, -_SQRT2_INV, ("w", "d")),
    ("E", 1.0, 0.0, ("d",)),
    ("SE", _SQRT2_INV, _SQRT2_INV, ("s", "d")),
    ("S", 0.0, 1.0, ("s",)),
    ("SW", -_SQRT2_INV, _SQRT2_INV, ("s", "a")),
    ("W", -1.0, 0.0, ("a",)),
    ("NW", -_SQRT2_INV, -_SQRT2_INV, ("w", "a")),
    ("IDLE", 0.0, 0.0, ()),
]


def _closest_approach_distance(
    rx: float,
    ry: float,
    rvx: float,
    rvy: float,
    t_max: float,
) -> tuple[float, float]:
    """Return (min_distance, t_at_min) between moving relative position r(t) = r0 + rv*t and origin."""
    rv_sq = rvx * rvx + rvy * rvy
    if rv_sq < 1e-8:
        return math.hypot(rx, ry), 0.0
    t_star = -(rx * rvx + ry * rvy) / rv_sq
    t_clamped = max(0.0, min(t_max, t_star))
    cx = rx + rvx * t_clamped
    cy = ry + rvy * t_clamped
    return math.hypot(cx, cy), t_clamped


class ContextSteeringAI:
    """8-way Context Steering AI for Brotato dodging and safe looting."""

    def __init__(self, cfg: SteeringConfig) -> None:
        self.cfg = cfg
        self.planner = TacticalPathPlanner()
        self._last_dir: str = "IDLE"
        self._last_dx: float = 0.0
        self._last_dy: float = 0.0
        self._orbit_sign: float = 1.0  # +1.0 = clockwise arena loop, -1.0 = counter-clockwise
        self._last_flip_ts: float = 0.0

    def reset(self) -> None:
        self.planner.reset()
        self._last_dir = "IDLE"
        self._last_dx = 0.0
        self._last_dy = 0.0
        self._last_flip_ts = 0.0

    def decide(self, state: PerceptionState) -> SteeringDecision:
        cfg = self.cfg
        h = max(float(state.frame_height), 1.0)
        px = state.player_x
        py = state.player_y

        # Normalize arena geometry relative to player (units = fraction of frame height)
        arena = state.arena
        wall_left = (px - arena.left) / h if arena.has_left_wall else None
        wall_right = (arena.right - px) / h if arena.has_right_wall else None
        wall_top = (py - arena.top) / h if arena.has_top_wall else None
        wall_bottom = (arena.bottom - py) / h if arena.has_bottom_wall else None

        arena_cx = (arena.left + arena.right) * 0.5
        arena_cy = (arena.top + arena.bottom) * 0.5
        to_center_x = (arena_cx - px) / h
        to_center_y = (arena_cy - py) / h

        # Pre-normalize entities relative to player
        bullets = [
            ((e.x - px) / h, (e.y - py) / h, e.vx / h, e.vy / h, e.radius / h)
            for e in state.bullets
        ]
        enemies = [
            ((e.x - px) / h, (e.y - py) / h, e.vx / h, e.vy / h, e.radius / h, e.subtype)
            for e in state.enemies
        ]
        spawns = [
            ((e.x - px) / h, (e.y - py) / h, e.radius / h)
            for e in state.spawns
        ]
        materials = [
            ((e.x - px) / h, (e.y - py) / h)
            for e in state.materials
        ]
        crates = [
            ((e.x - px) / h, (e.y - py) / h)
            for e in state.crates
        ]

        # Dynamic HP & Character tactical modifiers
        profile = get_character_profile(state.character_id)
        hp = state.hp_ratio
        hp_crisis = hp is not None and hp < 0.38
        hp_wounded = hp is not None and 0.38 <= hp < 0.72

        enemy_dist_mul = profile.enemy_dist_mul
        material_mul = profile.loot_mul
        crate_mul = profile.fruit_mul
        if hp_crisis:
            enemy_dist_mul *= 1.25
            material_mul = 0.0  # Critical low HP: NEVER risk death for XP gems!
            crate_mul *= 2.60   # Strongly seek unguarded healing fruits / crates!
        elif hp_wounded:
            enemy_dist_mul *= 1.10
            material_mul *= 0.60
            crate_mul *= 1.75

        # Measure danger right now (standing still) to gate pickup greediness
        current_danger, _ = self._evaluate_danger(
            0.0,
            0.0,
            bullets,
            enemies,
            spawns,
            wall_left,
            wall_right,
            wall_top,
            wall_bottom,
            enemy_dist_mul=enemy_dist_mul,
        )

        # Suppress material/crate attraction smoothly as immediate danger rises
        if cfg.mode == "balanced":
            suppress = max(cfg.pickup_danger_suppress, 1e-3)
            pickup_factor = max(0.0, 1.0 - (current_danger / suppress))
        else:
            # Even in survival mode, grab unguarded healing fruit when critically low HP!
            pickup_factor = 0.65 if (hp_crisis and current_danger < 1.2 and crates) else 0.0
            material_mul = 0.0

        # Check if trapped near a corner (two adjacent walls close simultaneously)
        corner_x, corner_y = self._corner_escape_vector(
            wall_left, wall_right, wall_top, wall_bottom, cfg.wall_margin * 1.45
        )

        # Macro Tactical Layer: 24x14 Dynamic Risk-Costmap + 8-connected Dijkstra Global Path Planner.
        # Routes around U-shaped enemy packs, out of corners, outside bullet flight tubes & charger lanes,
        # maintains a persistent CW/CCW Danger-5 arena loop, and sweeps safe healing fruits / loot clusters.
        plan = self.planner.plan(
            state,
            mode=cfg.mode,
            hp_crisis=hp_crisis,
            hp_wounded=hp_wounded,
            enemy_dist_mul=enemy_dist_mul,
            material_mul=material_mul,
            crate_mul=crate_mul,
        )
        self._orbit_sign = plan.orbit_sign

        # Modulate macro path guidance vs immediate micro CPA reflexes:
        # - Normal / gap escape / heal hunting: strong commitment to Dijkstra optimal route
        # - Critical imminent collision (current_danger >= 1.8): yield authority to exact CPA micro-dodging
        if plan.confidence > 0.0:
            if plan.goal_kind == "escape_gap":
                base_plan_w = 4.0
            elif plan.goal_kind == "heal_fruit" and hp_crisis:
                base_plan_w = 3.8
            elif plan.goal_kind == "loot_sweep":
                base_plan_w = 3.0
            else:
                base_plan_w = 3.2
            if current_danger >= 1.8:
                # Smoothly soften macro pull during imminent split-second bullet/melee reflex
                plan_weight = base_plan_w * max(0.45, 1.0 - (current_danger - 1.8) * 0.12)
            else:
                plan_weight = base_plan_w
        else:
            plan_weight = 0.0

        near_any_wall = any(
            d is not None and d < cfg.wall_margin * 1.45
            for d in (wall_left, wall_right, wall_top, wall_bottom)
        )

        # Soldier special: allow brief safe stutter-fire micro-stops when completely safe in open space
        allow_soldier_stop = (
            profile.allow_stutter_fire
            and not near_any_wall
            and current_danger < 0.22
            and not bullets
            and bool(enemies)
        )

        scores: list[DirectionScore] = []
        best_score: DirectionScore | None = None
        best_reason = "arena_loop"

        for name, dx, dy, keys in DIRECTIONS:
            danger, dom_threat = self._evaluate_danger(
                dx,
                dy,
                bullets,
                enemies,
                spawns,
                wall_left,
                wall_right,
                wall_top,
                wall_bottom,
                enemy_dist_mul=enemy_dist_mul,
            )

            interest = 0.0

            # Forward crowd cone penalty (discourage running into a dense pack)
            if name != "IDLE" and enemies:
                crowd = self._forward_crowd_penalty(dx, dy, enemies)
                danger += cfg.crowd_cone_weight * crowd

            # Open-space escape-corridor raycast (strongly avoids dead-end pockets & walls!)
            if name != "IDLE":
                clearance = self._open_space_clearance(
                    dx, dy, bullets, enemies, wall_left, wall_right, wall_top, wall_bottom
                )
                interest += 0.75 * clearance
                danger += 1.40 * max(0.0, 0.50 - clearance)

            # 2-Step multi-horizon rollout: evaluate future exit quality for ALL candidates (including IDLE!)
            if enemies or bullets or near_any_wall:
                followup_val = self._best_followup_score(
                    dx,
                    dy,
                    bullets,
                    enemies,
                    spawns,
                    wall_left,
                    wall_right,
                    wall_top,
                    wall_bottom,
                    enemy_dist_mul=enemy_dist_mul,
                )
                if followup_val < 0.0:
                    danger += (-followup_val) * 0.34
                else:
                    interest += followup_val * 0.34

            # Corner escape bonus (strong inward diagonal peel-off when squeezed by 2 walls)
            if name != "IDLE" and (corner_x != 0.0 or corner_y != 0.0):
                align_corner = dx * corner_x + dy * corner_y
                if align_corner > 0.0:
                    interest += cfg.corner_escape_weight * align_corner

            # Macro Dijkstra Path Guidance (global route around swarms, walls, bullets, and into open loop!)
            plan_bonus = 0.0
            if name != "IDLE" and plan_weight > 0.0:
                align_plan = dx * plan.target_dx + dy * plan.target_dy
                plan_bonus = plan_weight * align_plan
                interest += plan_bonus

            # HARD PHYSICAL WALL BLOCK: NEVER press directly into a solid wall you are already touching!
            if name != "IDLE":
                if wall_left is not None and wall_left < 0.075 and dx < -0.1:
                    danger += 500.0
                if wall_right is not None and wall_right < 0.075 and dx > 0.1:
                    danger += 500.0
                if wall_top is not None and wall_top < 0.075 and dy < -0.1:
                    danger += 500.0
                if wall_bottom is not None and wall_bottom < 0.075 and dy > 0.1:
                    danger += 500.0

            # Per-archetype proactive anticipation:
            # - Chargers (冲锋怪): preemptive perpendicular sidestep off their charge line!
            # - Ranged spitters (吐弹怪): lateral strafe perpendicular to line-of-sight so aimed bullets miss!
            if name != "IDLE" and enemies:
                interest += self._archetype_anticipation_bonus(dx, dy, enemies)

            # Gentle arena center pull (keeps kiting orbits away from outer walls)
            if name != "IDLE":
                center_dist = math.hypot(to_center_x, to_center_y)
                if center_dist > 0.06:
                    align_center = (dx * to_center_x + dy * to_center_y) / center_dist
                    interest += cfg.center_pull_weight * align_center * min(center_dist * 2.0, 1.0)

            # Balanced / Low-HP fruit hunting: attract toward safe materials and crates
            pickup_interest = 0.0
            if name != "IDLE" and pickup_factor > 0.02:
                pickup_interest = pickup_factor * self._evaluate_pickups(
                    dx,
                    dy,
                    materials,
                    crates,
                    bullets,
                    enemies,
                    material_mul=material_mul,
                    crate_mul=crate_mul,
                )
                interest += pickup_interest

            # Smooth anti-oscillation arcs when safe; ZERO sluggishness when dodging imminent danger!
            eff_inertia = max(cfg.inertia_bonus, 0.55) if current_danger < 1.0 else 0.22
            if name == self._last_dir:
                interest += eff_inertia
            elif name != "IDLE" and self._last_dir != "IDLE":
                dot_prev = dx * self._last_dx + dy * self._last_dy
                if dot_prev > 0.5:
                    interest += eff_inertia * 0.48
                elif dot_prev < -0.5 and current_danger < 1.0:
                    danger += 0.75

            # Never camp/idle near walls or while under threat — freezing in a corner is guaranteed death!
            if name == "IDLE":
                if allow_soldier_stop:
                    interest += 0.90
                elif near_any_wall and (bullets or enemies or spawns):
                    danger += 15.0
                elif near_any_wall or current_danger >= 1.0:
                    danger += 6.0
                elif bullets or enemies or spawns:
                    danger += 1.80
                elif current_danger > cfg.idle_danger_threshold or (pickup_factor > 0.45 and (materials or crates)):
                    danger += 0.55

            total = interest - danger
            ds = DirectionScore(
                name=name,
                dx=dx,
                dy=dy,
                keys=keys,
                danger=danger,
                interest=interest,
                total_score=total,
            )
            scores.append(ds)

            if best_score is None or ds.total_score > best_score.total_score:
                best_score = ds
                if hp_crisis and (plan.goal_kind == "heal_fruit" or pickup_interest > 0.8) and current_danger < 1.5:
                    best_reason = "low_hp_heal"
                elif current_danger >= 1.0:
                    best_reason = f"dodge_{dom_threat}"
                elif corner_x != 0.0 or corner_y != 0.0:
                    best_reason = "escape_corner"
                elif cfg.mode == "balanced" and (
                    pickup_interest > 0.35 or plan.goal_kind in ("loot_sweep", "heal_fruit")
                ):
                    best_reason = "loot_pickup"
                elif name == "IDLE":
                    best_reason = "soldier_fire" if allow_soldier_stop else "safe_idle"
                else:
                    best_reason = plan.goal_kind

        assert best_score is not None
        self._last_dir = best_score.name
        self._last_dx = best_score.dx
        self._last_dy = best_score.dy

        return SteeringDecision(
            direction_name=best_score.name,
            dx=best_score.dx,
            dy=best_score.dy,
            keys=best_score.keys,
            current_danger=current_danger,
            chosen_score=best_score.total_score,
            reason=best_reason,
            direction_scores=scores,
            planned_path=plan.path_px,
        )

    @staticmethod
    def _clamp_step_to_walls(
        shift_x: float,
        shift_y: float,
        wall_left: float | None,
        wall_right: float | None,
        wall_top: float | None,
        wall_bottom: float | None,
    ) -> tuple[float, float]:
        """Enforce solid physical arena walls so the AI NEVER imagines ghost-walking through a wall!"""
        pad = 0.02
        if wall_left is not None and shift_x < 0.0:
            shift_x = max(shift_x, -max(wall_left - pad, 0.0))
        if wall_right is not None and shift_x > 0.0:
            shift_x = min(shift_x, max(wall_right - pad, 0.0))
        if wall_top is not None and shift_y < 0.0:
            shift_y = max(shift_y, -max(wall_top - pad, 0.0))
        if wall_bottom is not None and shift_y > 0.0:
            shift_y = min(shift_y, max(wall_bottom - pad, 0.0))
        return shift_x, shift_y

    def _evaluate_danger(
        self,
        dx: float,
        dy: float,
        bullets: list[tuple[float, float, float, float, float]],
        enemies: list[tuple[float, float, float, float, float, str]],
        spawns: list[tuple[float, float, float]],
        wall_left: float | None,
        wall_right: float | None,
        wall_top: float | None,
        wall_bottom: float | None,
        *,
        enemy_dist_mul: float = 1.0,
    ) -> tuple[float, str]:
        cfg = self.cfg
        vp = cfg.player_speed_norm
        # Compute physically achievable velocity (if pressing into a touching wall, real velocity is 0 along that axis!)
        eff_dx, eff_dy = dx, dy
        if wall_left is not None and wall_left <= 0.04 and eff_dx < 0.0:
            eff_dx = 0.0
        if wall_right is not None and wall_right <= 0.04 and eff_dx > 0.0:
            eff_dx = 0.0
        if wall_top is not None and wall_top <= 0.04 and eff_dy < 0.0:
            eff_dy = 0.0
        if wall_bottom is not None and wall_bottom <= 0.04 and eff_dy > 0.0:
            eff_dy = 0.0
        pvx = eff_dx * vp
        pvy = eff_dy * vp

        bullet_danger = 0.0
        enemy_danger = 0.0
        charger_danger = 0.0
        heavy_danger = 0.0
        spawn_danger = 0.0
        wall_danger = 0.0

        # 1. Trajectory-aware bullet avoidance (CPA + multi-horizon)
        t_horizon = max(cfg.lookahead_times) if cfg.lookahead_times else 0.30
        for bx, by, bvx, bvy, br in bullets:
            dist_now = math.hypot(bx, by)
            if dist_now > 0.65:
                continue

            b_speed = math.hypot(bvx, bvy)
            if b_speed > 1.8:
                scale = 1.8 / b_speed
                bvx *= scale
                bvy *= scale

            cpa_dist, cpa_t = _closest_approach_distance(
                bx, by, bvx - pvx, bvy - pvy, t_horizon + 0.12
            )
            eff_dist = max(cpa_dist - br - 0.025, 0.008)
            safe = cfg.bullet_safe_dist

            if eff_dist < safe:
                urgency = 1.0 / (1.0 + cpa_t * 2.2)
                ratio = (safe - eff_dist) / safe
                penalty = cfg.bullet_weight * urgency * (ratio * ratio * 3.0 + (0.04 / eff_dist))
                if b_speed > 0.08:
                    penalty *= 1.0 + cfg.bullet_path_bonus * max(0.0, 1.0 - eff_dist / safe)
                bullet_danger += min(penalty, 65.0)

        # 2. Per-archetype enemy threat evaluation (physically wall-clamped future player position!)
        for ex, ey, evx, evy, er, subtype in enemies:
            dist_now = math.hypot(ex, ey)
            if dist_now > 0.65:
                continue

            e_speed = math.hypot(evx, evy)
            max_spd = 1.6 if subtype == "charger" else 0.9
            if e_speed > max_spd:
                scale = max_spd / e_speed
                evx *= scale
                evy *= scale

            if subtype == "charger":
                w_mul = 1.55
                safe_e = cfg.enemy_safe_dist * 1.45 * enemy_dist_mul + er
                panic_e = cfg.enemy_panic_dist * 1.35 * enemy_dist_mul + er
            elif subtype == "heavy":
                w_mul = 1.45
                safe_e = cfg.enemy_safe_dist * 1.32 * enemy_dist_mul + er * 1.55
                panic_e = cfg.enemy_panic_dist * 1.35 * enemy_dist_mul + er * 1.30
            elif subtype == "ranged":
                w_mul = 1.15
                safe_e = cfg.enemy_safe_dist * 1.15 * enemy_dist_mul + er
                panic_e = cfg.enemy_panic_dist * enemy_dist_mul + er
            else:
                w_mul = 1.0
                safe_e = cfg.enemy_safe_dist * enemy_dist_mul + er
                panic_e = cfg.enemy_panic_dist * enemy_dist_mul + er

            size_factor = 1.0 + min(er * 8.0, 0.85)
            worst_e = 0.0

            if subtype == "charger" and e_speed > 0.22:
                cpa_d, cpa_t = _closest_approach_distance(ex, ey, evx - pvx, evy - pvy, 0.45)
                eff_cpa = max(cpa_d - er - 0.03, 0.012)
                if eff_cpa < safe_e:
                    r_c = (safe_e - eff_cpa) / safe_e
                    urg = 1.0 / (1.0 + cpa_t * 2.0)
                    worst_e = min(cfg.enemy_weight * w_mul * urg * (r_c * r_c * 3.8 + 0.06 / eff_cpa), 55.0)

            for t in cfg.lookahead_times:
                vel_lead = 0.85 if subtype == "charger" else 0.65
                sx, sy = self._clamp_step_to_walls(
                    dx * vp * t, dy * vp * t, wall_left, wall_right, wall_top, wall_bottom
                )
                fx = ex + evx * t * vel_lead - sx
                fy = ey + evy * t * vel_lead - sy
                d = max(math.hypot(fx, fy) - er - 0.02, 0.012)
                if d < safe_e:
                    r = (safe_e - d) / safe_e
                    val = cfg.enemy_weight * w_mul * size_factor * (r * r * 2.4)
                    if d < panic_e:
                        val += cfg.enemy_weight * w_mul * size_factor * (0.048 / d)
                    val = min(val, 45.0)
                    if val > worst_e:
                        worst_e = val

            enemy_danger += worst_e
            if subtype == "charger":
                charger_danger += worst_e
            elif subtype == "heavy":
                heavy_danger += worst_e

        # 3. Red spawn warning crosses
        for sx_e, sy_e, sr in spawns:
            safe_s = cfg.spawn_safe_dist + sr
            worst_s = 0.0
            for t in cfg.lookahead_times:
                sx, sy = self._clamp_step_to_walls(
                    dx * vp * t, dy * vp * t, wall_left, wall_right, wall_top, wall_bottom
                )
                fx = sx_e - sx
                fy = sy_e - sy
                d = max(math.hypot(fx, fy) - sr, 0.012)
                if d < safe_s:
                    r = (safe_s - d) / safe_s
                    val = cfg.spawn_weight * (r * r * 2.5 + 0.02 / d)
                    if val > worst_s:
                        worst_s = val
            spawn_danger += worst_s

        # 4. Strong non-capped Arena Wall Barrier (scales up steeply so enemies can NEVER push you into walls!)
        wm = max(cfg.wall_margin, 0.24)
        for t in cfg.lookahead_times:
            shift_x = dx * vp * t
            shift_y = dy * vp * t
            w_step = 0.0
            if wall_left is not None:
                d_l = wall_left + shift_x
                if d_l < wm:
                    r = (wm - max(d_l, 0.0)) / wm
                    w_step += cfg.wall_weight * (r * r * 4.5 + 0.14 / max(d_l, 0.012))
                    if d_l <= 0.03 and dx < -0.1:
                        w_step += 85.0
            if wall_right is not None:
                d_r = wall_right - shift_x
                if d_r < wm:
                    r = (wm - max(d_r, 0.0)) / wm
                    w_step += cfg.wall_weight * (r * r * 4.5 + 0.14 / max(d_r, 0.012))
                    if d_r <= 0.03 and dx > 0.1:
                        w_step += 85.0
            if wall_top is not None:
                d_t = wall_top + shift_y
                if d_t < wm:
                    r = (wm - max(d_t, 0.0)) / wm
                    w_step += cfg.wall_weight * (r * r * 4.5 + 0.14 / max(d_t, 0.012))
                    if d_t <= 0.03 and dy < -0.1:
                        w_step += 85.0
            if wall_bottom is not None:
                d_b = wall_bottom - shift_y
                if d_b < wm:
                    r = (wm - max(d_b, 0.0)) / wm
                    w_step += cfg.wall_weight * (r * r * 4.5 + 0.14 / max(d_b, 0.012))
                    if d_b <= 0.03 and dy > 0.1:
                        w_step += 85.0
            wall_danger = max(wall_danger, w_step)

        total = bullet_danger + enemy_danger + spawn_danger + wall_danger
        threats = (
            (bullet_danger, "bullet"),
            (charger_danger, "charger"),
            (heavy_danger, "heavy"),
            (enemy_danger - charger_danger - heavy_danger, "enemy"),
            (spawn_danger, "spawn"),
            (wall_danger, "wall"),
        )
        dom = max(threats, key=lambda x: x[0])[1]
        return total, dom

    @staticmethod
    def _archetype_anticipation_bonus(
        dx: float,
        dy: float,
        enemies: list[tuple[float, float, float, float, float, str]],
    ) -> float:
        """Proactive directional anticipation tailored to Chargers (sidestep) and Ranged spitters (strafe)."""
        bonus = 0.0
        for ex, ey, _evx, _evy, _er, subtype in enemies:
            d = math.hypot(ex, ey)
            if d < 0.04:
                continue
            ux, uy = ex / d, ey / d
            # Perpendicularity |cross(move, to_enemy)| = 1.0 when moving sideways, 0.0 when running along line
            perp = abs(dx * (-uy) + dy * ux)
            away = -(dx * ux + dy * uy)

            if subtype == "charger" and d < 0.36:
                # Anticipate impending dash: strongly prefer perpendicular sidestep over backing straight down dash line!
                prox = 1.0 - d / 0.36
                bonus += 1.35 * prox * perp - 0.35 * prox * max(0.0, -away)
            elif subtype == "ranged" and d < 0.50:
                # Anticipate aimed red bullets: keep strafing sideways relative to ranged spitters!
                prox = 1.0 - d / 0.50
                bonus += 0.65 * prox * perp
        return min(bonus, 2.2)

    @staticmethod
    def _forward_crowd_penalty(
        dx: float,
        dy: float,
        enemies: list[tuple[float, float, float, float, float, str]],
    ) -> float:
        penalty = 0.0
        for ex, ey, _evx, _evy, _er, subtype in enemies:
            dist = math.hypot(ex, ey)
            if dist < 1e-4 or dist > 0.45:
                continue
            cos_a = (ex * dx + ey * dy) / dist
            if cos_a > 0.35:
                mul = 1.45 if subtype in ("heavy", "charger") else 1.0
                penalty += mul * cos_a * (1.0 - dist / 0.45)
        return min(penalty, 4.5)

    @staticmethod
    def _corner_escape_vector(
        wall_left: float | None,
        wall_right: float | None,
        wall_top: float | None,
        wall_bottom: float | None,
        thresh: float,
    ) -> tuple[float, float]:
        esc_x = 0.0
        esc_y = 0.0
        near_h = False
        near_v = False

        if wall_left is not None and wall_left < thresh:
            esc_x += 1.0
            near_h = True
        if wall_right is not None and wall_right < thresh:
            esc_x -= 1.0
            near_h = True
        if wall_top is not None and wall_top < thresh:
            esc_y += 1.0
            near_v = True
        if wall_bottom is not None and wall_bottom < thresh:
            esc_y -= 1.0
            near_v = True

        # Only trigger strong corner-escape when squeezed on both axes
        if near_h and near_v:
            norm = math.hypot(esc_x, esc_y)
            if norm > 1e-5:
                return esc_x / norm, esc_y / norm
        return 0.0, 0.0

    @staticmethod
    def _find_safest_open_zone(
        px: float,
        py: float,
        h: float,
        arena,
        enemies: list[Entity],
        bullets: list[Entity],
    ) -> tuple[float, float, float]:
        """Sample a 6x4 grid over the visible playable arena to steer toward the widest open safe region."""
        aw = arena.right - arena.left
        ah = arena.bottom - arena.top
        if aw < 80 or ah < 80 or not (
            arena.has_left_wall or arena.has_right_wall or arena.has_top_wall or arena.has_bottom_wall or len(enemies) >= 4
        ):
            return 0.0, 0.0, 0.0

        best_score = -1e9
        best_gx, best_gy = px, py
        for ix in range(6):
            gx = arena.left + aw * (0.14 + 0.72 * (ix / 5.0))
            for iy in range(4):
                gy = arena.top + ah * (0.16 + 0.68 * (iy / 3.0))
                # Clearance from visible walls
                wall_clear = 0.35
                if arena.has_left_wall:
                    wall_clear = min(wall_clear, (gx - arena.left) / h)
                if arena.has_right_wall:
                    wall_clear = min(wall_clear, (arena.right - gx) / h)
                if arena.has_top_wall:
                    wall_clear = min(wall_clear, (gy - arena.top) / h)
                if arena.has_bottom_wall:
                    wall_clear = min(wall_clear, (arena.bottom - gy) / h)

                # Clearance from enemies and bullets
                min_e = 0.55
                crowd = 0.0
                for en in enemies:
                    d = math.hypot(gx - en.x, gy - en.y) / h
                    if d < min_e:
                        min_e = d
                    if d < 0.38:
                        crowd += (0.38 - d) * (1.4 if en.subtype in ("heavy", "charger") else 1.0)
                for bl in bullets:
                    d = math.hypot(gx - bl.x, gy - bl.y) / h
                    if d < 0.25:
                        crowd += (0.25 - d) * 1.6

                sc = min_e * 2.2 + wall_clear * 2.4 - crowd * 1.4
                if sc > best_score:
                    best_score = sc
                    best_gx, best_gy = gx, gy

        dx = (best_gx - px) / h
        dy = (best_gy - py) / h
        dist = math.hypot(dx, dy)
        if dist < 0.14:
            return 0.0, 0.0, 0.0
        # Stronger pull when player is currently near a wall and a big empty safe region exists across the screen!
        strength = min(2.4, 0.85 + dist * 1.8)
        return dx / dist, dy / dist, strength

    @staticmethod
    def _open_space_clearance(
        dx: float,
        dy: float,
        bullets: list[tuple[float, float, float, float, float]],
        enemies: list[tuple[float, float, float, float, float, str]],
        wall_left: float | None,
        wall_right: float | None,
        wall_top: float | None,
        wall_bottom: float | None,
    ) -> float:
        """Cast a 4-depth escape-corridor probe along (dx, dy) to avoid dead-end corners and dense pockets."""
        probes = (0.10, 0.19, 0.28, 0.38)
        clear = 0.0
        for dist in probes:
            px = dx * dist
            py = dy * dist
            # Stop ray if it hits an arena wall margin
            if wall_left is not None and (wall_left + px) < 0.06:
                break
            if wall_right is not None and (wall_right - px) < 0.06:
                break
            if wall_top is not None and (wall_top + py) < 0.06:
                break
            if wall_bottom is not None and (wall_bottom - py) < 0.06:
                break

            blocked = False
            for ex, ey, _evx, _evy, er, _sub in enemies:
                if math.hypot(px - ex, py - ey) < 0.105 + er:
                    blocked = True
                    break
            if not blocked:
                for bx, by, _bvx, _bvy, br in bullets:
                    if math.hypot(px - bx, py - by) < 0.085 + br:
                        blocked = True
                        break
            if blocked:
                break
            clear += 0.25
        return clear

    def _best_followup_score(
        self,
        dx1: float,
        dy1: float,
        bullets: list[tuple[float, float, float, float, float]],
        enemies: list[tuple[float, float, float, float, float, str]],
        spawns: list[tuple[float, float, float]],
        wall_left: float | None,
        wall_right: float | None,
        wall_top: float | None,
        wall_bottom: float | None,
        *,
        enemy_dist_mul: float = 1.0,
    ) -> float:
        """2-step lookahead rollout: simulate 0.22s along (dx1, dy1) and evaluate best smooth exit 0.24s later.

        Prevents walking into dead-end corners or getting encircled by monster waves.
        """
        t1 = 0.22
        vp = self.cfg.player_speed_norm
        raw_sx1 = dx1 * vp * t1
        raw_sy1 = dy1 * vp * t1

        # Reject immediately if step 1 attempts to walk straight into/through a solid wall
        if (
            (wall_left is not None and (wall_left + raw_sx1) < 0.02 and dx1 < -0.1)
            or (wall_right is not None and (wall_right - raw_sx1) < 0.02 and dx1 > 0.1)
            or (wall_top is not None and (wall_top + raw_sy1) < 0.02 and dy1 < -0.1)
            or (wall_bottom is not None and (wall_bottom - raw_sy1) < 0.02 and dy1 > 0.1)
        ):
            return -120.0

        sx1, sy1 = self._clamp_step_to_walls(
            raw_sx1, raw_sy1, wall_left, wall_right, wall_top, wall_bottom
        )

        # Shift walls and entities into the future frame at t1
        wl1 = (wall_left + sx1) if wall_left is not None else None
        wr1 = (wall_right - sx1) if wall_right is not None else None
        wt1 = (wall_top + sy1) if wall_top is not None else None
        wb1 = (wall_bottom - sy1) if wall_bottom is not None else None

        b1 = [(bx + bvx * t1 - sx1, by + bvy * t1 - sy1, bvx, bvy, br) for bx, by, bvx, bvy, br in bullets]
        e1 = [
            (ex + evx * t1 * 0.6 - sx1, ey + evy * t1 * 0.6 - sy1, evx, evy, er, sub)
            for ex, ey, evx, evy, er, sub in enemies
        ]
        s1 = [(sx - sx1, sy - sy1, sr) for sx, sy, sr in spawns]

        best_val = -1e9
        for name2, dx2, dy2, _keys2 in DIRECTIONS:
            if name2 == "IDLE":
                continue
            # Only consider smooth continuations (dot >= -0.05 -> same, +-45 deg, +-90 deg)
            if (dx1 * dx2 + dy1 * dy2) < -0.05:
                continue
            d2, _ = self._evaluate_danger(
                dx2, dy2, b1, e1, s1, wl1, wr1, wt1, wb1, enemy_dist_mul=enemy_dist_mul
            )
            cl2 = self._open_space_clearance(dx2, dy2, b1, e1, wl1, wr1, wt1, wb1)
            val = cl2 * 1.2 - d2
            if val > best_val:
                best_val = val
        return best_val if best_val > -1e8 else -10.0

    def _compute_arena_loop_guide(
        self,
        wall_left: float | None,
        wall_right: float | None,
        wall_top: float | None,
        wall_bottom: float | None,
        bullets: list[tuple[float, float, float, float, float]],
        enemies: list[tuple[float, float, float, float, float, str]],
        spawns: list[tuple[float, float, float]],
        *,
        has_loot: bool,
        enemy_dist_mul: float = 1.0,
    ) -> tuple[float, float, float]:
        """Return (gx, gy, weight) driving a continuous Danger-5 circular kiting loop around the arena.

        - Near any wall (even a single wall): peels inward AND loops tangentially around the map perimeter.
        - In open space: circles tangentially around the enemy pack instead of backing straight into walls.
        - Automatically reverses orbit direction (CW <-> CCW) if the forward loop is blocked by a dense threat.
        """
        cfg = self.cfg
        wm = cfg.wall_margin
        nx = 0.0
        ny = 0.0
        min_wall = 999.0

        if wall_left is not None:
            w_l = max(0.25, min(1.0, (wm * 2.2 - wall_left) / max(wm * 1.8, 0.05)))
            nx += w_l
            min_wall = min(min_wall, wall_left)
        if wall_right is not None:
            w_r = max(0.25, min(1.0, (wm * 2.2 - wall_right) / max(wm * 1.8, 0.05)))
            nx -= w_r
            min_wall = min(min_wall, wall_right)
        if wall_top is not None:
            w_t = max(0.25, min(1.0, (wm * 2.2 - wall_top) / max(wm * 1.8, 0.05)))
            ny += w_t
            min_wall = min(min_wall, wall_top)
        if wall_bottom is not None:
            w_b = max(0.25, min(1.0, (wm * 2.2 - wall_bottom) / max(wm * 1.8, 0.05)))
            ny -= w_b
            min_wall = min(min_wall, wall_bottom)

        # Case 1: At least one wall is visible -> loop along perimeter + peel back toward safe mid-ring!
        n_len = math.hypot(nx, ny)
        if n_len > 1e-4:
            nx /= n_len
            ny /= n_len

            # Clockwise tangent (+1) = (ny, -nx); CCW (-1) = (-ny, nx)
            tx = ny * self._orbit_sign
            ty = -nx * self._orbit_sign

            # Check if forward orbit side is heavily blocked vs reverse side -> flip orbit direction cleanly
            now = time.perf_counter()
            if (now - self._last_flip_ts) >= 1.2:
                fwd_d, _ = self._evaluate_danger(
                    tx, ty, bullets, enemies, spawns, wall_left, wall_right, wall_top, wall_bottom
                )
                rev_d, _ = self._evaluate_danger(
                    -tx, -ty, bullets, enemies, spawns, wall_left, wall_right, wall_top, wall_bottom
                )
                if fwd_d > rev_d + 1.6:
                    self._orbit_sign = -self._orbit_sign
                    self._last_flip_ts = now
                    tx, ty = -tx, -ty

            # Closer to wall -> stronger inward peel; mid-ring -> smoother circular glide
            if min_wall < wm * 1.15:
                inward_mix, tang_mix, weight = 0.72, 0.69, 2.35
            else:
                inward_mix, tang_mix, weight = 0.35, 0.94, 1.35

            gx = nx * inward_mix + tx * tang_mix
            gy = ny * inward_mix + ty * tang_mix
            glen = max(math.hypot(gx, gy), 1e-5)
            return gx / glen, gy / glen, weight

        # Case 2: Open arena -> circle tangentially around nearby enemies so they clump up behind us!
        if enemies:
            cx_e = 0.0
            cy_e = 0.0
            w_sum = 0.0
            for ex, ey, _evx, _evy, _er, _sub in enemies:
                d = math.hypot(ex, ey)
                if 0.02 < d < 0.60:
                    w = 1.0 / (d + 0.12)
                    cx_e += (ex / d) * w
                    cy_e += (ey / d) * w
                    w_sum += w
            e_len = math.hypot(cx_e, cy_e)
            if w_sum > 0.0 and e_len > 1e-4:
                ex_n = cx_e / e_len
                ey_n = cy_e / e_len
                # Tangent around enemy pack (+ slight outward component to keep safe kiting distance)
                tx = ey_n * self._orbit_sign
                ty = -ex_n * self._orbit_sign

                now = time.perf_counter()
                if (now - self._last_flip_ts) >= 1.2:
                    fwd_d, _ = self._evaluate_danger(
                        tx, ty, bullets, enemies, spawns, wall_left, wall_right, wall_top, wall_bottom
                    )
                    rev_d, _ = self._evaluate_danger(
                        -tx, -ty, bullets, enemies, spawns, wall_left, wall_right, wall_top, wall_bottom
                    )
                    if fwd_d > rev_d + 1.8:
                        self._orbit_sign = -self._orbit_sign
                        self._last_flip_ts = now
                        tx, ty = -tx, -ty

                # Slight outward kite blend (keeps comfortable distance while orbiting, never running straight back)
                gx = tx * 0.88 - ex_n * 0.47
                gy = ty * 0.88 - ey_n * 0.47
                glen = max(math.hypot(gx, gy), 1e-5)
                return gx / glen, gy / glen, 0.95

        # Case 3: Open arena, no enemies, no tempting loot -> gentle forward cruise along current heading
        if not has_loot and (self._last_dx != 0.0 or self._last_dy != 0.0):
            return self._last_dx, self._last_dy, 0.35

        return 0.0, 0.0, 0.0

    def _evaluate_pickups(
        self,
        dx: float,
        dy: float,
        materials: list[tuple[float, float]],
        crates: list[tuple[float, float]],
        bullets: list[tuple[float, float, float, float, float]],
        enemies: list[tuple[float, float, float, float, float, str]],
        *,
        material_mul: float = 1.0,
        crate_mul: float = 1.0,
    ) -> float:
        cfg = self.cfg
        max_d = cfg.pickup_max_dist
        score = 0.0

        def _is_guarded(tx: float, ty: float) -> bool:
            for bx, by, _bvx, _bvy, _br in bullets:
                if math.hypot(tx - bx, ty - by) < 0.11:
                    return True
            for ex, ey, _evx, _evy, er, _sub in enemies:
                if math.hypot(tx - ex, ty - ey) < 0.10 + er:
                    return True
            return False

        # Crates / healing fruits have high priority (boosted heavily when wounded / low HP!)
        if crate_mul > 0.01:
            for cx, cy in crates:
                d = math.hypot(cx, cy)
                if d < 0.02 or d > max_d * 1.35 or _is_guarded(cx, cy):
                    continue
                align = (cx * dx + cy * dy) / d
                if align > 0.25:
                    score += cfg.crate_weight * crate_mul * align * (1.0 - d / (max_d * 1.35))

        # Materials (suppressed completely in low-HP crisis!)
        if material_mul > 0.01:
            mat_sum = 0.0
            for mx, my in materials:
                d = math.hypot(mx, my)
                if d < 0.015 or d > max_d or _is_guarded(mx, my):
                    continue
                align = (mx * dx + my * dy) / d
                if align > 0.30:
                    mat_sum += align * (1.0 - d / max_d)
            score += cfg.material_weight * material_mul * min(mat_sum, 2.2)

        return score
