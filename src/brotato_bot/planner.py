from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import numpy as np

from .models import ArenaBounds, Entity, PerceptionState

# 8-connected grid neighbor offsets (dx, dy, step_length)
_NEIGHBORS: tuple[tuple[int, int, float], ...] = (
    (1, 0, 1.0),
    (-1, 0, 1.0),
    (0, 1, 1.0),
    (0, -1, 1.0),
    (1, 1, 1.4142),
    (1, -1, 1.4142),
    (-1, 1, 1.4142),
    (-1, -1, 1.4142),
)


@dataclass(slots=True)
class PlanResult:
    """Output of the 24x14 dynamic risk-costmap Dijkstra path planner."""

    target_dx: float  # Unit pure-pursuit steering X toward lookahead waypoint
    target_dy: float  # Unit pure-pursuit steering Y toward lookahead waypoint
    confidence: float  # Strength of macro path guidance (0..1)
    goal_x: float
    goal_y: float
    goal_kind: str  # "arena_loop" | "escape_gap" | "loot_sweep" | "heal_fruit"
    path_px: list[tuple[float, float]]  # Smoothed screen-space polyline for Live Debug
    orbit_sign: float


class TacticalPathPlanner:
    """Real-time 24x14 dynamic risk-costmap + Dijkstra global path planner for Brotato.

    Solves what local 8-ray steering cannot:
    1. Sees full bullet flight tubes (t=0..0.70s), enemy predicted paths, charger dash lanes,
       spawn crosses, and arena wall buffers on one unified 2D risk grid.
    2. Finds true multi-turn escape routes around U-shaped enemy swarms and out of corners.
    3. Commits smoothly to a macro destination (orbit loop / open sanctuary / safe healing fruit /
       safe loot cluster) with goal persistence so the character glides like a Danger-5 player
       instead of twitching like a Roomba.
    """

    GRID_W = 24
    GRID_H = 14

    def __init__(self) -> None:
        self._orbit_sign: float = 1.0  # +1.0 = CW loop, -1.0 = CCW loop
        self._prev_goal_norm: tuple[float, float] | None = None
        self._orbit_angle: float = 0.0
        self._flip_cooldown: int = 0

    def reset(self) -> None:
        self._prev_goal_norm = None
        self._flip_cooldown = 0

    def plan(
        self,
        state: PerceptionState,
        *,
        mode: str = "balanced",
        hp_crisis: bool = False,
        hp_wounded: bool = False,
        enemy_dist_mul: float = 1.0,
        material_mul: float = 1.0,
        crate_mul: float = 1.0,
    ) -> PlanResult:
        w = max(float(state.frame_width), 1.0)
        h = max(float(state.frame_height), 1.0)
        ar = state.arena

        # Playable region bounds in pixels (keep macro goals clear of top wave-timer HUD strip)
        ax1 = max(0.0, ar.left)
        ay1 = max(h * 0.11, ar.top) if not ar.has_top_wall else max(0.0, ar.top)
        ax2 = min(w, ar.right)
        ay2 = min(h, ar.bottom)
        aw = max(ax2 - ax1, 40.0)
        ah = max(ay2 - ay1, 40.0)

        gw, gh = self.GRID_W, self.GRID_H
        cell_w = aw / gw
        cell_h = ah / gh

        # Grid cell centers in pixels (shape: [gh, gw])
        xs = ax1 + (np.arange(gw, dtype=np.float32) + 0.5) * cell_w
        ys = ay1 + (np.arange(gh, dtype=np.float32) + 0.5) * cell_h
        gx_grid, gy_grid = np.meshgrid(xs, ys)

        # Normalize distances relative to frame height H
        inv_h = 1.0 / h

        # ------------------------------------------------------------------
        # 1. Build 2D Dynamic Risk Costmap (vectorized NumPy: ~0.15ms!)
        # ------------------------------------------------------------------
        # Base traversal cost = 1.0 per step
        cell_risk = np.zeros((gh, gw), dtype=np.float32)

        # 1a. Arena wall margin cost + rounded corner avoidance (keeps paths on an oval safe racetrack!)
        wall_margin_px = h * 0.25
        ml = np.zeros((gh, gw), dtype=np.float32)
        mr = np.zeros((gh, gw), dtype=np.float32)
        mt = np.zeros((gh, gw), dtype=np.float32)
        mb = np.zeros((gh, gw), dtype=np.float32)
        if ar.has_left_wall:
            d = np.maximum(gx_grid - ax1, 1.0)
            ml = np.clip((wall_margin_px - d) / wall_margin_px, 0.0, 1.0)
            cell_risk += (ml * ml) * 20.0 + np.where(d < h * 0.09, 40.0, 0.0)
        if ar.has_right_wall:
            d = np.maximum(ax2 - gx_grid, 1.0)
            mr = np.clip((wall_margin_px - d) / wall_margin_px, 0.0, 1.0)
            cell_risk += (mr * mr) * 20.0 + np.where(d < h * 0.09, 40.0, 0.0)
        if ar.has_top_wall:
            d = np.maximum(gy_grid - ay1, 1.0)
            mt = np.clip((wall_margin_px - d) / wall_margin_px, 0.0, 1.0)
            cell_risk += (mt * mt) * 20.0 + np.where(d < h * 0.09, 40.0, 0.0)
        if ar.has_bottom_wall:
            d = np.maximum(ay2 - gy_grid, 1.0)
            mb = np.clip((wall_margin_px - d) / wall_margin_px, 0.0, 1.0)
            cell_risk += (mb * mb) * 20.0 + np.where(d < h * 0.09, 40.0, 0.0)

        # Extra rounded-corner dead-end penalty where horizontal + vertical walls meet
        corner_prod = np.maximum(ml, mr) * np.maximum(mt, mb)
        cell_risk += corner_prod * 22.0

        # 1b. Enemy predictive risk footprints (archetype-aware!)
        for en in state.enemies:
            er_norm = en.radius * inv_h
            sub = en.subtype
            if sub == "charger":
                safe_r = (0.25 * enemy_dist_mul + er_norm) * h
                peak = 40.0
            elif sub == "heavy":
                safe_r = (0.26 * enemy_dist_mul + er_norm * 1.45) * h
                peak = 38.0
            elif sub == "ranged":
                safe_r = (0.21 * enemy_dist_mul + er_norm) * h
                peak = 26.0
            else:
                safe_r = (0.21 * enemy_dist_mul + er_norm) * h
                peak = 28.0

            # Paint current position + predicted +0.30s position
            inv_r2 = 1.0 / max(safe_r * safe_r, 100.0)
            dx0 = gx_grid - en.x
            dy0 = gy_grid - en.y
            d2_now = (dx0 * dx0 + dy0 * dy0) * inv_r2
            cell_risk += peak * np.exp(-2.2 * d2_now)

            spd = math.hypot(en.vx, en.vy)
            if spd > 18.0:
                lead_t = 0.40 if sub == "charger" else 0.28
                fx = en.x + en.vx * lead_t
                fy = en.y + en.vy * lead_t
                dx1 = gx_grid - fx
                dy1 = gy_grid - fy
                d2_fut = (dx1 * dx1 + dy1 * dy1) * inv_r2
                cell_risk += (peak * 0.75) * np.exp(-2.0 * d2_fut)

            # Chargers also paint a directional dash lane toward player so path cuts sideways!
            if sub == "charger":
                vx_c = en.vx if spd > 35.0 else (state.player_x - en.x)
                vy_c = en.vy if spd > 35.0 else (state.player_y - en.y)
                vlen = math.hypot(vx_c, vy_c)
                if vlen > 15.0:
                    ux, uy = vx_c / vlen, vy_c / vlen
                    seg_len = min(h * 0.34, max(vlen, h * 0.22))
                    proj = np.clip(dx0 * ux + dy0 * uy, 0.0, seg_len)
                    perp_d2 = (dx0 - proj * ux) ** 2 + (dy0 - proj * uy) ** 2
                    tube_r = max(en.radius + h * 0.065, 18.0)
                    cell_risk += 24.0 * np.exp(-perp_d2 / (tube_r * tube_r))

        # 1c. Red enemy bullets: full straight-line trajectory tube from t=0..0.72s!
        for bl in state.bullets:
            dx0 = gx_grid - bl.x
            dy0 = gy_grid - bl.y
            spd = math.hypot(bl.vx, bl.vy)
            tube_r = max(bl.radius + h * 0.085, 20.0)
            if spd > 25.0:
                ux, uy = bl.vx / spd, bl.vy / spd
                seg_len = min(spd * 0.75, h * 0.70)
                proj = np.clip(dx0 * ux + dy0 * uy, -tube_r * 0.4, seg_len)
                perp_d2 = (dx0 - proj * ux) ** 2 + (dy0 - proj * uy) ** 2
                # Higher risk closer to bullet's immediate future, tapering smoothly along tube
                taper = 1.0 - 0.30 * np.clip(proj / max(seg_len, 1.0), 0.0, 1.0)
                cell_risk += 60.0 * taper * np.exp(-perp_d2 / (tube_r * tube_r))
            else:
                cell_risk += 48.0 * np.exp(-(dx0 * dx0 + dy0 * dy0) / (tube_r * tube_r * 1.4))

        # 1d. Red spawn warning crosses (avoid routing through about-to-spawn monsters)
        for sp in state.spawns:
            sr = max(sp.radius + h * 0.10, 22.0)
            dx0 = gx_grid - sp.x
            dy0 = gy_grid - sp.y
            cell_risk += 20.0 * np.exp(-(dx0 * dx0 + dy0 * dy0) / (sr * sr))

        # ------------------------------------------------------------------
        # 2. Dijkstra Shortest-Risk Search from Player Cell (~0.35ms!)
        # ------------------------------------------------------------------
        pgx = int(np.clip((state.player_x - ax1) / cell_w, 0, gw - 1))
        pgy = int(np.clip((state.player_y - ay1) / cell_h, 0, gh - 1))

        # Traversal cost per cell = 1.0 + cell_risk (keeps path short AND maximally safe)
        step_cost = 1.0 + cell_risk
        dist_map = np.full((gh, gw), 1e9, dtype=np.float64)
        parent_x = np.full((gh, gw), -1, dtype=np.int16)
        parent_y = np.full((gh, gw), -1, dtype=np.int16)

        dist_map[pgy, pgx] = 0.0
        pq: list[tuple[float, int, int]] = [(0.0, pgx, pgy)]

        while pq:
            cur_d, cx, cy = heapq.heappop(pq)
            if cur_d > dist_map[cy, cx] + 1e-6:
                continue
            for ndx, ndy, step_len in _NEIGHBORS:
                nx, ny = cx + ndx, cy + ndy
                if 0 <= nx < gw and 0 <= ny < gh:
                    nd = cur_d + step_len * float(step_cost[ny, nx])
                    if nd < dist_map[ny, nx]:
                        dist_map[ny, nx] = nd
                        parent_x[ny, nx] = cx
                        parent_y[ny, nx] = cy
                        heapq.heappush(pq, (nd, nx, ny))

        # ------------------------------------------------------------------
        # 3. Macro Destination Scoring (Open Sanctuary + Arena Loop + Safe Loot/Heal)
        # ------------------------------------------------------------------
        # 3a. Local safety & openness of each destination cell
        # Smooth cell_risk with a 3x3 average so destinations sit in WIDE safe pockets, not 1-cell cracks!
        padded = np.pad(cell_risk, 1, mode="edge")
        local_risk = (
            padded[:-2, :-2] + padded[:-2, 1:-1] + padded[:-2, 2:]
            + padded[1:-1, :-2] + padded[1:-1, 1:-1] * 2.0 + padded[1:-1, 2:]
            + padded[2:, :-2] + padded[2:, 1:-1] + padded[2:, 2:]
        ) / 10.0

        # 3b. Arena-Loop Orbit Progress: smooth Danger-5 circular kiting loop!
        # Works both when 1-2 walls are visible (zoomed-in live Brotato) AND when all 4 walls are visible!
        mid_x = (ax1 + ax2) * 0.5
        mid_y = (ay1 + ay2) * 0.5
        rel_px = (state.player_x - mid_x) / max(aw * 0.5, 20.0)
        rel_py = (state.player_y - mid_y) / max(ah * 0.5, 20.0)

        # Proximity-weighted inward wall normal (never cancels to 0 when opposite walls are both visible!)
        in_x = 0.0
        in_y = 0.0
        if ar.has_left_wall:
            dl = max((state.player_x - ax1) * inv_h, 0.04)
            in_x += 1.0 / (dl + 0.10)
        if ar.has_right_wall:
            dr = max((ax2 - state.player_x) * inv_h, 0.04)
            in_x -= 1.0 / (dr + 0.10)
        if ar.has_top_wall:
            dt_w = max((state.player_y - ay1) * inv_h, 0.04)
            in_y += 1.0 / (dt_w + 0.10)
        if ar.has_bottom_wall:
            db = max((ay2 - state.player_y) * inv_h, 0.04)
            in_y -= 1.0 / (db + 0.10)

        in_l = math.hypot(in_x, in_y)
        if in_l > 0.35:
            in_x /= in_l
            in_y /= in_l
            # Clockwise (+1) tangent along visible wall(s): (+in_y, -in_x) in screen coords (+X right, +Y down)
            tang_x = in_y * self._orbit_sign
            tang_y = -in_x * self._orbit_sign
            orb_x = in_x * 0.42 + tang_x * 0.90
            orb_y = in_y * 0.42 + tang_y * 0.90
        elif (ar.has_left_wall and ar.has_right_wall) or (ar.has_top_wall and ar.has_bottom_wall):
            # Centered inside a full-arena view: orbit smoothly around arena center on a mid-ring!
            r_cent = math.hypot(rel_px, rel_py)
            if r_cent > 0.12:
                ux_c, uy_c = rel_px / r_cent, rel_py / r_cent
                # CW tangent around center in screen coords: (-uy_c, +ux_c)
                tang_x = -uy_c * self._orbit_sign
                tang_y = ux_c * self._orbit_sign
                # Keep near ideal mid-ring (~0.48 of half-arena radius)
                radial_pull = 0.48 - r_cent
                orb_x = tang_x * 0.92 + ux_c * radial_pull * 0.8
                orb_y = tang_y * 0.92 + uy_c * radial_pull * 0.8
            else:
                self._orbit_angle = (self._orbit_angle + 0.025 * self._orbit_sign) % (2.0 * math.pi)
                orb_x = math.cos(self._orbit_angle)
                orb_y = math.sin(self._orbit_angle)
        else:
            # Open arena (no walls visible): orbit tangentially around enemy centroid
            if state.enemies:
                ex_m = sum(e.x - state.player_x for e in state.enemies) / len(state.enemies)
                ey_m = sum(e.y - state.player_y for e in state.enemies) / len(state.enemies)
                el = max(math.hypot(ex_m, ey_m), 1.0)
                ex_n, ey_n = ex_m / el, ey_m / el
                orb_x = ey_n * self._orbit_sign * 0.90 - ex_n * 0.43
                orb_y = -ex_n * self._orbit_sign * 0.90 - ey_n * 0.43
            else:
                self._orbit_angle = (self._orbit_angle + 0.015 * self._orbit_sign) % (2.0 * math.pi)
                orb_x = math.cos(self._orbit_angle)
                orb_y = math.sin(self._orbit_angle)
        ol = max(math.hypot(orb_x, orb_y), 1e-4)
        orb_x /= ol
        orb_y /= ol

        to_cell_x = (gx_grid - state.player_x) * inv_h
        to_cell_y = (gy_grid - state.player_y) * inv_h
        to_cell_d = np.hypot(to_cell_x, to_cell_y)

        # Ideal destination distance ~0.22H..0.60H away (far enough for true macro planning!)
        dist_bonus = np.clip(to_cell_d / 0.30, 0.0, 1.0) * 6.0 - np.maximum(0.0, to_cell_d - 0.65) * 4.0
        orbit_align = np.where(to_cell_d > 0.08, (to_cell_x * orb_x + to_cell_y * orb_y) / np.maximum(to_cell_d, 1e-3), 0.0)

        # 3c. Loot & Healing-Fruit Value Map (only on safe cells where local_risk < 6.5!)
        loot_bonus = np.zeros((gh, gw), dtype=np.float32)
        heal_bonus = np.zeros((gh, gw), dtype=np.float32)

        allow_mats = (mode == "balanced") and (not hp_crisis) and material_mul > 0.05
        allow_crates = ((mode == "balanced") or hp_crisis) and crate_mul > 0.05

        if allow_mats and state.materials:
            mat_w = (2.8 if not hp_wounded else 1.5) * material_mul
            for mt in state.materials:
                mgx = int(np.clip((mt.x - ax1) / cell_w, 0, gw - 1))
                mgy = int(np.clip((mt.y - ay1) / cell_h, 0, gh - 1))
                if local_risk[mgy, mgx] < 5.5:
                    # Spread slightly to immediate 3x3 neighborhood so clusters sum nicely
                    y0, y1 = max(0, mgy - 1), min(gh, mgy + 2)
                    x0, x1 = max(0, mgx - 1), min(gw, mgx + 2)
                    loot_bonus[y0:y1, x0:x1] += mat_w * 0.45
                    loot_bonus[mgy, mgx] += mat_w * 0.85
            loot_bonus = np.minimum(loot_bonus, 12.0)

        if allow_crates and state.crates:
            cr_w = (15.0 if hp_crisis else (9.5 if hp_wounded else 6.0)) * crate_mul
            for cr in state.crates:
                cgx = int(np.clip((cr.x - ax1) / cell_w, 0, gw - 1))
                cgy = int(np.clip((cr.y - ay1) / cell_h, 0, gh - 1))
                if local_risk[cgy, cgx] < (7.0 if hp_crisis else 5.0):
                    heal_bonus[cgy, cgx] = max(heal_bonus[cgy, cgx], cr_w)

        # 3d. Safety-gated goal persistence (prevents oscillation, but INSTANTLY drops a goal if threats invade it!)
        persist_bonus = np.zeros((gh, gw), dtype=np.float32)
        if self._prev_goal_norm is not None:
            pg_px = self._prev_goal_norm[0] * w
            pg_py = self._prev_goal_norm[1] * h
            d_prev = np.hypot(gx_grid - pg_px, gy_grid - pg_py) * inv_h
            safety_gate = np.clip(1.0 - local_risk / 8.0, 0.0, 1.0)
            persist_bonus = 3.8 * safety_gate * np.exp(-(d_prev * d_prev) / (0.18 * 0.18))

        # 3e. Combine total destination utility:
        #     High destination safety - path risk cost + orbit progress + loot/heal + goal persistence
        #     Use sublinear path-toll compression when crossing a threat ring so a cornered player
        #     ALWAYS routes through the thinnest gap into wide-open safe space rather than camping in place!
        has_wall_or_threat = (
            ar.has_left_wall
            or ar.has_right_wall
            or ar.has_top_wall
            or ar.has_bottom_wall
            or bool(state.enemies)
            or bool(state.bullets)
        )
        orbit_w = 4.6 if has_wall_or_threat else 1.8
        path_toll = np.minimum(dist_map.astype(np.float32), 85.0) * 0.40 + np.maximum(
            0.0, dist_map.astype(np.float32) - 85.0
        ) * 0.14
        goal_score = (
            -local_risk * 2.40
            - path_toll
            + dist_bonus
            + orbit_align * orbit_w
            + loot_bonus
            + heal_bonus
            + persist_bonus
        )

        # HARD-FORBID picking the player's own cell as the macro goal
        # (a path planner must ALWAYS route toward an actual destination away from current spot!)
        goal_score[to_cell_d < 0.085] = -1e6

        best_flat = int(np.argmax(goal_score))
        best_gy, best_gx = divmod(best_flat, gw)

        # Auto-flip orbit direction (with hysteresis cooldown) if best safe goal lies strongly opposite current orbit!
        if self._flip_cooldown > 0:
            self._flip_cooldown -= 1
        best_align = float(orbit_align[best_gy, best_gx])
        if self._flip_cooldown == 0 and best_align < -0.55 and float(local_risk[pgy, pgx]) > 4.0:
            self._orbit_sign = -self._orbit_sign
            self._flip_cooldown = 30

        goal_px_x = float(gx_grid[best_gy, best_gx])
        goal_px_y = float(gy_grid[best_gy, best_gx])
        self._prev_goal_norm = (goal_px_x / w, goal_px_y / h)

        # Classify macro intent for debug telemetry
        if float(heal_bonus[best_gy, best_gx]) >= 5.0:
            goal_kind = "heal_fruit"
        elif float(loot_bonus[best_gy, best_gx]) >= 3.2 and float(local_risk[pgy, pgx]) < 5.0:
            goal_kind = "loot_sweep"
        elif float(local_risk[pgy, pgx]) > 7.5:
            goal_kind = "escape_gap"
        else:
            goal_kind = "arena_loop"

        # ------------------------------------------------------------------
        # 4. Reconstruct Dijkstra Path & Safe Pure-Pursuit Lookahead Vector
        # ------------------------------------------------------------------
        rev_cells: list[tuple[int, int]] = []
        cx, cy = best_gx, best_gy
        steps_guard = gw * gh
        while steps_guard > 0 and (cx != pgx or cy != pgy) and cx >= 0 and cy >= 0:
            rev_cells.append((cx, cy))
            nx, ny = int(parent_x[cy, cx]), int(parent_y[cy, cx])
            cx, cy = nx, ny
            steps_guard -= 1
        rev_cells.append((pgx, pgy))
        path_cells = list(reversed(rev_cells))
        path_px: list[tuple[float, float]] = [(state.player_x, state.player_y)] + [
            (float(gx_grid[gy_i, gx_i]), float(gy_grid[gy_i, gx_i]))
            for gx_i, gy_i in path_cells[1:]
        ]

        # Safe Pure-Pursuit Lookahead: aim up to 3 cells ahead ONLY if midpoint line-of-sight
        # doesn't clip a high-risk obstacle/bullet cell; otherwise hug the immediate turn!
        max_k = min(3, len(path_px) - 1)
        look_pt = path_px[max_k] if max_k >= 1 else (goal_px_x, goal_px_y)
        for k in range(max_k, 0, -1):
            cand_x, cand_y = path_px[k]
            mid_x = 0.5 * (state.player_x + cand_x)
            mid_y = 0.5 * (state.player_y + cand_y)
            mgx = int(np.clip((mid_x - ax1) / cell_w, 0, gw - 1))
            mgy = int(np.clip((mid_y - ay1) / cell_h, 0, gh - 1))
            if k == 1 or float(cell_risk[mgy, mgx]) < 12.0:
                look_pt = (cand_x, cand_y)
                break

        ldx = look_pt[0] - state.player_x
        ldy = look_pt[1] - state.player_y
        llen = math.hypot(ldx, ldy)
        if llen > 1e-3:
            tdx, tdy = ldx / llen, ldy / llen
            conf = 1.0
        else:
            tdx, tdy, conf = 0.0, 0.0, 0.0

        return PlanResult(
            target_dx=tdx,
            target_dy=tdy,
            confidence=conf,
            goal_x=goal_px_x,
            goal_y=goal_px_y,
            goal_kind=goal_kind,
            path_px=path_px,
            orbit_sign=self._orbit_sign,
        )
