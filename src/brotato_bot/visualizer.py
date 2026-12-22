from __future__ import annotations

import math

import cv2
import numpy as np

from .models import PerceptionState, SteeringDecision


def render_standby_frame(
    *,
    active: bool,
    mode: str,
    width: int = 640,
    height: int = 360,
    message: str = "Brotato is not focused. Vision & controls suspended.",
) -> np.ndarray:
    """Clean dark standby card shown in Live Debug when user is in another app (e.g. Douyin/browser)."""
    vis = np.full((height, width, 3), (20, 16, 13), dtype=np.uint8)
    status = "STANDBY - Wait Focus" if active else "PAUSED (Press F8)"
    color = (248, 189, 56) if active else (160, 175, 195)
    cv2.putText(
        vis,
        f"[{status}]  Mode: {mode.upper()}",
        (24, height // 2 - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        vis,
        message,
        (24, height // 2 + 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (195, 205, 215),
        1,
        cv2.LINE_AA,
    )
    return vis


def render_debug_overlay(
    frame_bgr: np.ndarray,
    state: PerceptionState,
    decision: SteeringDecision,
    *,
    active: bool,
    mode: str,
    fps: float,
    focused: bool = True,
) -> np.ndarray:
    """Draw detected threats, predicted trajectories, 8-way steering radar, and status HUD."""
    vis = frame_bgr.copy()
    h, w = vis.shape[:2]

    # Non-combat screen (Pause / Shop / Level-Up / Main Menu): clean auto-paused banner only
    if not state.in_combat:
        banner_h = 68
        overlay = vis.copy()
        cv2.rectangle(overlay, (0, 0), (w, banner_h), (18, 18, 22), -1)
        cv2.addWeighted(overlay, 0.78, vis, 0.22, 0, vis)
        char_tag = f"  Char: {state.character_id}" if state.character_id else ""
        line1 = f"[MENU / PAUSE - Auto-Paused]  Mode: {mode.upper()}{char_tag}  FPS: {fps:4.1f}"
        line2 = "Controls released. Scanning inventory ('Items') for character icon..."
        cv2.putText(vis, line1, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (0, 190, 255), 2, cv2.LINE_AA)
        cv2.putText(vis, line2, (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (215, 215, 220), 1, cv2.LINE_AA)
        return vis

    # 1. Playable arena bounds
    ar = state.arena
    if ar.has_left_wall or ar.has_right_wall or ar.has_top_wall or ar.has_bottom_wall:
        cv2.rectangle(
            vis,
            (int(ar.left), int(ar.top)),
            (int(ar.right), int(ar.bottom)),
            (200, 180, 60),
            2,
        )

    # 2. Spawn crosses (orange-red diamond)
    for sp in state.spawns:
        cx, cy, r = int(sp.x), int(sp.y), max(8, int(sp.radius))
        cv2.drawMarker(vis, (cx, cy), (0, 120, 255), cv2.MARKER_TILTED_CROSS, r * 2, 2)

    # 3. Enemies color-coded by tactical archetype (chaser / charger / ranged / heavy)
    _ENEMY_STYLE = {
        "chaser": ((255, 60, 220), 2, ""),
        "charger": ((0, 120, 255), 2, "CHG"),
        "ranged": ((255, 210, 40), 2, "RNG"),
        "heavy": ((220, 40, 160), 3, "HVY"),
    }
    for en in state.enemies:
        cx, cy, r = int(en.x), int(en.y), max(8, int(en.radius))
        col, thick, tag = _ENEMY_STYLE.get(en.subtype, ((255, 60, 220), 2, ""))
        cv2.circle(vis, (cx, cy), r, col, thick)
        if tag:
            cv2.putText(vis, tag, (cx - 12, max(12, cy - r - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.36, col, 1, cv2.LINE_AA)
        if en.age >= 3 and math.hypot(en.vx, en.vy) > 20.0:
            ex = int(cx + en.vx * 0.25)
            ey = int(cy + en.vy * 0.25)
            cv2.arrowedLine(vis, (cx, cy), (ex, ey), col, 1, tipLength=0.3)

    # 4. Enemy bullets (bright red circles + straight-line predicted trajectory)
    for bl in state.bullets:
        cx, cy, r = int(bl.x), int(bl.y), max(5, int(bl.radius))
        cv2.circle(vis, (cx, cy), r + 2, (0, 30, 255), 2)
        if bl.age >= 3 and math.hypot(bl.vx, bl.vy) > 35.0:
            bx = int(cx + bl.vx * 0.35)
            by = int(cy + bl.vy * 0.35)
            cv2.arrowedLine(vis, (cx, cy), (bx, by), (0, 80, 255), 2, tipLength=0.25)

    # 5. Materials (green) & Crates (gold)
    for mt in state.materials:
        cv2.circle(vis, (int(mt.x), int(mt.y)), max(4, int(mt.radius)), (60, 255, 90), 1)
    for cr in state.crates:
        cv2.circle(vis, (int(cr.x), int(cr.y)), max(7, int(cr.radius)), (0, 225, 255), 2)

    # 5.5. Planned Dijkstra global path polyline + tactical destination target
    if len(decision.planned_path) >= 2:
        pts = np.array(
            [[int(round(px_i)), int(round(py_i))] for px_i, py_i in decision.planned_path],
            dtype=np.int32,
        )
        # Soft cyan outer glow + crisp inner route line
        path_layer = vis.copy()
        cv2.polylines(path_layer, [pts], False, (255, 220, 40), 5, cv2.LINE_AA)
        cv2.addWeighted(path_layer, 0.35, vis, 0.65, 0, vis)
        cv2.polylines(vis, [pts], False, (255, 245, 110), 2, cv2.LINE_AA)
        # Subtle waypoint ticks along the path
        for pt in pts[1:-1:2]:
            cv2.circle(vis, (int(pt[0]), int(pt[1])), 3, (255, 235, 80), -1, cv2.LINE_AA)
        # Destination goal ring + cross
        gx, gy = int(pts[-1][0]), int(pts[-1][1])
        cv2.circle(vis, (gx, gy), 9, (255, 235, 60), 2, cv2.LINE_AA)
        cv2.drawMarker(vis, (gx, gy), (255, 255, 180), cv2.MARKER_CROSS, 12, 1, cv2.LINE_AA)

    # 6. Player marker & 8-way steering radar
    px, py = int(state.player_x), int(state.player_y)
    cv2.circle(vis, (px, py), max(10, int(h * 0.025)), (255, 255, 255), 2)

    radar_max_len = max(32.0, h * 0.11)
    for ds in decision.direction_scores:
        if ds.name == "IDLE":
            continue
        is_chosen = ds.name == decision.direction_name
        # Danger rays in red, safe rays in green/cyan
        length = radar_max_len * (0.95 if is_chosen else max(0.22, min(0.85, 0.55 + ds.total_score * 0.12)))
        tx = int(px + ds.dx * length)
        ty = int(py + ds.dy * length)
        if is_chosen:
            cv2.arrowedLine(vis, (px, py), (tx, ty), (0, 255, 255), 3, tipLength=0.28)
        else:
            color = (40, 220, 90) if ds.danger < 1.2 else (40, 80, 240)
            cv2.line(vis, (px, py), (tx, ty), color, 1)

    # 7. Compact status banner
    banner_h = 68
    overlay = vis.copy()
    cv2.rectangle(overlay, (0, 0), (w, banner_h), (18, 18, 22), -1)
    cv2.addWeighted(overlay, 0.72, vis, 0.28, 0, vis)

    status_txt = "ACTIVE" if active else "PAUSED (Press F8)"
    if active and not focused:
        status_txt = "WAIT FOCUS (Alt-Tab to Brotato)"
    status_color = (70, 255, 110) if (active and focused) else (0, 200, 255)
    keys_txt = "+".join(k.upper() for k in decision.keys) if decision.keys else "NONE"

    hp_txt = f"  HP:{int(round(state.hp_ratio * 100)):3d}%" if state.hp_ratio is not None else ""
    if state.hp_ratio is not None and state.hp_ratio < 0.38:
        hp_txt += "!"
    char_txt = f"  [{state.character_id}]" if state.character_id else ""

    line1 = f"[{status_txt}]{char_txt}{hp_txt}  FPS:{fps:4.1f}  Keys:{keys_txt} ({decision.direction_name})"
    line2 = (
        f"Danger: {decision.current_danger:4.2f} ({decision.reason})  |  "
        f"Bullets:{len(state.bullets)}  Enemies:{len(state.enemies)}  "
        f"Spawns:{len(state.spawns)}  Loot:{len(state.materials) + len(state.crates)}"
    )
    cv2.putText(vis, line1, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, status_color, 2, cv2.LINE_AA)
    cv2.putText(vis, line2, (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (225, 225, 230), 1, cv2.LINE_AA)

    return vis
