from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from brotato_bot.config import BotConfig
from brotato_bot.vision import BrotatoVision


def _make_arena_frame(w: int = 960, h: int = 540, pad: int = 56) -> np.ndarray:
    frame = np.full((h, w, 3), (64, 70, 78), dtype=np.uint8)
    # Dark outer void
    frame[:pad, :] = (14, 14, 16)
    frame[h - pad :, :] = (14, 14, 16)
    frame[:, :pad] = (14, 14, 16)
    frame[:, w - pad :] = (14, 14, 16)
    return frame


def test_detects_arena_bounds_and_all_entity_classes() -> None:
    cfg = BotConfig()
    vision = BrotatoVision(cfg)
    frame = _make_arena_frame()

    # Bullet: bright red circle
    cv2.circle(frame, (320, 260), 8, (25, 20, 245), -1)
    # Spawn cross: bright red X
    cv2.line(frame, (640 - 15, 220 - 15), (640 + 15, 220 + 15), (25, 20, 245), 4)
    cv2.line(frame, (640 - 15, 220 + 15), (640 + 15, 220 - 15), (25, 20, 245), 4)
    # Enemy: purple blob
    cv2.circle(frame, (680, 340), 20, (190, 50, 165), -1)
    # Material: bright green circle
    cv2.circle(frame, (360, 360), 6, (50, 235, 70), -1)
    # Crate: bright gold square
    cv2.rectangle(frame, (550 - 9, 390 - 9), (550 + 9, 390 + 9), (15, 205, 250), -1)
    # Fake red bar inside top-left HUD mask (must be ignored!)
    cv2.rectangle(frame, (70, 62), (160, 76), (20, 20, 240), -1)

    state = vision.analyze(frame, dt=1.0 / 30.0, player_pos_override=(480.0, 270.0))

    assert state.arena.has_left_wall and abs(state.arena.left - 56) <= 4
    assert state.arena.has_right_wall and abs(state.arena.right - (960 - 56)) <= 4
    assert state.arena.has_top_wall and abs(state.arena.top - 56) <= 4
    assert state.arena.has_bottom_wall and abs(state.arena.bottom - (540 - 56)) <= 4

    assert len(state.bullets) == 1
    assert abs(state.bullets[0].x - 320) < 5 and abs(state.bullets[0].y - 260) < 5

    assert len(state.spawns) == 1
    assert abs(state.spawns[0].x - 640) < 8 and abs(state.spawns[0].y - 220) < 8

    assert len(state.enemies) == 1
    assert abs(state.enemies[0].x - 680) < 6 and abs(state.enemies[0].y - 340) < 6

    assert len(state.materials) == 1
    assert len(state.crates) == 1


def test_tracker_estimates_bullet_velocity_across_frames() -> None:
    cfg = BotConfig()
    vision = BrotatoVision(cfg)

    dt = 1.0 / 30.0
    for i in range(4):
        frame = _make_arena_frame()
        bx = 220 + i * 12  # +360 px/s rightwards
        cv2.circle(frame, (bx, 270), 8, (25, 20, 245), -1)
        state = vision.analyze(frame, dt=dt, player_pos_override=(480.0, 270.0))

    assert len(state.bullets) == 1
    assert state.bullets[0].vx > 260.0
    assert abs(state.bullets[0].vy) < 40.0


def test_tracks_offcenter_potato_near_tinted_walls_and_ignores_death_puff() -> None:
    cfg = BotConfig()
    vision = BrotatoVision(cfg)
    w, h = 640, 360
    frame = np.full((h, w, 3), (100, 100, 100), dtype=np.uint8)

    # Dark green-tinted outer void (BGR=[21, 25, 0] -> high HSV saturation S=255!)
    frame[:50, :] = (21, 25, 0)
    frame[:, w - 24 :] = (21, 25, 0)
    # Bright white wave timer text in the middle of the top void
    cv2.putText(frame, "17", (w // 2 - 14, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)

    # Un-outlined white death cloud near center-right (must be rejected)
    cv2.circle(frame, (440, 180), 14, (245, 245, 245), -1)

    # Real potato off-center near top-right corner: bright oval with dark cartoon outline
    potato_x, potato_y = 550, 125
    cv2.ellipse(frame, (potato_x, potato_y), (11, 13), 0, 0, 360, (15, 15, 15), -1)
    cv2.ellipse(frame, (potato_x, potato_y), (8, 10), 0, 0, 360, (245, 245, 245), -1)

    for _ in range(3):
        state = vision.analyze(frame, dt=1.0 / 45.0)

    assert state.arena.has_top_wall and abs(state.arena.top - 50) <= 4
    assert state.arena.has_right_wall and abs(state.arena.right - (w - 24)) <= 4
    assert abs(state.player_x - potato_x) <= 8
    assert abs(state.player_y - potato_y) <= 8


def test_detects_pause_menu_and_suppresses_false_entities() -> None:
    cfg = BotConfig()
    vision = BrotatoVision(cfg)
    w, h = 640, 360
    # Dimmed pause-menu background with highlighted white button & colorful stat icons
    frame = np.full((h, w, 3), (24, 24, 26), dtype=np.uint8)
    cv2.rectangle(frame, (24, 90), (195, 114), (225, 225, 225), -1)  # White "继续" button
    cv2.circle(frame, (520, 140), 6, (25, 25, 245), -1)  # Red stat icon
    cv2.circle(frame, (520, 170), 6, (50, 235, 70), -1)  # Green stat icon

    state = vision.analyze(frame, dt=1.0 / 45.0)
    assert state.in_combat is False
    assert state.bullets == []
    assert state.enemies == []
    assert state.materials == []
    assert state.crates == []


def test_bullet_velocity_stays_locked_straight_under_pixel_jitter_and_camera_scroll() -> None:
    cfg = BotConfig()
    vision = BrotatoVision(cfg)
    dt = 1.0 / 45.0
    # True world velocity: flying straight east (+240 px/s, 0 px/s)
    true_vx = 240.0
    wx, wy = 180.0, 270.0
    cam_x, cam_y = 0.0, 0.0
    jitter = [0.0, 1.4, -1.2, 1.0, -1.3, 0.8, -0.9, 1.1, -0.7, 0.6]

    angles_deg: list[float] = []
    for i, j in enumerate(jitter):
        # Zig-zag player movement to scroll camera while bullet flies straight
        move_hint = (1.0, 0.0) if (i % 4 < 2) else (-1.0, 0.0)
        speed_px = cfg.steering.player_speed_norm * 540.0
        cam_x += move_hint[0] * speed_px * dt
        wx += true_vx * dt

        # Unclamped open arena (no walls) so camera scrolls with player
        frame = np.full((540, 960, 3), (98, 100, 102), dtype=np.uint8)
        sx = int(round(wx - cam_x))
        sy = int(round(wy - cam_y + j))
        cv2.circle(frame, (sx, sy), 8, (25, 20, 245), -1)

        state = vision.analyze(frame, dt=dt, move_hint=move_hint)
        assert len(state.bullets) == 1
        if i >= 3:
            b = state.bullets[0]
            angle = abs(np.degrees(np.arctan2(b.vy, b.vx)))
            angles_deg.append(float(angle))
            assert b.vx > 180.0

    # Angle must stay rock-solid straight (< 8 degrees max wobble despite +/-1.4px noise & zig-zag camera)
    assert max(angles_deg) < 8.0


def test_orbiting_purple_and_red_weapons_are_ignored_while_approaching_enemy_is_tracked() -> None:
    cfg = BotConfig()
    vision = BrotatoVision(cfg)
    dt = 1.0 / 30.0
    px, py = 480, 270

    # Simulate 6 purple/red weapons orbiting at r=48px (within 0.145 * 540 = 78px weapon ring)
    # Plus 1 real purple enemy starting OUTSIDE the ring (x=660) and walking into close range (x=535)
    for step in range(8):
        frame = _make_arena_frame()
        # 6 orbiting Tier-3 purple weapons around potato
        for k in range(6):
            ang = k * (np.pi / 3.0) + step * 0.25
            wx = int(px + np.cos(ang) * 48)
            wy = int(py + np.sin(ang) * 44)
            cv2.circle(frame, (wx, wy), 10, (190, 50, 165), -1)
        # 1 real enemy approaching from x=660 -> x=534 (enters weapon ring on final steps!)
        ex = 660 - step * 18
        cv2.circle(frame, (ex, py), 18, (190, 50, 165), -1)

        state = vision.analyze(frame, dt=dt, player_pos_override=(float(px), float(py)))
        # Must NEVER count the 6 orbiting weapons as enemies — only the 1 real enemy!
        assert len(state.enemies) == 1
        assert abs(state.enemies[0].x - ex) < 10.0


def test_auto_learned_template_tracks_colored_dressed_player_at_wall_even_when_flipped() -> None:
    cfg = BotConfig()
    vision = BrotatoVision(cfg)
    w, h = 640, 360

    def _draw_dressed_potato(frame: np.ndarray, cx: int, cy: int, flip: bool = False) -> None:
        # Dark/tan character wearing red bandana + blue goggles (NOT plain white!)
        cv2.ellipse(frame, (cx, cy), (11, 13), 0, 0, 360, (18, 18, 18), -1)
        cv2.ellipse(frame, (cx, cy), (8, 10), 0, 0, 360, (85, 115, 145), -1)
        cv2.rectangle(frame, (cx - 8, cy - 8), (cx + 8, cy - 4), (30, 35, 220), -1)  # Red bandana
        eye_x = cx - 4 if flip else cx + 4
        cv2.circle(frame, (eye_x, cy - 1), 3, (230, 170, 40), -1)  # Blue goggle

    # Phase 1: open arena (no walls) -> learns live player template at screen center
    for _ in range(3):
        f_open = np.full((h, w, 3), (100, 100, 100), dtype=np.uint8)
        _draw_dressed_potato(f_open, w // 2, h // 2, flip=False)
        vision.analyze(f_open, dt=1.0 / 45.0)

    # Phase 2: walk near bottom-left wall and face opposite direction (flipped) + giant muzzle flash beside it
    f_wall = np.full((h, w, 3), (100, 100, 100), dtype=np.uint8)
    f_wall[:, :20] = (18, 22, 0)
    f_wall[h - 14 :, :] = (18, 22, 0)
    target_x, target_y = 260, 310
    _draw_dressed_potato(f_wall, target_x, target_y, flip=True)
    cv2.circle(f_wall, (target_x - 24, target_y + 4), 12, (110, 240, 255), -1)  # Bright muzzle flash

    for _ in range(2):
        st = vision.analyze(f_wall, dt=1.0 / 45.0)

    assert st.arena.has_left_wall and st.arena.has_bottom_wall
    assert abs(st.player_x - target_x) <= 6
    assert abs(st.player_y - target_y) <= 6


def test_phase_correlate_locks_bullet_straight_under_mismatched_speed_and_zigzag() -> None:
    cfg = BotConfig()
    vision = BrotatoVision(cfg)
    dt = 1.0 / 45.0

    # Create a large textured arena floor (pebbles) so phaseCorrelate measures true camera scroll
    rng = np.random.default_rng(7)
    big_w, big_h = 1600, 1000
    floor = np.full((big_h, big_w, 3), (100, 100, 100), dtype=np.uint8)
    for _ in range(900):
        px = int(rng.integers(10, big_w - 10))
        py = int(rng.integers(10, big_h - 10))
        cv2.circle(floor, (px, py), int(rng.integers(2, 5)), (55, 58, 60), -1)

    # Bullet flies straight SE at +210 px/s X, +120 px/s Y in world coords
    true_vx, true_vy = 210.0, 120.0
    true_angle = float(np.degrees(np.arctan2(true_vy, true_vx)))
    bx, by = 520.0, 320.0
    cam_x, cam_y = 320.0, 220.0

    # Player moves 75% FASTER than config.player_speed_norm and zig-zags wildly!
    actual_speed = cfg.steering.player_speed_norm * 360.0 * 1.75
    angles: list[float] = []
    for step in range(14):
        # Zig-zag direction every 3 frames
        mv = [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)][(step // 3) % 4]
        cam_x += mv[0] * actual_speed * dt
        cam_y += mv[1] * actual_speed * dt
        bx += true_vx * dt
        by += true_vy * dt

        ix, iy = int(round(cam_x)), int(round(cam_y))
        frame = floor[iy : iy + 360, ix : ix + 640].copy()
        sx, sy = int(round(bx - ix)), int(round(by - iy))
        cv2.circle(frame, (sx, sy), 7, (25, 20, 245), -1)

        # Intentionally pass WRONG move_hint=(0,0) to prove phaseCorrelate alone recovers true scroll!
        st = vision.analyze(frame, dt=dt, move_hint=(0.0, 0.0))
        assert len(st.bullets) == 1
        if step >= 5:
            b = st.bullets[0]
            ang = float(np.degrees(np.arctan2(b.vy, b.vx)))
            angles.append(abs(ang - true_angle))

    # Bullet direction must stay razor-sharp straight (< 4 degrees error!) despite 1.75x speed zig-zag
    assert max(angles) < 4.0
