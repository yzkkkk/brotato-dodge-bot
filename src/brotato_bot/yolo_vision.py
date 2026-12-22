from __future__ import annotations

import math
import time
from pathlib import Path

import cv2
import numpy as np

from .config import BotConfig
from .hud_reader import read_hp_ratio
from .models import ArenaBounds, Entity, EntityKind, PerceptionState
from .vision import BrotatoVision


class YOLOBrotatoVision(BrotatoVision):
    """GPU-accelerated 9-class YOLO11s perception backend for Brotato.

    Detects player, 4 tactical enemy archetypes (chaser, charger, ranged, heavy),
    enemy bullets, spawn crosses, materials, and crates/fruits, while fusing
    cross-class enemy suppression, floor optical-flow camera tracking, and
    long-baseline straight-line bullet regression.
    """

    def __init__(
        self,
        cfg: BotConfig,
        model_path: str | Path,
        *,
        conf: float = 0.30,
        imgsz: int = 800,
    ) -> None:
        super().__init__(cfg)
        import torch
        from ultralytics import YOLO

        self.model_path = Path(model_path)
        self.conf = conf
        self.imgsz = imgsz
        self.device: str | int = 0 if torch.cuda.is_available() else "cpu"
        self.model = YOLO(str(self.model_path))

        # Dynamically map model class names (supports both 9-class archetype and legacy 6-class models)
        raw_names = getattr(self.model, "names", {}) or {}
        self._id_to_name: dict[int, str] = {int(k): str(v).lower() for k, v in raw_names.items()}

        # Warmup CUDA kernels so the first gameplay frame has zero stutter
        dummy = np.zeros((450, 800, 3), dtype=np.uint8)
        self.model.predict(
            dummy,
            imgsz=self.imgsz,
            conf=self.conf,
            device=self.device,
            verbose=False,
        )

    def analyze(
        self,
        frame_bgr: np.ndarray,
        dt: float | None = None,
        move_hint: tuple[float, float] = (0.0, 0.0),
        player_pos_override: tuple[float, float] | None = None,
    ) -> PerceptionState:
        now = time.perf_counter()
        if dt is None:
            dt = (
                1.0 / max(self.cfg.window.target_fps, 1)
                if self._last_time is None
                else max(now - self._last_time, 1e-3)
            )
        self._last_time = now

        h, w = frame_bgr.shape[:2]
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

        # 0. Gate out Pause / Shop / Level-Up / Main Menu / non-game screens immediately
        if player_pos_override is None and not self._detect_in_combat(hsv, w, h):
            self.tracker.reset()
            self._prev_floor_gray = None
            return PerceptionState(
                frame_width=w,
                frame_height=h,
                player_x=w * 0.5,
                player_y=h * 0.5,
                arena=ArenaBounds(0.0, 0.0, float(w), float(h)),
                timestamp=now,
                in_combat=False,
                hp_ratio=self._hp_ratio,
                character_id=self.character_id,
            )

        # 1. Detect arena wall bounds
        arena = self._detect_arena_bounds(hsv, w, h)

        # 2. Run YOLO11s inference on RTX GPU
        preds = self.model.predict(
            frame_bgr,
            imgsz=self.imgsz,
            conf=min(self.conf, 0.20),
            iou=0.50,
            device=self.device,
            verbose=False,
        )

        raw_players: list[tuple[float, float, float, float]] = []  # (eff_score, raw_score, cx, cy)
        enemy_boxes: list[tuple[float, float, float, float]] = []  # (cx, cy, radius, conf)
        bullets: list[Entity] = []
        spawns: list[Entity] = []
        enemies: list[Entity] = []
        materials: list[Entity] = []
        crates: list[Entity] = []

        clamped_x = arena.has_left_wall or arena.has_right_wall
        clamped_y = arena.has_top_wall or arena.has_bottom_wall

        if preds and preds[0].boxes is not None and len(preds[0].boxes) > 0:
            boxes = preds[0].boxes
            xyxy = boxes.xyxy.cpu().numpy()
            cls_ids = boxes.cls.cpu().numpy().astype(int)
            confs = boxes.conf.cpu().numpy()

            for (x1, y1, x2, y2), cid, score in zip(xyxy, cls_ids, confs):
                cname = self._id_to_name.get(int(cid), "")
                cx = float((x1 + x2) * 0.5)
                cy = float((y1 + y2) * 0.5)
                bw = max(float(x2 - x1), 2.0)
                bh = max(float(y2 - y1), 2.0)
                area = bw * bh
                radius = 0.25 * (bw + bh)
                fscore = float(score)

                if cx < arena.left or cx > arena.right or cy < arena.top or cy > arena.bottom:
                    continue
                if cname != "player" and self._in_hud_mask(cx, cy, w, h):
                    continue

                if cname == "player":
                    # Ignore the tiny top-left HUD coin/material-bag icons (x < 6%W, y < 33%H)
                    if cx < w * 0.06 and cy < h * 0.33 and fscore < 0.82:
                        continue
                    if fscore >= 0.20:
                        px1, py1 = max(0, int(x1) - 4), max(0, int(y1) - 4)
                        px2, py2 = min(w, int(x2) + 4), min(h, int(y2) + 4)
                        dark_ratio = (
                            float((hsv[py1:py2, px1:px2, 2] <= 65).mean())
                            if (px2 > px1 and py2 > py1)
                            else 0.0
                        )
                        if dark_ratio < 0.18 and fscore < 0.65:
                            continue
                        eff_score = fscore + min(dark_ratio, 0.45) * 0.40
                        raw_players.append((eff_score, fscore, cx, cy))
                elif cname.startswith("enemy"):
                    if fscore >= 0.34:
                        subtype = "chaser"
                        if "charger" in cname:
                            subtype = "charger"
                        elif "ranged" in cname:
                            subtype = "ranged"
                        elif "heavy" in cname:
                            subtype = "heavy"
                        enemies.append(Entity(EntityKind.ENEMY, cx, cy, radius, area, subtype=subtype))
                        enemy_boxes.append((cx, cy, radius, fscore))
                elif cname == "bullet":
                    if fscore >= 0.30:
                        bullets.append(Entity(EntityKind.BULLET, cx, cy, radius, area))
                elif cname == "spawn":
                    if fscore >= 0.34:
                        spawns.append(Entity(EntityKind.SPAWN, cx, cy, radius, area))
                elif cname == "material":
                    if fscore >= 0.30:
                        materials.append(Entity(EntityKind.MATERIAL, cx, cy, radius, area))
                elif cname == "crate":
                    if fscore >= 0.34:
                        crates.append(Entity(EntityKind.CRATE, cx, cy, radius, area))

        # Cross-class suppression: a detected enemy with stronger confidence can NEVER be mistaken for player!
        def _overlaps_strong_enemy(x: float, y: float, p_conf: float) -> bool:
            for ex, ey, er, econf in enemy_boxes:
                if math.hypot(x - ex, y - ey) < max(er * 1.15, 16.0) and econf >= p_conf * 0.90:
                    return True
            return False

        player_candidates = [
            cand for cand in raw_players if not _overlaps_strong_enemy(cand[2], cand[3], cand[1])
        ]

        # 3. Resolve exact player position (YOLO direct lock -> live template fallback -> dead-reckoning)
        pad = max(12.0, h * 0.025)
        speed_px = self.cfg.steering.player_speed_norm * h

        if not clamped_x and not clamped_y:
            self._update_player_template(frame_bgr, hsv, w, h)

        if player_pos_override is not None:
            px, py = player_pos_override
        else:
            pred_x = (w * 0.5) if self._player_x is None else self._player_x
            pred_y = (h * 0.5) if self._player_y is None else self._player_y
            if not clamped_x:
                pred_x = pred_x * 0.5 + (w * 0.5) * 0.5
            else:
                pred_x += move_hint[0] * speed_px * dt
            if not clamped_y:
                pred_y = pred_y * 0.5 + (h * 0.5) * 0.5
            else:
                pred_y += move_hint[1] * speed_px * dt

            if player_candidates:
                diag = max(math.hypot(w, h), 1.0)
                best_p = max(
                    player_candidates,
                    key=lambda c: c[0] - 0.10 * (math.hypot(c[2] - pred_x, c[3] - pred_y) / diag),
                )
                _eff, raw_score, dx, dy = best_p
                jump = math.hypot(dx - pred_x, dy - pred_y)
                alpha = 1.0 if (jump > h * 0.08 or raw_score >= 0.42) else 0.80
                px = pred_x * (1.0 - alpha) + dx * alpha
                py = pred_y * (1.0 - alpha) + dy * alpha

                # Off-center player proves camera is clamped against that wall even on 1-2px fence edges
                if raw_score >= 0.28:
                    if py > h * 0.57 and not arena.has_bottom_wall:
                        arena.has_bottom_wall = True
                        arena.bottom = min(arena.bottom, h - 4.0)
                    elif py < h * 0.43 and not arena.has_top_wall:
                        arena.has_top_wall = True
                        arena.top = max(arena.top, 4.0)
                    if px < w * 0.43 and not arena.has_left_wall:
                        arena.has_left_wall = True
                        arena.left = max(arena.left, 4.0)
                    elif px > w * 0.57 and not arena.has_right_wall:
                        arena.has_right_wall = True
                        arena.right = min(arena.right, w - 4.0)
            elif clamped_x or clamped_y:
                # Fallback ONLY if it does NOT overlap any detected enemy (never lock onto baby aliens!)
                fb = self._detect_player_visual(frame_bgr, hsv, w, h, arena, pred_x, pred_y)
                if fb is not None and not _overlaps_strong_enemy(fb[0], fb[1], 0.35):
                    dx, dy = fb
                    jump = math.hypot(dx - pred_x, dy - pred_y)
                    alpha = 1.0 if jump > h * 0.12 else 0.72
                    px = pred_x * (1.0 - alpha) + dx * alpha if clamped_x else (w * 0.5)
                    py = pred_y * (1.0 - alpha) + dy * alpha if clamped_y else (h * 0.5)
                else:
                    px, py = pred_x, pred_y
            else:
                px, py = pred_x, pred_y

            px = float(np.clip(px, arena.left + pad, max(arena.left + pad, arena.right - pad)))
            py = float(np.clip(py, arena.top + pad, max(arena.top + pad, arena.bottom - pad)))

        self._player_x, self._player_y = px, py

        # 4. Exact floor optical-flow camera scroll + long-baseline world-frame OLS velocity tracking
        cam_shift = self._measure_camera_scroll(
            frame_bgr, w, h, arena, dt, move_hint, allow_scroll=(player_pos_override is None)
        )

        self.tracker.advance_frame(dt, cam_shift)
        tracked_bullets = self.tracker.update(
            EntityKind.BULLET,
            bullets,
            dt,
            camera_shift=cam_shift,
            spawn_exclude_center=(px, py),
            spawn_exclude_radius=h * 0.055,
            frame_already_advanced=True,
        )
        tracked_enemies = self.tracker.update(
            EntityKind.ENEMY,
            enemies,
            dt,
            camera_shift=cam_shift,
            spawn_exclude_center=(px, py),
            spawn_exclude_radius=h * 0.065,
            frame_already_advanced=True,
        )

        hp_now = read_hp_ratio(frame_bgr, hsv)
        if hp_now is not None:
            if self._hp_ratio is None or hp_now < self._hp_ratio:
                self._hp_ratio = hp_now
            else:
                self._hp_ratio = self._hp_ratio * 0.7 + hp_now * 0.3

        return PerceptionState(
            frame_width=w,
            frame_height=h,
            player_x=px,
            player_y=py,
            arena=arena,
            bullets=tracked_bullets,
            spawns=spawns,
            enemies=tracked_enemies,
            materials=materials,
            crates=crates,
            timestamp=now,
            in_combat=True,
            hp_ratio=self._hp_ratio,
            character_id=self.character_id,
        )

    def _in_hud_mask(self, cx: float, cy: float, w: int, h: int) -> bool:
        nx = cx / max(float(w), 1.0)
        ny = cy / max(float(h), 1.0)
        for box in self.cfg.hud_masks:
            if len(box) == 4 and box[0] <= nx <= box[2] and box[1] <= ny <= box[3]:
                return True
        return False
