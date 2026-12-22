from __future__ import annotations

import math
import time

import cv2
import numpy as np

from .config import BotConfig
from .hud_reader import read_hp_ratio
from .models import ArenaBounds, Entity, EntityKind, PerceptionState
from .tracker import EntityTracker


class BrotatoVision:
    """OpenCV-based perception pipeline for Brotato."""

    REF_AREA = 960.0 * 540.0

    def __init__(self, cfg: BotConfig) -> None:
        self.cfg = cfg
        self.tracker = EntityTracker(cfg.tracker)
        self._kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._kernel_med = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._kernel_bridge = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        self._last_time: float | None = None
        self._player_x: float | None = None
        self._player_y: float | None = None
        self._player_template: np.ndarray | None = None
        self._player_template_shape: tuple[int, int] | None = None
        self._prev_floor_gray: np.ndarray | None = None
        self._hann_win: np.ndarray | None = None
        self._hp_ratio: float | None = None
        self.character_id: str | None = None

    def reset(self) -> None:
        self.tracker.reset()
        self._last_time = None
        self._player_x = None
        self._player_y = None
        self._prev_floor_gray = None
        # Keep learned _player_template, _hp_ratio, and character_id across brief focus/pause resets

    def analyze(
        self,
        frame_bgr: np.ndarray,
        dt: float | None = None,
        move_hint: tuple[float, float] = (0.0, 0.0),
        player_pos_override: tuple[float, float] | None = None,
    ) -> PerceptionState:
        now = time.perf_counter()
        if dt is None:
            dt = 1.0 / max(self.cfg.window.target_fps, 1) if self._last_time is None else max(now - self._last_time, 1e-3)
        self._last_time = now

        h, w = frame_bgr.shape[:2]
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

        # 0. Gate out Pause / Shop / Level-Up / Main Menu screens before running perception
        if player_pos_override is None and not self._detect_in_combat(hsv, w, h):
            self.tracker.reset()
            return PerceptionState(
                frame_width=w,
                frame_height=h,
                player_x=w * 0.5,
                player_y=h * 0.5,
                arena=ArenaBounds(0.0, 0.0, float(w), float(h)),
                timestamp=now,
                in_combat=False,
            )

        # 1. Detect arena walls (dark void outside playable floor)
        arena = self._detect_arena_bounds(hsv, w, h)

        # 2. Estimate player position (visually tracks potato when camera clamps at walls)
        if player_pos_override is not None:
            px, py = player_pos_override
        else:
            px, py = self._estimate_player_position(frame_bgr, hsv, w, h, arena, dt, move_hint)
        self._player_x, self._player_y = px, py

        # 3. Build valid-region mask (exclude HUD boxes, outer void, and player body)
        valid_mask = self._build_valid_mask(w, h, arena, px, py)

        # Area scale factor relative to 960x540 reference
        area_scale = max((w * h) / self.REF_AREA, 0.15)
        vcfg = self.cfg.vision

        # 4. Red entities -> classify into enemy bullets (circular) vs spawn crosses (low solidity)
        red_mask_1 = cv2.inRange(
            hsv,
            np.array(vcfg.red_lower_1, dtype=np.uint8),
            np.array(vcfg.red_upper_1, dtype=np.uint8),
        )
        red_mask_2 = cv2.inRange(
            hsv,
            np.array(vcfg.red_lower_2, dtype=np.uint8),
            np.array(vcfg.red_upper_2, dtype=np.uint8),
        )
        red_mask = cv2.bitwise_or(red_mask_1, red_mask_2)
        red_mask = cv2.bitwise_and(red_mask, valid_mask)
        red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, self._kernel_small)

        bullets, spawns = self._extract_red_entities(red_mask, hsv[:, :, 2], area_scale)

        # 5. Purple/lavender/magenta enemies (high-precision chromatic + shape filters)
        enemy_mask = cv2.inRange(
            hsv,
            np.array(vcfg.enemy_lower, dtype=np.uint8),
            np.array(vcfg.enemy_upper, dtype=np.uint8),
        )
        enemy_mask = cv2.bitwise_and(enemy_mask, valid_mask)
        enemy_mask = cv2.bitwise_and(enemy_mask, cv2.bitwise_not(red_mask))
        enemy_mask = cv2.morphologyEx(enemy_mask, cv2.MORPH_OPEN, self._kernel_small)
        enemy_mask = cv2.morphologyEx(enemy_mask, cv2.MORPH_CLOSE, self._kernel_med)
        enemies = self._extract_simple_entities(
            enemy_mask,
            EntityKind.ENEMY,
            vcfg.enemy_min_area * area_scale,
            vcfg.enemy_max_area * area_scale,
            min_aspect=0.40,
            max_aspect=2.50,
            min_solidity=0.45,
        )

        # 6. Neon green materials
        mat_mask = cv2.inRange(
            hsv,
            np.array(vcfg.material_lower, dtype=np.uint8),
            np.array(vcfg.material_upper, dtype=np.uint8),
        )
        mat_mask = cv2.bitwise_and(mat_mask, valid_mask)
        mat_mask = cv2.morphologyEx(mat_mask, cv2.MORPH_OPEN, self._kernel_small)
        materials = self._extract_simple_entities(
            mat_mask,
            EntityKind.MATERIAL,
            vcfg.material_min_area * area_scale,
            vcfg.material_max_area * area_scale,
            min_aspect=0.45,
            max_aspect=2.20,
            min_solidity=0.52,
        )

        # 7. Gold/orange crates & consumables
        crate_mask = cv2.inRange(
            hsv,
            np.array(vcfg.crate_lower, dtype=np.uint8),
            np.array(vcfg.crate_upper, dtype=np.uint8),
        )
        crate_mask = cv2.bitwise_and(crate_mask, valid_mask)
        crate_mask = cv2.morphologyEx(crate_mask, cv2.MORPH_OPEN, self._kernel_small)
        crate_mask = cv2.morphologyEx(crate_mask, cv2.MORPH_CLOSE, self._kernel_small)
        crates = self._extract_simple_entities(
            crate_mask,
            EntityKind.CRATE,
            vcfg.crate_min_area * area_scale,
            vcfg.crate_max_area * area_scale,
            min_aspect=0.50,
            max_aspect=2.00,
            min_solidity=0.55,
        )

        # 8. World-frame OLS velocity tracking + weapon-ring birth guard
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
            spawn_exclude_radius=h * 0.085,
            frame_already_advanced=True,
        )
        tracked_enemies = self.tracker.update(
            EntityKind.ENEMY,
            enemies,
            dt,
            camera_shift=cam_shift,
            spawn_exclude_center=(px, py),
            spawn_exclude_radius=h * 0.145,
            frame_already_advanced=True,
        )

        hp_now = read_hp_ratio(frame_bgr, hsv)
        if hp_now is not None:
            if self._hp_ratio is None or hp_now < self._hp_ratio:
                # React immediately to taking damage!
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

    @staticmethod
    def _detect_in_combat(hsv: np.ndarray, w: int, h: int) -> bool:
        """Distinguish active Brotato combat waves from Pause / Shop / Menu / non-game apps (e.g. Douyin)."""
        v = hsv[:, :, 2]
        s = hsv[:, :, 1]

        # 1. Dimmed overlay or dark UI screen (Pause menu, Shop, Main menu, Level-up, Game over)
        v_mid = v[int(h * 0.18) : int(h * 0.86), int(w * 0.14) : int(w * 0.86)]
        s_mid = s[int(h * 0.18) : int(h * 0.86), int(w * 0.14) : int(w * 0.86)]
        if v_mid.size == 0:
            return False
        dark_ratio = float((v_mid < 52).mean())
        p75_v = float(np.percentile(v_mid, 75))
        if dark_ratio > 0.60 or p75_v < 58.0:
            return False

        # 1b. Brotato arena floor signature: substantial muted/low-saturation mid-tone floor
        # Real Brotato combat is ~85-97%; Douyin/videos/webpages are ~3-10%
        floor_like = float(((v_mid >= 55) & (v_mid <= 150) & (s_mid <= 58)).mean())
        if floor_like < 0.25:
            return False

        # 2. Right-side dark stats panel ('属性') combined with darkened arena
        right_v = v[int(h * 0.16) : int(h * 0.86), int(w * 0.76) : int(w * 0.97)]
        if right_v.size > 0 and float((right_v < 38).mean()) > 0.78 and float(np.median(v_mid)) < 68.0:
            return False

        # 3. Wide solid bright-white highlighted menu button (e.g. '继续' / '开始' / '前往下一波')
        bright_ui = ((v >= 190) & (s <= 25)).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(bright_ui, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_btn_w = w * 0.16
        min_btn_h = h * 0.032
        max_btn_h = h * 0.14
        for cnt in cnts:
            x, y, bw, bh = cv2.boundingRect(cnt)
            if bw >= min_btn_w and min_btn_h <= bh <= max_btn_h:
                area = cv2.contourArea(cnt)
                if area / max(float(bw * bh), 1.0) >= 0.72:
                    return False

        return True

    def _detect_arena_bounds(self, hsv: np.ndarray, w: int, h: int) -> ArenaBounds:
        vcfg = self.cfg.vision
        # Dark void outside the arena fence has very low V (<= ~40) regardless of HSV saturation,
        # because near-black tinted pixels (e.g. BGR=[21, 25, 0]) have mathematically high S (~255).
        void_mask = hsv[:, :, 2] <= vcfg.void_max_v

        # Sample HUD-free bands along each axis:
        # - Top skips top-left HP/coin HUD (0..0.24) and top-center wave timer (0.40..0.60)
        # - Left skips top-left HUD (0..0.28)
        top_band_l = void_mask[:, int(w * 0.24) : int(w * 0.39)]
        top_band_r = void_mask[:, int(w * 0.61) : int(w * 0.84)]
        top_cols = np.concatenate([top_band_l, top_band_r], axis=1)
        row_void_top = top_cols.mean(axis=1)
        row_void_bottom = void_mask[:, int(w * 0.20) : int(w * 0.80)].mean(axis=1)

        col_void_left = void_mask[int(h * 0.28) : int(h * 0.85), :].mean(axis=0)
        col_void_right = void_mask[int(h * 0.15) : int(h * 0.85), :].mean(axis=0)

        void_thresh = 0.55
        min_wall_px = max(3, int(min(w, h) * 0.008))
        max_scan_x = int(w * 0.44)
        max_scan_y = int(h * 0.44)

        def _scan_depth(ratios: np.ndarray, max_scan: int, reverse: bool = False) -> int:
            n = len(ratios)
            depth = 0
            # Tolerate up to 2 thin border pixels (e.g. window chrome edge) before void starts
            skipped_border = 0
            while depth < max_scan:
                idx = (n - 1 - depth) if reverse else depth
                if ratios[idx] >= void_thresh:
                    depth += 1
                elif depth < 3 and skipped_border < 2:
                    skipped_border += 1
                    depth += 1
                else:
                    break
            return depth if (depth - skipped_border) >= min_wall_px else 0

        left = _scan_depth(col_void_left, max_scan_x, reverse=False)
        has_left = left >= min_wall_px

        right_depth = _scan_depth(col_void_right, max_scan_x, reverse=True)
        has_right = right_depth >= min_wall_px
        right = (w - right_depth) if has_right else w

        top = _scan_depth(row_void_top, max_scan_y, reverse=False)
        has_top = top >= min_wall_px

        bottom_depth = _scan_depth(row_void_bottom, max_scan_y, reverse=True)
        has_bottom = bottom_depth >= min_wall_px
        bottom = (h - bottom_depth) if has_bottom else h

        return ArenaBounds(
            left=float(left if has_left else 0),
            top=float(top if has_top else 0),
            right=float(right),
            bottom=float(bottom),
            has_left_wall=has_left,
            has_top_wall=has_top,
            has_right_wall=has_right,
            has_bottom_wall=has_bottom,
        )

    def _measure_camera_scroll(
        self,
        frame_bgr: np.ndarray,
        w: int,
        h: int,
        arena: ArenaBounds,
        dt: float,
        move_hint: tuple[float, float],
        *,
        allow_scroll: bool = True,
    ) -> tuple[float, float]:
        """Measure sub-pixel arena camera scroll directly from stationary floor pebbles via phaseCorrelate.

        Eliminates bullet trajectory wobble caused by unknown player Speed stats, acceleration, or wall bumps.
        """
        if not allow_scroll:
            self._prev_floor_gray = None
            return 0.0, 0.0

        # Crop central 56% of frame (away from top HUD and side walls)
        x1, x2 = int(w * 0.22), int(w * 0.78)
        y1, y2 = int(h * 0.22), int(h * 0.78)
        roi = frame_bgr[y1:y2, x1:x2]
        if roi.shape[0] < 32 or roi.shape[1] < 32:
            return 0.0, 0.0

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
        prev = self._prev_floor_gray
        self._prev_floor_gray = gray

        clamped_x = arena.has_left_wall or arena.has_right_wall
        clamped_y = arena.has_top_wall or arena.has_bottom_wall
        speed_px = self.cfg.steering.player_speed_norm * h
        fallback_dx = 0.0 if clamped_x else (move_hint[0] * speed_px * dt)
        fallback_dy = 0.0 if clamped_y else (move_hint[1] * speed_px * dt)

        if prev is None or prev.shape != gray.shape:
            return fallback_dx, fallback_dy

        # Check if frame actually has floor texture (uniform synthetic test frames have ~0 std -> use fallback)
        if float(gray.std()) < 3.5:
            return fallback_dx, fallback_dy

        if self._hann_win is None or self._hann_win.shape != gray.shape:
            self._hann_win = cv2.createHanningWindow((gray.shape[1], gray.shape[0]), cv2.CV_32F)

        (shift_x, shift_y), response = cv2.phaseCorrelate(prev, gray, self._hann_win)
        # phaseCorrelate returns (dx, dy) of image motion; camera motion is the exact opposite (-dx, -dy)
        cam_dx = float(-shift_x)
        cam_dy = float(-shift_y)
        max_step = max(24.0, h * 0.08)

        if response >= 0.14 and math.hypot(cam_dx, cam_dy) <= max_step:
            # Zero out tiny sub-pixel jitter when stationary
            if abs(cam_dx) < 0.20:
                cam_dx = 0.0
            if abs(cam_dy) < 0.20:
                cam_dy = 0.0
            return cam_dx, cam_dy

        return fallback_dx, fallback_dy

    def _update_player_template(self, frame_bgr: np.ndarray, hsv: np.ndarray, w: int, h: int) -> None:
        """Auto-learn the exact player sprite + inner weapon collar while centered in open arena."""
        tpl_r = max(14, int(round(h * 0.054)))
        cx, cy = w // 2, h // 2
        if cx - tpl_r < 0 or cy - tpl_r < 0 or cx + tpl_r >= w or cy + tpl_r >= h:
            return
        patch_bgr = frame_bgr[cy - tpl_r : cy + tpl_r + 1, cx - tpl_r : cx + tpl_r + 1]
        patch_hsv = hsv[cy - tpl_r : cy + tpl_r + 1, cx - tpl_r : cx + tpl_r + 1]

        # Skip updating template if a bright muzzle flash or purple enemy is overlapping center
        if float((patch_hsv[:, :, 2] >= 245).mean()) > 0.45:
            return
        if float(patch_bgr.std()) < 14.0:
            # Blank synthetic floor without drawn player sprite (e.g. unit test frames)
            return

        if self._player_template is None or self._player_template_shape != (w, h):
            self._player_template = patch_bgr.astype(np.float32)
            self._player_template_shape = (w, h)
        else:
            # Slow EMA absorbs new shop cosmetics & suppresses transient weapon swing frames
            cv2.accumulateWeighted(patch_bgr.astype(np.float32), self._player_template, 0.08)

    def _match_player_template(
        self,
        frame_bgr: np.ndarray,
        rx1: int,
        ry1: int,
        rx2: int,
        ry2: int,
        pred_x: float,
        pred_y: float,
        w: int,
        h: int,
    ) -> tuple[float, float, float] | None:
        """Flip-invariant template match for the auto-learned player sprite inside clamped ROI."""
        if self._player_template is None or self._player_template_shape != (w, h):
            return None
        tpl = np.clip(self._player_template, 0, 255).astype(np.uint8)
        th, tw = tpl.shape[:2]
        roi = frame_bgr[ry1:ry2, rx1:rx2]
        if roi.shape[0] <= th + 2 or roi.shape[1] <= tw + 2:
            return None

        best_val = -1.0
        best_pos: tuple[float, float] | None = None
        diag = max(math.hypot(w, h), 1.0)

        for candidate_tpl in (tpl, cv2.flip(tpl, 1)):
            res = cv2.matchTemplate(roi, candidate_tpl, cv2.TM_CCOEFF_NORMED)
            _min_v, max_v, _min_l, max_l = cv2.minMaxLoc(res)
            if max_v > best_val:
                cx = float(rx1 + max_l[0] + tw * 0.5)
                cy = float(ry1 + max_l[1] + th * 0.5)
                # Slight proximity tie-breaker only for very close scores
                if max_v >= 0.52:
                    best_val = float(max_v)
                    best_pos = (cx, cy)

        if best_pos is None:
            return None
        return best_pos[0], best_pos[1], best_val

    def _detect_player_visual(
        self,
        frame_bgr: np.ndarray,
        hsv: np.ndarray,
        w: int,
        h: int,
        arena: ArenaBounds,
        pred_x: float,
        pred_y: float,
    ) -> tuple[float, float] | None:
        """Locate the potato sprite when camera is clamped against arena walls.

        Uses flip-invariant auto-learned template matching first (works for any character/cosmetics),
        with a bridged bright-body + dark-outline detector as cold-start/occlusion fallback.
        """
        cx, cy = w * 0.5, h * 0.5
        pad = max(10, int(h * 0.02))

        # Constrain search box to the physically valid half-screen for clamped axes
        if arena.has_left_wall and not arena.has_right_wall:
            rx1, rx2 = int(arena.left), int(min(w, cx + w * 0.14))
        elif arena.has_right_wall and not arena.has_left_wall:
            rx1, rx2 = int(max(0, cx - w * 0.14)), int(arena.right)
        elif arena.has_left_wall and arena.has_right_wall:
            rx1, rx2 = int(arena.left), int(arena.right)
        else:
            rx1, rx2 = int(max(0, cx - w * 0.10)), int(min(w, cx + w * 0.10))

        if arena.has_top_wall and not arena.has_bottom_wall:
            ry1, ry2 = int(arena.top), int(min(h, cy + h * 0.14))
        elif arena.has_bottom_wall and not arena.has_top_wall:
            ry1, ry2 = int(max(0, cy - h * 0.14)), int(arena.bottom)
        elif arena.has_top_wall and arena.has_bottom_wall:
            ry1, ry2 = int(arena.top), int(arena.bottom)
        else:
            ry1, ry2 = int(max(0, cy - h * 0.10)), int(min(h, cy + h * 0.10))

        rx1 = max(0, min(rx1, w - 1))
        rx2 = max(rx1 + 1, min(rx2, w))
        ry1 = max(0, min(ry1, h - 1))
        ry2 = max(ry1 + 1, min(ry2, h))

        # 1. Auto-learned live player template match (handles hats, glasses, dark/colored characters)
        tpl_hit = self._match_player_template(frame_bgr, rx1, ry1, rx2, ry2, pred_x, pred_y, w, h)
        if tpl_hit is not None and tpl_hit[2] >= 0.58:
            tx, ty, _ = tpl_hit
            if (arena.left + pad * 0.5 <= tx <= arena.right - pad * 0.5) and (
                arena.top + pad * 0.5 <= ty <= arena.bottom - pad * 0.5
            ):
                return tx, ty

        # 2. Cold-start fallback: bright low-saturation potato body bridged across glasses/headband + dark outline
        roi_hsv = hsv[ry1:ry2, rx1:rx2]
        rh, rw = roi_hsv.shape[:2]
        if rw < 16 or rh < 16:
            return None

        bright = ((roi_hsv[:, :, 2] >= 165) & (roi_hsv[:, :, 1] <= 75)).astype(np.uint8) * 255

        # Exclude HUD regions inside ROI
        for box in self.cfg.hud_masks:
            if len(box) != 4:
                continue
            bx1 = int(np.clip(box[0] * w, rx1, rx2)) - rx1
            by1 = int(np.clip(box[1] * h, ry1, ry2)) - ry1
            bx2 = int(np.clip(box[2] * w, rx1, rx2)) - rx1
            by2 = int(np.clip(box[3] * h, ry1, ry2)) - ry1
            if bx2 > bx1 and by2 > by1:
                bright[by1:by2, bx1:bx2] = 0

        # Bridge across dark glasses/bandanas splitting the potato's face into fragments
        bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, self._kernel_bridge)
        dark = (roi_hsv[:, :, 2] <= 75).astype(np.uint8)

        area_scale = max((w * h) / self.REF_AREA, 0.15)
        min_area = 50.0 * area_scale
        max_area = 1100.0 * area_scale

        contours, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return (tpl_hit[0], tpl_hit[1]) if tpl_hit is not None else None

        k_outer = self._kernel_bridge
        k_inner = self._kernel_small
        best_pos: tuple[float, float] | None = None
        best_score = -1e9
        diag = max(math.hypot(w, h), 1.0)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area or area > max_area:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            aspect = bw / max(bh, 1)
            if not (0.42 <= aspect <= 1.90):
                continue

            # Measure dark cartoon outline ring (cleanly rejects yellow muzzle flashes & white death puffs!)
            c_mask = np.zeros((rh, rw), dtype=np.uint8)
            cv2.drawContours(c_mask, [cnt], -1, 1, -1)
            ring = cv2.dilate(c_mask, k_outer) - cv2.dilate(c_mask, k_inner)
            ring_px = int(ring.sum())
            if ring_px < 10:
                continue
            dark_ring_ratio = float((ring & dark).sum()) / float(ring_px)
            if dark_ring_ratio < 0.34:
                continue

            cand_x = float(rx1 + x + bw * 0.5)
            cand_y = float(ry1 + y + bh * 0.5)
            if not (arena.left + pad * 0.5 <= cand_x <= arena.right - pad * 0.5):
                continue
            if not (arena.top + pad * 0.5 <= cand_y <= arena.bottom - pad * 0.5):
                continue

            # Prefer strong dark outline + potato-like size + smooth proximity to predicted pos
            dist_norm = math.hypot(cand_x - pred_x, cand_y - pred_y) / diag
            ideal_area = 240.0 * area_scale
            size_pen = abs(math.log(max(area, 1.0) / max(ideal_area, 1.0))) * 0.16
            score = dark_ring_ratio * 2.4 - dist_norm * 0.9 - size_pen
            if score > best_score:
                best_score = score
                best_pos = (cand_x, cand_y)

        if best_pos is not None:
            return best_pos
        return (tpl_hit[0], tpl_hit[1]) if tpl_hit is not None else None

    def _estimate_player_position(
        self,
        frame_bgr: np.ndarray,
        hsv: np.ndarray,
        w: int,
        h: int,
        arena: ArenaBounds,
        dt: float,
        move_hint: tuple[float, float],
    ) -> tuple[float, float]:
        cx, cy = w * 0.5, h * 0.5
        px = cx if self._player_x is None else self._player_x
        py = cy if self._player_y is None else self._player_y
        speed_px = self.cfg.steering.player_speed_norm * h
        pad = max(14.0, h * 0.03)

        # Dead-reckoning prediction first (acts as prior and fallback during explosions)
        clamped_x = arena.has_left_wall or arena.has_right_wall
        clamped_y = arena.has_top_wall or arena.has_bottom_wall

        if not clamped_x and not clamped_y:
            # Camera is centered on player in open arena -> learn live player sprite template!
            self._update_player_template(frame_bgr, hsv, w, h)

        if not clamped_x:
            pred_x = px * 0.35 + cx * 0.65
        else:
            pred_x = px + move_hint[0] * speed_px * dt
            if arena.has_left_wall and not arena.has_right_wall and pred_x > cx:
                pred_x = cx
            if arena.has_right_wall and not arena.has_left_wall and pred_x < cx:
                pred_x = cx

        if not clamped_y:
            pred_y = py * 0.35 + cy * 0.65
        else:
            pred_y = py + move_hint[1] * speed_px * dt
            if arena.has_top_wall and not arena.has_bottom_wall and pred_y > cy:
                pred_y = cy
            if arena.has_bottom_wall and not arena.has_top_wall and pred_y < cy:
                pred_y = cy

        # Whenever camera is clamped on either axis, directly track the potato visually
        if clamped_x or clamped_y:
            detected = self._detect_player_visual(frame_bgr, hsv, w, h, arena, pred_x, pred_y)
            if detected is not None:
                dx, dy = detected
                # Snap immediately if dead-reckoning drifted far (e.g. manual walking or first clamped frame)
                jump = math.hypot(dx - pred_x, dy - pred_y)
                alpha = 1.0 if jump > h * 0.12 else 0.72
                if clamped_x:
                    pred_x = pred_x * (1.0 - alpha) + dx * alpha
                if clamped_y:
                    pred_y = pred_y * (1.0 - alpha) + dy * alpha

        px = float(np.clip(pred_x, arena.left + pad, max(arena.left + pad, arena.right - pad)))
        py = float(np.clip(pred_y, arena.top + pad, max(arena.top + pad, arena.bottom - pad)))
        return px, py

    def _build_valid_mask(
        self,
        w: int,
        h: int,
        arena: ArenaBounds,
        px: float,
        py: float,
    ) -> np.ndarray:
        mask = np.zeros((h, w), dtype=np.uint8)
        x1 = int(max(0, math.floor(arena.left)))
        y1 = int(max(0, math.floor(arena.top)))
        x2 = int(min(w, math.ceil(arena.right)))
        y2 = int(min(h, math.ceil(arena.bottom)))
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = 255

        # Exclude HUD regions
        for box in self.cfg.hud_masks:
            if len(box) != 4:
                continue
            bx1 = int(np.clip(box[0] * w, 0, w))
            by1 = int(np.clip(box[1] * h, 0, h))
            bx2 = int(np.clip(box[2] * w, 0, w))
            by2 = int(np.clip(box[3] * h, 0, h))
            mask[by1:by2, bx1:bx2] = 0

        # Exclude player's immediate body circle (kept tight so close-range bullets/enemies stay visible)
        excl_r = int(round(h * self.cfg.vision.player_exclude_radius_ratio))
        if excl_r > 2:
            cv2.circle(mask, (int(round(px)), int(round(py))), excl_r, 0, thickness=-1)
        return mask

    def _extract_red_entities(
        self,
        red_mask: np.ndarray,
        v_channel: np.ndarray,
        area_scale: float,
    ) -> tuple[list[Entity], list[Entity]]:
        vcfg = self.cfg.vision
        bullets: list[Entity] = []
        spawns: list[Entity] = []

        b_min = vcfg.bullet_min_area * area_scale
        b_max = vcfg.bullet_max_area * area_scale
        s_min = vcfg.spawn_min_area * area_scale
        s_max = vcfg.spawn_max_area * area_scale

        contours, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min(b_min, s_min) or area > max(b_max, s_max):
                continue

            perimeter = cv2.arcLength(cnt, True)
            if perimeter <= 1e-5:
                continue

            bx, by, bw, bh = cv2.boundingRect(cnt)
            aspect = bw / max(float(bh), 1.0)
            if not (0.58 <= aspect <= 1.72):
                # Reject thin red lines, horizontal bars, and elongated melee blades
                continue

            circularity = (4.0 * math.pi * area) / (perimeter * perimeter)
            hull = cv2.convexHull(cnt)
            hull_area = max(cv2.contourArea(hull), 1e-5)
            solidity = area / hull_area

            # Use intensity-weighted / moment centroid (far less jittery than minEnclosingCircle!)
            m = cv2.moments(cnt)
            if m["m00"] > 1e-5:
                x = m["m10"] / m["m00"]
                y = m["m01"] / m["m00"]
            else:
                (x, y), _ = cv2.minEnclosingCircle(cnt)
            radius = max(math.sqrt(area / math.pi), min(bw, bh) * 0.45)

            # Cross 'X' indicators have distinct concave cutouts -> low solidity
            if s_min <= area <= s_max and solidity <= vcfg.spawn_max_solidity and circularity < 0.55:
                spawns.append(Entity(EntityKind.SPAWN, float(x), float(y), float(radius), float(area)))
            elif b_min <= area <= b_max:
                # Real enemy bullets are bright glowing orbs (reject dull red blood/UI flecks)
                max_v = int(v_channel[by : by + bh, bx : bx + bw].max())
                if max_v < 175:
                    continue
                if circularity >= vcfg.bullet_min_circularity and solidity >= 0.70:
                    bullets.append(Entity(EntityKind.BULLET, float(x), float(y), float(radius), float(area)))
                elif area <= b_max * 0.80 and solidity >= 0.74 and 0.68 <= aspect <= 1.48:
                    bullets.append(Entity(EntityKind.BULLET, float(x), float(y), float(radius), float(area)))

        return bullets, spawns

    @staticmethod
    def _extract_simple_entities(
        mask: np.ndarray,
        kind: EntityKind,
        min_area: float,
        max_area: float,
        *,
        min_aspect: float = 0.0,
        max_aspect: float = 999.0,
        min_solidity: float = 0.0,
    ) -> list[Entity]:
        entities: list[Entity] = []
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area or area > max_area:
                continue
            if min_aspect > 0.0 or max_aspect < 999.0:
                _x, _y, bw, bh = cv2.boundingRect(cnt)
                aspect = bw / max(float(bh), 1.0)
                if not (min_aspect <= aspect <= max_aspect):
                    continue
            if min_solidity > 0.0:
                hull = cv2.convexHull(cnt)
                solidity = area / max(cv2.contourArea(hull), 1e-5)
                if solidity < min_solidity:
                    continue
            m = cv2.moments(cnt)
            if m["m00"] <= 1e-5:
                continue
            x = m["m10"] / m["m00"]
            y = m["m01"] / m["m00"]
            radius = math.sqrt(area / math.pi)
            entities.append(Entity(kind, float(x), float(y), float(radius), float(area)))
        return entities
