from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

from .config import TrackerConfig
from .models import Entity, EntityKind


@dataclass(slots=True)
class _Track:
    track_id: int
    kind: EntityKind
    x: float  # current screen-space x
    y: float  # current screen-space y
    radius: float
    area: float
    vx: float = 0.0  # world-space px / sec
    vy: float = 0.0  # world-space px / sec
    age: int = 1
    missed: int = 0
    subtype: str = "chaser"
    # History of actual observed (time, world_x, world_y) samples for OLS velocity regression
    history: deque[tuple[float, float, float]] = field(default_factory=deque)


def _fit_ols_velocity(history: deque[tuple[float, float, float]]) -> tuple[float, float]:
    """Ordinary least-squares linear velocity (vx, vy) over recent world-space observations.

    Eliminates single-frame quantization jitter on straight-flying bullets and moving enemies.
    """
    n = len(history)
    if n < 2:
        return 0.0, 0.0

    t0 = history[0][0]
    t_span = history[-1][0] - t0
    if t_span < 1e-4:
        return 0.0, 0.0

    sum_t = 0.0
    sum_x = 0.0
    sum_y = 0.0
    for t, wx, wy in history:
        dt_i = t - t0
        sum_t += dt_i
        sum_x += wx
        sum_y += wy

    mean_t = sum_t / n
    mean_x = sum_x / n
    mean_y = sum_y / n

    var_t = 0.0
    cov_tx = 0.0
    cov_ty = 0.0
    for t, wx, wy in history:
        dt_c = (t - t0) - mean_t
        var_t += dt_c * dt_c
        cov_tx += dt_c * (wx - mean_x)
        cov_ty += dt_c * (wy - mean_y)

    if var_t < 1e-8:
        return 0.0, 0.0
    return cov_tx / var_t, cov_ty / var_t


class EntityTracker:
    """World-frame OLS multi-frame tracker with direction-consistent bullet association."""

    def __init__(self, cfg: TrackerConfig) -> None:
        self.cfg = cfg
        self._next_id = 1
        self._clock = 0.0
        self._cam_x = 0.0
        self._cam_y = 0.0
        self._tracks: dict[EntityKind, list[_Track]] = {
            EntityKind.BULLET: [],
            EntityKind.ENEMY: [],
        }

    def reset(self) -> None:
        for tracks in self._tracks.values():
            tracks.clear()
        self._next_id = 1
        self._clock = 0.0
        self._cam_x = 0.0
        self._cam_y = 0.0

    def advance_frame(self, dt: float, camera_shift: tuple[float, float] = (0.0, 0.0)) -> None:
        """Advance shared tracker clock and accumulate estimated camera world scroll."""
        self._clock += max(dt, 1e-3)
        self._cam_x += camera_shift[0]
        self._cam_y += camera_shift[1]

    def update(
        self,
        kind: EntityKind,
        detections: list[Entity],
        dt: float,
        *,
        camera_shift: tuple[float, float] = (0.0, 0.0),
        spawn_exclude_center: tuple[float, float] | None = None,
        spawn_exclude_radius: float = 0.0,
        frame_already_advanced: bool = False,
    ) -> list[Entity]:
        if kind not in self._tracks:
            return detections

        dt = max(dt, 1e-3)
        if not frame_already_advanced:
            self.advance_frame(dt, camera_shift)

        existing = self._tracks[kind]
        max_dist = float(self.cfg.max_match_distance_px)
        is_bullet = kind == EntityKind.BULLET
        # Bullets fly in a straight line forever -> keep full long baseline (up to 45 frames ~1s)
        # so OLS angle variance shrinks to <0.5 degrees instead of wobbling on short windows!
        history_len = 45 if is_bullet else 8

        # Screen-space displacement due to camera scrolling this frame is -camera_shift
        cam_dx, cam_dy = camera_shift

        # Predict existing track screen positions by one step
        predicted: list[tuple[float, float]] = [
            (tr.x + tr.vx * dt - cam_dx, tr.y + tr.vy * dt - cam_dy) for tr in existing
        ]

        # Build candidate (cost, track_idx, det_idx) pairs and greedily match lowest cost
        pairs: list[tuple[float, int, int]] = []
        for ti, (px, py) in enumerate(predicted):
            tr = existing[ti]
            tr_speed = math.hypot(tr.vx, tr.vy)
            has_dir = is_bullet and tr.age >= 3 and tr_speed > 35.0
            dir_x = tr.vx / tr_speed if has_dir else 0.0
            dir_y = tr.vy / tr_speed if has_dir else 0.0

            for di, det in enumerate(detections):
                dist = math.hypot(det.x - px, det.y - py)
                if dist > max_dist:
                    continue

                cost = dist
                if has_dir:
                    # Measure world-frame step from last observed position to candidate
                    step_x = (det.x - tr.x) + cam_dx
                    step_y = (det.y - tr.y) + cam_dy
                    step_len = math.hypot(step_x, step_y)
                    if step_len > 2.5:
                        cos_a = (step_x * dir_x + step_y * dir_y) / step_len
                        # Reject sudden direction reversal (e.g. crossing bullet swap)
                        if cos_a < 0.15:
                            continue
                        # Favor candidates aligned with established straight flight line
                        cost += (1.0 - cos_a) * 18.0
                pairs.append((cost, ti, di))
        pairs.sort(key=lambda item: item[0])

        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()
        updated_tracks: list[_Track] = []
        result_entities: list[Entity] = []

        now_t = self._clock
        for _cost, ti, di in pairs:
            if ti in matched_tracks or di in matched_dets:
                continue
            matched_tracks.add(ti)
            matched_dets.add(di)

            tr = existing[ti]
            det = detections[di]

            # Record true world-frame observation
            wx = det.x + self._cam_x
            wy = det.y + self._cam_y
            tr.history.append((now_t, wx, wy))
            while len(tr.history) > history_len:
                tr.history.popleft()

            # Compute smooth OLS velocity over actual observations (never missed-frame extrapolations)
            ols_vx, ols_vy = _fit_ols_velocity(tr.history)
            ols_speed = math.hypot(ols_vx, ols_vy)

            if ols_speed > max_dist * 45.0:
                new_vx, new_vy = tr.vx, tr.vy
            elif is_bullet and tr.age >= 4:
                # Straight-line bullets: once long-baseline OLS has >=4 points, lock direction smoothly
                prev_speed = math.hypot(tr.vx, tr.vy)
                if prev_speed > 35.0 and ols_speed > 20.0:
                    cos_a = (tr.vx * ols_vx + tr.vy * ols_vy) / (prev_speed * ols_speed)
                    blend = 0.25 if cos_a > 0.85 else 0.08
                    new_vx = blend * ols_vx + (1.0 - blend) * tr.vx
                    new_vy = blend * ols_vy + (1.0 - blend) * tr.vy
                else:
                    new_vx, new_vy = ols_vx, ols_vy
            else:
                new_vx, new_vy = ols_vx, ols_vy

            tr.x = det.x
            tr.y = det.y
            tr.radius = det.radius
            tr.area = det.area
            tr.vx = new_vx
            tr.vy = new_vy
            tr.age += 1
            tr.missed = 0
            tr.subtype = det.subtype
            updated_tracks.append(tr)

            det.vx = new_vx
            det.vy = new_vy
            det.track_id = tr.track_id
            det.age = tr.age
            result_entities.append(det)

        # Create new tracks for unmatched detections (subject to weapon-ring birth guard)
        for di, det in enumerate(detections):
            if di in matched_dets:
                continue
            if spawn_exclude_center is not None and spawn_exclude_radius > 0.0:
                if math.hypot(det.x - spawn_exclude_center[0], det.y - spawn_exclude_center[1]) < spawn_exclude_radius:
                    # Reject brand-new detections born right on top of player's orbiting weapons
                    continue

            wx = det.x + self._cam_x
            wy = det.y + self._cam_y
            hist: deque[tuple[float, float, float]] = deque([(now_t, wx, wy)], maxlen=history_len)
            tr = _Track(
                track_id=self._next_id,
                kind=kind,
                x=det.x,
                y=det.y,
                radius=det.radius,
                area=det.area,
                subtype=det.subtype,
                history=hist,
            )
            self._next_id += 1
            updated_tracks.append(tr)
            det.track_id = tr.track_id
            det.age = 1
            result_entities.append(det)

        # Keep briefly missed tracks (handles 1-frame flicker on fast bullets without poisoning history)
        for ti, tr in enumerate(existing):
            if ti in matched_tracks:
                continue
            tr.missed += 1
            if tr.missed <= self.cfg.max_missed_frames:
                tr.x += tr.vx * dt - cam_dx
                tr.y += tr.vy * dt - cam_dy
                updated_tracks.append(tr)
                if is_bullet and tr.age >= 2 and tr.missed == 1:
                    result_entities.append(
                        Entity(
                            kind=kind,
                            x=tr.x,
                            y=tr.y,
                            radius=tr.radius,
                            area=tr.area,
                            vx=tr.vx,
                            vy=tr.vy,
                            track_id=tr.track_id,
                            age=tr.age,
                        )
                    )

        self._tracks[kind] = updated_tracks
        return result_entities
