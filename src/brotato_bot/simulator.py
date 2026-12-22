from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass

import cv2
import numpy as np

from .config import BotConfig
from .steering import ContextSteeringAI
from .vision import BrotatoVision
from .visualizer import render_debug_overlay


@dataclass
class _SimEnemy:
    x: float
    y: float
    radius: float
    speed: float
    ranged: bool = False
    shoot_cd: float = 1.5


@dataclass
class _SimBullet:
    x: float
    y: float
    vx: float
    vy: float
    radius: float = 7.0
    ttl: float = 4.0


@dataclass
class _SimSpawn:
    x: float
    y: float
    ttl: float = 1.1


@dataclass
class _SimPickup:
    x: float
    y: float
    is_crate: bool = False


class BrotatoArenaSimulator:
    """Synthetic Brotato-styled arena to test & visually demo the full CV + AI pipeline."""

    def __init__(self, width: int = 960, height: int = 540, seed: int = 42) -> None:
        self.w = width
        self.h = height
        self.rng = random.Random(seed)
        self.wall_pad = 58.0

        self.px = width * 0.5
        self.py = height * 0.5
        self.player_radius = 15.0
        self.player_speed = height * 0.34

        self.enemies: list[_SimEnemy] = []
        self.bullets: list[_SimBullet] = []
        self.spawns: list[_SimSpawn] = []
        self.pickups: list[_SimPickup] = []

        self.hits_taken = 0
        self.pickups_collected = 0
        self.elapsed = 0.0
        self._spawn_timer = 0.0
        self._invuln_timer = 0.0

        # Pre-generate speckled floor texture resembling Brotato's arena ground
        rng_np = np.random.default_rng(seed)
        floor = np.full((height, width, 3), (62, 68, 76), dtype=np.uint8)
        noise = rng_np.integers(-7, 8, size=(height, width, 1))
        self._floor_bg = np.clip(floor.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        # Dark void outside arena border
        pad = int(self.wall_pad)
        self._floor_bg[:pad, :] = (16, 16, 18)
        self._floor_bg[height - pad :, :] = (16, 16, 18)
        self._floor_bg[:, :pad] = (16, 16, 18)
        self._floor_bg[:, width - pad :] = (16, 16, 18)
        cv2.rectangle(
            self._floor_bg,
            (pad, pad),
            (width - pad, height - pad),
            (92, 98, 108),
            3,
        )

        # Seed initial wave entities
        for _ in range(5):
            self._spawn_enemy_away_from_player()
        for _ in range(8):
            self._spawn_pickup(is_crate=False)
        self._spawn_pickup(is_crate=True)

    def _spawn_enemy_away_from_player(self) -> None:
        pad = self.wall_pad + 30.0
        for _ in range(20):
            x = self.rng.uniform(pad, self.w - pad)
            y = self.rng.uniform(pad, self.h - pad)
            if math.hypot(x - self.px, y - self.py) > 150.0:
                ranged = self.rng.random() < 0.42
                radius = 18.0 if not ranged else 16.0
                speed = self.rng.uniform(55.0, 92.0) if not ranged else self.rng.uniform(35.0, 58.0)
                self.enemies.append(_SimEnemy(x, y, radius, speed, ranged=ranged, shoot_cd=self.rng.uniform(0.9, 2.2)))
                return

    def _spawn_pickup(self, is_crate: bool = False) -> None:
        pad = self.wall_pad + 26.0
        x = self.rng.uniform(pad, self.w - pad)
        y = self.rng.uniform(pad, self.h - pad)
        self.pickups.append(_SimPickup(x, y, is_crate=is_crate))

    def step(self, dx: float, dy: float, dt: float) -> None:
        self.elapsed += dt
        self._invuln_timer = max(0.0, self._invuln_timer - dt)

        # Move player
        norm = math.hypot(dx, dy)
        if norm > 1e-5:
            dx /= norm
            dy /= norm
        self.px += dx * self.player_speed * dt
        self.py += dy * self.player_speed * dt
        lo = self.wall_pad + self.player_radius + 2.0
        self.px = float(np.clip(self.px, lo, self.w - lo))
        self.py = float(np.clip(self.py, lo, self.h - lo))

        # Periodic new spawn warnings
        self._spawn_timer += dt
        if self._spawn_timer >= 1.6 and len(self.enemies) + len(self.spawns) < 12:
            self._spawn_timer = 0.0
            pad = self.wall_pad + 36.0
            sx = self.rng.uniform(pad, self.w - pad)
            sy = self.rng.uniform(pad, self.h - pad)
            self.spawns.append(_SimSpawn(sx, sy, ttl=1.15))

        # Update spawn warnings -> hatch enemies
        remaining_spawns: list[_SimSpawn] = []
        for sp in self.spawns:
            sp.ttl -= dt
            if sp.ttl <= 0.0:
                ranged = self.rng.random() < 0.4
                self.enemies.append(
                    _SimEnemy(
                        sp.x,
                        sp.y,
                        radius=17.0,
                        speed=self.rng.uniform(55.0, 88.0),
                        ranged=ranged,
                        shoot_cd=1.2,
                    )
                )
            else:
                remaining_spawns.append(sp)
        self.spawns = remaining_spawns

        # Move enemies & fire red bullets
        for en in self.enemies:
            vx = self.px - en.x
            vy = self.py - en.y
            dist = max(math.hypot(vx, vy), 1e-4)
            en.x += (vx / dist) * en.speed * dt
            en.y += (vy / dist) * en.speed * dt
            en.x = float(np.clip(en.x, self.wall_pad + en.radius, self.w - self.wall_pad - en.radius))
            en.y = float(np.clip(en.y, self.wall_pad + en.radius, self.h - self.wall_pad - en.radius))

            if en.ranged:
                en.shoot_cd -= dt
                if en.shoot_cd <= 0.0 and dist > 95.0:
                    en.shoot_cd = self.rng.uniform(1.6, 2.6)
                    b_speed = 195.0
                    self.bullets.append(
                        _SimBullet(en.x, en.y, (vx / dist) * b_speed, (vy / dist) * b_speed)
                    )

            # Check collision with player
            if self._invuln_timer <= 0.0 and dist < (en.radius + self.player_radius - 2.0):
                self.hits_taken += 1
                self._invuln_timer = 0.55

        # Move bullets
        active_bullets: list[_SimBullet] = []
        for bl in self.bullets:
            bl.x += bl.vx * dt
            bl.y += bl.vy * dt
            bl.ttl -= dt
            if (
                bl.ttl <= 0.0
                or bl.x < self.wall_pad
                or bl.x > self.w - self.wall_pad
                or bl.y < self.wall_pad
                or bl.y > self.h - self.wall_pad
            ):
                continue
            if self._invuln_timer <= 0.0 and math.hypot(bl.x - self.px, bl.y - self.py) < (bl.radius + self.player_radius - 2.0):
                self.hits_taken += 1
                self._invuln_timer = 0.55
                continue
            active_bullets.append(bl)
        self.bullets = active_bullets

        # Collect pickups (simulate Brotato magnet radius)
        remaining_pickups: list[_SimPickup] = []
        for pk in self.pickups:
            if math.hypot(pk.x - self.px, pk.y - self.py) < 34.0:
                self.pickups_collected += 1
                self._spawn_pickup(is_crate=pk.is_crate)
            else:
                remaining_pickups.append(pk)
        self.pickups = remaining_pickups

    def render(self) -> np.ndarray:
        frame = self._floor_bg.copy()

        # Draw spawn crosses (bright crimson X)
        for sp in self.spawns:
            cx, cy = int(sp.x), int(sp.y)
            sz = 14
            cv2.line(frame, (cx - sz, cy - sz), (cx + sz, cy + sz), (25, 25, 245), 4)
            cv2.line(frame, (cx - sz, cy + sz), (cx + sz, cy - sz), (25, 25, 245), 4)

        # Draw pickups (green materials, gold crates)
        for pk in self.pickups:
            cx, cy = int(pk.x), int(pk.y)
            if pk.is_crate:
                cv2.rectangle(frame, (cx - 9, cy - 9), (cx + 9, cy + 9), (15, 200, 250), -1)
                cv2.rectangle(frame, (cx - 9, cy - 9), (cx + 9, cy + 9), (30, 80, 120), 2)
            else:
                cv2.circle(frame, (cx, cy), 6, (50, 235, 70), -1)
                cv2.circle(frame, (cx, cy), 6, (20, 110, 30), 1)

        # Draw purple enemies
        for en in self.enemies:
            cx, cy, r = int(en.x), int(en.y), int(en.radius)
            color = (185, 55, 165) if not en.ranged else (210, 45, 130)
            cv2.circle(frame, (cx, cy), r, color, -1)
            cv2.circle(frame, (cx, cy), r, (25, 15, 25), 2)
            # Eyes
            cv2.circle(frame, (cx - 5, cy - 3), 3, (230, 240, 245), -1)
            cv2.circle(frame, (cx + 5, cy - 3), 3, (230, 240, 245), -1)

        # Draw glowing red enemy bullets
        for bl in self.bullets:
            cx, cy, r = int(bl.x), int(bl.y), int(bl.radius)
            cv2.circle(frame, (cx, cy), r + 1, (30, 20, 245), -1)
            cv2.circle(frame, (cx, cy), max(2, r - 3), (120, 110, 255), -1)

        # Draw potato player (beige oval with white eyes)
        px, py = int(self.px), int(self.py)
        cv2.ellipse(frame, (px, py), (15, 18), 0, 0, 360, (140, 185, 225), -1)
        cv2.ellipse(frame, (px, py), (15, 18), 0, 0, 360, (40, 40, 50), 2)
        cv2.circle(frame, (px - 5, py - 4), 3, (25, 25, 25), -1)
        cv2.circle(frame, (px + 5, py - 4), 3, (25, 25, 25), -1)

        return frame


def run_demo(cfg: BotConfig, seconds: float = 0.0, headless: bool = False) -> dict[str, float | int]:
    """Run an interactive or headless demo of the complete vision + steering pipeline."""
    sim = BrotatoArenaSimulator()
    vision = BrotatoVision(cfg)
    ai = ContextSteeringAI(cfg.steering)

    dt = 1.0 / 30.0
    t_start = time.perf_counter()
    frames = 0
    win_name = "Brotato Dodge Bot - Simulator Demo (Press Q/ESC to quit, M to switch mode)"

    try:
        while True:
            frame = sim.render()
            state = vision.analyze(frame, dt=dt, player_pos_override=(sim.px, sim.py))
            decision = ai.decide(state)
            sim.step(decision.dx, decision.dy, dt)
            frames += 1

            if not headless:
                fps = frames / max(time.perf_counter() - t_start, 1e-3)
                vis = render_debug_overlay(
                    frame,
                    state,
                    decision,
                    active=True,
                    mode=cfg.steering.mode,
                    fps=fps,
                    focused=True,
                )
                cv2.putText(
                    vis,
                    f"SIM | Time: {sim.elapsed:5.1f}s | Hits: {sim.hits_taken} | Loot: {sim.pickups_collected} | [M] Mode [Q] Quit",
                    (10, sim.h - 14),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    (240, 240, 180),
                    1,
                    cv2.LINE_AA,
                )
                cv2.imshow(win_name, vis)
                key = cv2.waitKey(25) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                if key in (ord("m"), ord("M")):
                    cfg.steering.mode = "survival" if cfg.steering.mode == "balanced" else "balanced"

            if seconds > 0.0 and sim.elapsed >= seconds:
                break
    finally:
        if not headless:
            cv2.destroyAllWindows()

    return {
        "frames": frames,
        "elapsed_sec": round(sim.elapsed, 2),
        "hits_taken": sim.hits_taken,
        "pickups_collected": sim.pickups_collected,
    }
