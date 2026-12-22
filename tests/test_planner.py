from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from brotato_bot.config import SteeringConfig
from brotato_bot.models import ArenaBounds, Entity, EntityKind, PerceptionState
from brotato_bot.planner import TacticalPathPlanner
from brotato_bot.steering import ContextSteeringAI


def _state(px: float = 480.0, py: float = 270.0) -> PerceptionState:
    return PerceptionState(
        frame_width=960,
        frame_height=540,
        player_x=px,
        player_y=py,
        arena=ArenaBounds(0.0, 0.0, 960.0, 540.0),
    )


def test_dijkstra_routes_around_u_shaped_enemy_blockade_through_open_gap() -> None:
    """When enemies form a U-shaped wall on the left/top/bottom, Dijkstra must route out through the open East gap."""
    planner = TacticalPathPlanner()
    st = _state(px=480.0, py=270.0)
    # Dense U-shaped wall of enemies blocking West, North, and South around player, leaving East wide open
    u_wall = [
        # West wall
        (360, 170), (360, 220), (360, 270), (360, 320), (360, 370),
        # North arm
        (420, 165), (480, 165), (540, 165),
        # South arm
        (420, 375), (480, 375), (540, 375),
    ]
    for ex, ey in u_wall:
        st.enemies.append(Entity(EntityKind.ENEMY, x=float(ex), y=float(ey), radius=18.0, area=900.0))

    res = planner.plan(st, mode="survival")
    assert len(res.path_px) >= 3
    # Planned target and destination must escape cleanly through the open East gap
    assert res.target_dx > 0.45
    assert res.goal_x > st.player_x + 120.0


def test_dijkstra_routes_outside_fast_bullet_flight_tube() -> None:
    """A fast horizontal bullet stream through the player's row must push the planned path vertically off the tube."""
    planner = TacticalPathPlanner()
    st = _state(px=480.0, py=270.0)
    st.bullets.append(Entity(EntityKind.BULLET, x=320.0, y=270.0, radius=7.0, area=150.0, vx=360.0, vy=0.0))
    st.bullets.append(Entity(EntityKind.BULLET, x=380.0, y=270.0, radius=7.0, area=150.0, vx=360.0, vy=0.0))

    res = planner.plan(st, mode="survival")
    assert abs(res.target_dy) > 0.40
    assert abs(res.goal_y - st.player_y) > 70.0


def test_dijkstra_low_hp_crisis_routes_to_safe_healing_fruit() -> None:
    """On critical low HP, the planner must choose a safe healing fruit/crate over an opposite pile of XP materials."""
    planner = TacticalPathPlanner()
    st = _state(px=480.0, py=270.0)
    st.hp_ratio = 0.22
    # Pile of XP gems to the left
    for ox in (-120, -145, -170):
        st.materials.append(Entity(EntityKind.MATERIAL, x=480.0 + ox, y=270.0, radius=6.0, area=100.0))
    # One safe healing fruit/crate to the right
    st.crates.append(Entity(EntityKind.CRATE, x=720.0, y=270.0, radius=10.0, area=260.0))

    res = planner.plan(st, mode="balanced", hp_crisis=True, material_mul=0.0, crate_mul=2.6)
    assert res.goal_kind == "heal_fruit"
    assert res.target_dx > 0.5
    assert res.goal_x > 650.0


def test_dijkstra_wave4_right_wall_escapes_to_open_left_arena() -> None:
    """Pinned at the right wall with enemies to the immediate left, planned path must escape around them into open left space."""
    ai = ContextSteeringAI(SteeringConfig(mode="balanced"))
    st = _state(px=915.0, py=210.0)
    st.character_id = "mage"
    st.hp_ratio = 0.18
    st.arena = ArenaBounds(
        left=0.0,
        top=80.0,
        right=930.0,
        bottom=540.0,
        has_top_wall=True,
        has_right_wall=True,
    )
    for ex, ey in ((860, 145), (885, 130), (835, 225), (855, 255), (845, 285), (795, 265)):
        st.enemies.append(Entity(EntityKind.ENEMY, x=float(ex), y=float(ey), radius=18.0, area=1000.0))

    dec = ai.decide(st)
    assert "d" not in dec.keys
    assert len(dec.planned_path) >= 3
    # Final macro destination must lie safely in the open left-center arena, far from the right wall!
    goal_x, _goal_y = dec.planned_path[-1]
    assert goal_x < st.player_x - 160.0


def test_dijkstra_planner_runtime_is_real_time_fast() -> None:
    """24x14 risk costmap + Dijkstra must execute well under 5 ms/frame even under heavy enemy + bullet density."""
    planner = TacticalPathPlanner()
    st = _state()
    for i in range(25):
        st.enemies.append(
            Entity(EntityKind.ENEMY, x=80.0 + (i * 33) % 800, y=70.0 + (i * 57) % 400, radius=16.0, area=800.0, vx=40.0, vy=-30.0)
        )
    for i in range(12):
        st.bullets.append(
            Entity(EntityKind.BULLET, x=100.0 + i * 65, y=100.0 + (i * 31) % 320, radius=6.0, area=110.0, vx=220.0, vy=80.0)
        )

    # Warm-up
    planner.plan(st)
    t0 = time.perf_counter()
    iters = 40
    for _ in range(iters):
        planner.plan(st)
    avg_ms = (time.perf_counter() - t0) * 1000.0 / iters
    assert avg_ms < 5.0, f"Planner too slow: {avg_ms:.2f}ms/frame"
