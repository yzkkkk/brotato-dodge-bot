from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from brotato_bot.config import SteeringConfig
from brotato_bot.models import ArenaBounds, Entity, EntityKind, PerceptionState
from brotato_bot.steering import ContextSteeringAI


def _base_state() -> PerceptionState:
    return PerceptionState(
        frame_width=960,
        frame_height=540,
        player_x=480.0,
        player_y=270.0,
        arena=ArenaBounds(0.0, 0.0, 960.0, 540.0),
    )


def test_sidesteps_incoming_bullet_perpendicularly() -> None:
    ai = ContextSteeringAI(SteeringConfig(mode="balanced"))
    state = _base_state()
    # Fast bullet coming straight from the left heading directly at player
    state.bullets.append(
        Entity(EntityKind.BULLET, x=395.0, y=270.0, radius=7.0, area=150.0, vx=260.0, vy=0.0)
    )

    decision = ai.decide(state)
    # Must move vertically (sidestep off the line of fire) rather than staying still or running left into it
    assert abs(decision.dy) > 0.5
    assert decision.direction_name not in ("W", "IDLE")


def test_avoids_nearby_enemy_and_spawn_cross() -> None:
    ai = ContextSteeringAI(SteeringConfig(mode="balanced"))
    state = _base_state()
    state.enemies.append(
        Entity(EntityKind.ENEMY, x=545.0, y=270.0, radius=18.0, area=1000.0, vx=-70.0, vy=0.0)
    )
    state.spawns.append(
        Entity(EntityKind.SPAWN, x=480.0, y=215.0, radius=14.0, area=300.0)
    )

    decision = ai.decide(state)
    # Enemy is east, spawn cross is north -> should escape toward SW / W / S
    assert decision.dx <= 0.1
    assert decision.dy >= -0.1
    assert decision.direction_name in ("SW", "W", "S")


def test_escapes_top_left_corner_toward_center() -> None:
    ai = ContextSteeringAI(SteeringConfig(mode="balanced"))
    state = _base_state()
    state.arena = ArenaBounds(
        left=400.0,
        top=200.0,
        right=960.0,
        bottom=540.0,
        has_left_wall=True,
        has_top_wall=True,
    )
    # Player is squeezed near top-left corner at (435, 232)
    state.player_x = 435.0
    state.player_y = 232.0

    decision = ai.decide(state)
    assert decision.dx > 0.0 and decision.dy > 0.0
    assert decision.direction_name == "SE"


def test_balanced_mode_collects_safe_materials_but_survival_ignores_them() -> None:
    state = _base_state()
    state.materials.append(Entity(EntityKind.MATERIAL, x=580.0, y=270.0, radius=6.0, area=110.0))
    state.crates.append(Entity(EntityKind.CRATE, x=600.0, y=270.0, radius=10.0, area=300.0))

    balanced_ai = ContextSteeringAI(SteeringConfig(mode="balanced"))
    dec_bal = balanced_ai.decide(state)
    assert dec_bal.dx > 0.5  # heads east toward loot
    assert dec_bal.reason == "loot_pickup"

    survival_ai = ContextSteeringAI(SteeringConfig(mode="survival"))
    dec_surv = survival_ai.decide(state)
    assert dec_surv.reason != "loot_pickup"


def test_danger_suppresses_material_greed() -> None:
    ai = ContextSteeringAI(SteeringConfig(mode="balanced"))
    state = _base_state()
    # Tempting crate right next to a deadly bullet & enemy on the east
    state.crates.append(Entity(EntityKind.CRATE, x=545.0, y=270.0, radius=10.0, area=300.0))
    state.bullets.append(
        Entity(EntityKind.BULLET, x=535.0, y=270.0, radius=7.0, area=150.0, vx=-220.0, vy=0.0)
    )
    state.enemies.append(
        Entity(EntityKind.ENEMY, x=560.0, y=270.0, radius=18.0, area=1000.0, vx=-60.0, vy=0.0)
    )

    decision = ai.decide(state)
    assert decision.dx <= 0.0  # must NOT run east into the bullet for the crate


def test_peels_away_from_single_bottom_wall_into_arena_loop() -> None:
    ai = ContextSteeringAI(SteeringConfig(mode="balanced"))
    state = _base_state()
    state.arena = ArenaBounds(
        left=0.0,
        top=0.0,
        right=960.0,
        bottom=530.0,
        has_bottom_wall=True,
    )
    # Player near single bottom wall with enemies looming above-left (typical trap scenario)
    state.player_x = 460.0
    state.player_y = 485.0
    state.enemies.append(Entity(EntityKind.ENEMY, x=320.0, y=340.0, radius=18.0, area=1000.0))
    state.enemies.append(Entity(EntityKind.ENEMY, x=410.0, y=310.0, radius=18.0, area=1000.0))

    decision = ai.decide(state)
    # Must NEVER stay idle or press S into bottom wall; must peel up & loop around the open arena!
    assert decision.direction_name != "IDLE"
    assert "s" not in decision.keys
    assert decision.dy < 0.0


def test_charger_triggers_perpendicular_sidestep_anticipation() -> None:
    ai = ContextSteeringAI(SteeringConfig(mode="survival"))
    state = _base_state()
    # Fast charger dashing straight east toward player from the west
    state.enemies.append(
        Entity(
            EntityKind.ENEMY,
            x=360.0,
            y=270.0,
            radius=16.0,
            area=800.0,
            vx=290.0,
            vy=0.0,
            subtype="charger",
        )
    )
    decision = ai.decide(state)
    # Must sidestep vertically (N/S/NE/SE) off the charge line rather than standing or backing straight W/E
    assert abs(decision.dy) > 0.5
    assert decision.direction_name not in ("W", "IDLE")


def test_ranged_spitter_encourages_lateral_strafing() -> None:
    ai = ContextSteeringAI(SteeringConfig(mode="survival"))
    state = _base_state()
    # Ranged spitter sitting directly north at medium range (0.35H)
    state.enemies.append(
        Entity(
            EntityKind.ENEMY,
            x=480.0,
            y=95.0,
            radius=15.0,
            area=700.0,
            subtype="ranged",
        )
    )
    decision = ai.decide(state)
    # Should strafe sideways (E/W/SE/SW) perpendicular to line of sight so aimed shots miss
    assert abs(decision.dx) > 0.5


def test_low_hp_crisis_ignores_materials_and_hunts_safe_healing_fruit() -> None:
    ai = ContextSteeringAI(SteeringConfig(mode="balanced"))
    state = _base_state()
    state.hp_ratio = 0.24  # Critical low HP!
    # Big pile of green XP materials to the west, 1 safe healing fruit/crate to the east
    for ox in (-70, -85, -100, -115):
        state.materials.append(Entity(EntityKind.MATERIAL, x=480.0 + ox, y=270.0, radius=6.0, area=100.0))
    state.crates.append(Entity(EntityKind.CRATE, x=610.0, y=270.0, radius=10.0, area=250.0))

    decision = ai.decide(state)
    # Must ignore the west material pile and head east to grab the healing fruit!
    assert decision.dx > 0.5
    assert decision.reason == "low_hp_heal"


def test_two_step_rollout_avoids_dead_end_corner_pocket() -> None:
    ai = ContextSteeringAI(SteeringConfig(mode="survival"))
    state = _base_state()
    # Left wall very close on the west, wide open arena to the east; enemies approaching from north-west
    state.arena = ArenaBounds(left=360.0, top=0.0, right=960.0, bottom=540.0, has_left_wall=True)
    state.player_x = 460.0
    state.player_y = 270.0
    state.enemies.append(Entity(EntityKind.ENEMY, x=450.0, y=155.0, radius=18.0, area=1000.0))
    state.enemies.append(Entity(EntityKind.ENEMY, x=510.0, y=165.0, radius=18.0, area=1000.0))

    decision = ai.decide(state)
    # Must route into the open eastern space instead of getting pinched against the left wall!
    assert decision.dx >= 0.0
    assert decision.direction_name not in ("W", "NW", "IDLE")


def test_never_rams_into_right_wall_even_when_swarmed_from_left() -> None:
    """Exact regression test for Wave 4 death screenshot: player pinned at right wall with 10 enemies to the left."""
    ai = ContextSteeringAI(SteeringConfig(mode="balanced"))
    state = _base_state()
    state.character_id = "mage"
    state.hp_ratio = 0.15
    state.arena = ArenaBounds(
        left=0.0,
        top=80.0,
        right=930.0,
        bottom=540.0,
        has_top_wall=True,
        has_right_wall=True,
    )
    # Player pinned at far-right wall (wall_right = 15px = 0.028H)
    state.player_x = 915.0
    state.player_y = 210.0
    # Dense swarm directly to the left and upper-left (just like Wave 4!)
    for ex, ey in (
        (860, 145),
        (885, 130),
        (835, 225),
        (855, 255),
        (845, 285),
        (795, 265),
    ):
        state.enemies.append(Entity(EntityKind.ENEMY, x=float(ex), y=float(ey), radius=18.0, area=1000.0))

    decision = ai.decide(state)
    # MUST NEVER press D (East) into the solid right wall or freeze IDLE!
    assert "d" not in decision.keys
    assert decision.dx <= 0.0
    assert decision.direction_name != "IDLE"
