from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class EntityKind(str, Enum):
    BULLET = "bullet"
    SPAWN = "spawn"
    ENEMY = "enemy"
    MATERIAL = "material"
    CRATE = "crate"


@dataclass(slots=True)
class Entity:
    """Single-frame detected entity in scaled image pixel coordinates."""

    kind: EntityKind
    x: float
    y: float
    radius: float
    area: float
    vx: float = 0.0  # px / sec (populated by tracker)
    vy: float = 0.0  # px / sec (populated by tracker)
    track_id: int = -1
    age: int = 1
    subtype: str = "chaser"  # For enemies: "chaser", "charger", "ranged", "heavy"


@dataclass(slots=True)
class ArenaBounds:
    """Detected playable arena bounds in scaled image pixels."""

    left: float
    top: float
    right: float
    bottom: float
    has_left_wall: bool = False
    has_top_wall: bool = False
    has_right_wall: bool = False
    has_bottom_wall: bool = False


@dataclass
class PerceptionState:
    frame_width: int
    frame_height: int
    player_x: float
    player_y: float
    arena: ArenaBounds
    bullets: list[Entity] = field(default_factory=list)
    spawns: list[Entity] = field(default_factory=list)
    enemies: list[Entity] = field(default_factory=list)
    materials: list[Entity] = field(default_factory=list)
    crates: list[Entity] = field(default_factory=list)
    timestamp: float = 0.0
    in_combat: bool = True
    hp_ratio: float | None = None       # 0.0..1.0 measured from top-left HP bar
    character_id: str | None = None     # Auto-identified from inventory ('道具') panel


@dataclass
class DirectionScore:
    name: str
    dx: float
    dy: float
    keys: tuple[str, ...]
    danger: float
    interest: float
    total_score: float


@dataclass
class SteeringDecision:
    direction_name: str
    dx: float
    dy: float
    keys: tuple[str, ...]
    current_danger: float
    chosen_score: float
    reason: str
    direction_scores: list[DirectionScore] = field(default_factory=list)
    planned_path: list[tuple[float, float]] = field(default_factory=list)  # Screen-space (x, y) waypoints
