from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class WindowConfig:
    title_keywords: list[str] = field(default_factory=lambda: ["Brotato", "土豆兄弟"])
    require_focus: bool = True
    target_fps: int = 45
    capture_scale: float = 0.5


@dataclass
class HotkeyConfig:
    toggle_bot: str = "F8"
    toggle_mode: str = "F7"
    toggle_debug: str = "F6"
    quit: str = "F10"


@dataclass
class ControlConfig:
    enabled_on_start: bool = False
    manual_override_pause_sec: float = 0.0
    min_direction_hold_ms: int = 80


@dataclass
class VisionConfig:
    backend: str = "auto"  # "auto" (prefer YOLO if model exists), "yolo", or "hsv"
    yolo_model_path: str = "models/brotato_yolo11s.pt"
    yolo_conf: float = 0.30
    yolo_imgsz: int = 800

    void_max_v: int = 40
    void_max_s: int = 255

    red_lower_1: list[int] = field(default_factory=lambda: [0, 145, 130])
    red_upper_1: list[int] = field(default_factory=lambda: [11, 255, 255])
    red_lower_2: list[int] = field(default_factory=lambda: [168, 145, 130])
    red_upper_2: list[int] = field(default_factory=lambda: [179, 255, 255])

    enemy_lower: list[int] = field(default_factory=lambda: [115, 30, 30])
    enemy_upper: list[int] = field(default_factory=lambda: [168, 255, 235])

    material_lower: list[int] = field(default_factory=lambda: [42, 115, 110])
    material_upper: list[int] = field(default_factory=lambda: [85, 255, 255])

    crate_lower: list[int] = field(default_factory=lambda: [16, 135, 145])
    crate_upper: list[int] = field(default_factory=lambda: [35, 255, 255])

    bullet_min_area: float = 18.0
    bullet_max_area: float = 520.0
    bullet_min_circularity: float = 0.58

    spawn_min_area: float = 45.0
    spawn_max_area: float = 1600.0
    spawn_max_solidity: float = 0.72

    enemy_min_area: float = 70.0
    enemy_max_area: float = 18000.0

    material_min_area: float = 12.0
    material_max_area: float = 420.0

    crate_min_area: float = 55.0
    crate_max_area: float = 1800.0

    player_exclude_radius_ratio: float = 0.042


@dataclass
class TrackerConfig:
    max_match_distance_px: float = 55.0
    max_missed_frames: int = 3
    velocity_smoothing: float = 0.55


@dataclass
class SteeringConfig:
    mode: str = "balanced"
    player_speed_norm: float = 0.34
    lookahead_times: list[float] = field(default_factory=lambda: [0.08, 0.18, 0.30])

    bullet_weight: float = 9.5
    bullet_safe_dist: float = 0.14
    bullet_path_bonus: float = 2.2

    enemy_weight: float = 5.5
    enemy_safe_dist: float = 0.22
    enemy_panic_dist: float = 0.10

    spawn_weight: float = 3.8
    spawn_safe_dist: float = 0.15

    wall_weight: float = 7.0
    wall_margin: float = 0.21
    corner_escape_weight: float = 3.6

    crowd_cone_weight: float = 1.6
    center_pull_weight: float = 0.35

    material_weight: float = 2.5
    crate_weight: float = 3.8
    pickup_max_dist: float = 0.42
    pickup_danger_suppress: float = 2.2

    inertia_bonus: float = 0.58
    idle_danger_threshold: float = 0.22


@dataclass
class BotConfig:
    window: WindowConfig = field(default_factory=WindowConfig)
    hotkeys: HotkeyConfig = field(default_factory=HotkeyConfig)
    control: ControlConfig = field(default_factory=ControlConfig)
    hud_masks: list[list[float]] = field(
        default_factory=lambda: [
            [0.00, 0.00, 0.22, 0.25],
            [0.38, 0.00, 0.62, 0.14],
            [0.90, 0.00, 1.00, 0.09],
        ]
    )
    vision: VisionConfig = field(default_factory=VisionConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    steering: SteeringConfig = field(default_factory=SteeringConfig)


def _merge_dataclass(instance: Any, data: dict[str, Any] | None) -> None:
    if not data:
        return
    for key, value in data.items():
        if hasattr(instance, key):
            setattr(instance, key, value)


def load_config(path: str | Path | None = None) -> BotConfig:
    cfg = BotConfig()
    if path is None:
        return cfg
    cfg_path = Path(path)
    if not cfg_path.exists():
        return cfg
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    _merge_dataclass(cfg.window, raw.get("window"))
    _merge_dataclass(cfg.hotkeys, raw.get("hotkeys"))
    _merge_dataclass(cfg.control, raw.get("control"))
    if "hud_masks" in raw and isinstance(raw["hud_masks"], list):
        cfg.hud_masks = raw["hud_masks"]
    _merge_dataclass(cfg.vision, raw.get("vision"))
    _merge_dataclass(cfg.tracker, raw.get("tracker"))
    _merge_dataclass(cfg.steering, raw.get("steering"))
    return cfg


def save_vision_config(path: str | Path, vision: VisionConfig) -> None:
    cfg_path = Path(path)
    raw: dict[str, Any] = {}
    if cfg_path.exists():
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    v_dict = raw.get("vision", {}) or {}
    for key in (
        "red_lower_1",
        "red_upper_1",
        "red_lower_2",
        "red_upper_2",
        "enemy_lower",
        "enemy_upper",
        "material_lower",
        "material_upper",
        "crate_lower",
        "crate_upper",
        "void_max_v",
        "void_max_s",
    ):
        v_dict[key] = getattr(vision, key)
    raw["vision"] = v_dict
    cfg_path.write_text(
        yaml.safe_dump(raw, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
