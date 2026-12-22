from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from brotato_bot.hud_reader import CharacterIdentifier, get_character_profile, read_hp_ratio


def _make_hp_frame(fill_ratio: float, white_flash: bool = False) -> np.ndarray:
    w, h = 800, 450
    frame = np.full((h, w, 3), (100, 100, 100), dtype=np.uint8)
    # Brotato top-left HP bar: x in [16, 128], y in [14, 30]
    x1, x2, y1, y2 = 16, 128, 14, 30
    cv2.rectangle(frame, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), (10, 10, 12), -1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (38, 38, 42), -1)  # dark empty track
    fill_x = x1 + int(round((x2 - x1) * fill_ratio))
    color = (240, 240, 240) if white_flash else (25, 25, 220)
    if fill_x > x1:
        cv2.rectangle(frame, (x1, y1), (fill_x, y2), color, -1)
    return frame


def test_read_hp_ratio_measures_full_half_and_critical_hp() -> None:
    assert abs((read_hp_ratio(_make_hp_frame(1.0)) or 0.0) - 1.0) <= 0.05
    assert abs((read_hp_ratio(_make_hp_frame(0.55)) or 0.0) - 0.55) <= 0.08
    low = read_hp_ratio(_make_hp_frame(0.24, white_flash=True))
    assert low is not None and 0.16 <= low <= 0.34


def test_character_identifier_recognizes_inventory_character_icons() -> None:
    ident = CharacterIdentifier()
    assert len(ident._templates) >= 50

    for char_id, expected_style in (
        ("well_rounded", "balanced"),
        ("ranger", "ranged_kiter"),
        ("soldier", "soldier_stutter"),
        ("brawler", "melee_skirmisher"),
    ):
        icon_path = Path("assets/character_icons") / f"{char_id}.png"
        rgba = cv2.imread(str(icon_path), cv2.IMREAD_UNCHANGED)
        assert rgba is not None

        # Simulate Pause / Shop screen with '道具' slot at (240, 180)
        canvas = np.full((450, 800, 3), (24, 24, 28), dtype=np.uint8)
        slot_bg = np.array([46.0, 42.0, 36.0], dtype=np.float32)
        sz = 40
        resized = cv2.resize(rgba, (sz, sz), interpolation=cv2.INTER_AREA)
        a = resized[:, :, 3:4].astype(np.float32) / 255.0
        comp = np.clip(resized[:, :, :3].astype(np.float32) * a + slot_bg * (1.0 - a), 0, 255).astype(np.uint8)
        canvas[180 : 180 + sz, 240 : 240 + sz] = comp

        hit = ident.identify(canvas)
        assert hit is not None
        prof, corr = hit
        assert prof.char_id == char_id
        assert prof.style == expected_style
        assert corr >= 0.90
        assert get_character_profile(char_id).zh_name
