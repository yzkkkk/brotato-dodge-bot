from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True, slots=True)
class CharacterProfile:
    char_id: str
    zh_name: str
    style: str  # balanced | ranged_kiter | melee_skirmisher | evasion_specialist | loot_explorer | soldier_stutter
    enemy_dist_mul: float = 1.0
    loot_mul: float = 1.0
    fruit_mul: float = 1.0
    allow_stutter_fire: bool = False


_STYLE_PRESETS: dict[str, tuple[float, float, float, bool]] = {
    "balanced": (1.00, 1.00, 1.00, False),
    "ranged_kiter": (1.18, 0.95, 1.00, False),
    "melee_skirmisher": (0.84, 1.05, 1.15, False),
    "evasion_specialist": (1.28, 0.75, 1.25, False),
    "loot_explorer": (1.00, 1.35, 1.35, False),
    "soldier_stutter": (1.15, 0.80, 1.00, True),
}

# Official Brotato character Chinese names + optimal tactical style
_CHARACTER_META: dict[str, tuple[str, str]] = {
    "well_rounded": ("全能者", "balanced"),
    "brawler": ("格斗家", "melee_skirmisher"),
    "crazy": ("疯子", "melee_skirmisher"),
    "ranger": ("游侠", "ranged_kiter"),
    "mage": ("法师", "ranged_kiter"),
    "chunky": ("大壮", "melee_skirmisher"),
    "old": ("老人", "evasion_specialist"),
    "lucky": ("幸运星", "loot_explorer"),
    "mutant": ("变种人", "balanced"),
    "generalist": ("博学家", "balanced"),
    "loud": ("大嗓门", "ranged_kiter"),
    "multitasker": ("多面手", "ranged_kiter"),
    "wildling": ("野人", "melee_skirmisher"),
    "pacifist": ("和平主义者", "evasion_specialist"),
    "gladiator": ("角斗士", "melee_skirmisher"),
    "saver": ("守财奴", "loot_explorer"),
    "sick": ("病人", "evasion_specialist"),
    "farmer": ("农夫", "loot_explorer"),
    "ghost": ("幽灵", "evasion_specialist"),
    "speedy": ("飞毛腿", "evasion_specialist"),
    "entrepreneur": ("企业家", "loot_explorer"),
    "engineer": ("工程师", "balanced"),
    "explorer": ("探险家", "loot_explorer"),
    "doctor": ("医生", "balanced"),
    "hunter": ("猎人", "ranged_kiter"),
    "artificer": ("技工", "ranged_kiter"),
    "arms_dealer": ("军火商", "balanced"),
    "streamer": ("主播", "ranged_kiter"),
    "cyborg": ("赛博格", "ranged_kiter"),
    "glutton": ("暴食者", "loot_explorer"),
    "jack": ("杰克", "evasion_specialist"),
    "lich": ("巫妖", "balanced"),
    "apprentice": ("学徒", "ranged_kiter"),
    "cryptid": ("神秘生物", "evasion_specialist"),
    "fisherman": ("渔夫", "ranged_kiter"),
    "golem": ("傀儡", "melee_skirmisher"),
    "king": ("国王", "balanced"),
    "renegade": ("叛徒", "ranged_kiter"),
    "one_arm": ("独臂", "ranged_kiter"),
    "bull": ("公牛", "melee_skirmisher"),
    "soldier": ("士兵", "soldier_stutter"),
    "masochist": ("受虐狂", "melee_skirmisher"),
    "knight": ("骑士", "melee_skirmisher"),
    "demon": ("恶魔", "evasion_specialist"),
    "baby": ("婴儿", "balanced"),
    "vagabond": ("流浪汉", "balanced"),
    "technomage": ("科技法师", "ranged_kiter"),
    "vampire": ("吸血鬼", "melee_skirmisher"),
    "sailor": ("水手", "balanced"),
    "curious": ("好奇宝宝", "loot_explorer"),
    "builder": ("建造师", "ranged_kiter"),
    "captain": ("船长", "ranged_kiter"),
    "creature": ("造物", "balanced"),
    "chef": ("厨师", "balanced"),
    "druid": ("德鲁伊", "loot_explorer"),
    "dwarf": ("矮人", "melee_skirmisher"),
    "gangster": ("匪徒", "ranged_kiter"),
    "diver": ("潜水员", "melee_skirmisher"),
    "hiker": ("徒步者", "loot_explorer"),
    "buccaneer": ("海盗", "loot_explorer"),
    "ogre": ("食人魔", "melee_skirmisher"),
    "romantic": ("浪漫主义者", "balanced"),
    "beast_master": ("驯兽师", "balanced"),
    "caveman": ("穴居人", "melee_skirmisher"),
    "arsonist": ("纵火犯", "ranged_kiter"),
    "droid": ("机器人", "ranged_kiter"),
    "mad_scientist": ("疯狂科学家", "ranged_kiter"),
    "survivor": ("幸存者", "balanced"),
    "time_shifter": ("时空行者", "evasion_specialist"),
    "variant": ("变体", "balanced"),
    "veteran": ("老兵", "ranged_kiter"),
    "wounded": ("伤员", "evasion_specialist"),
}

DEFAULT_PROFILE = CharacterProfile("unknown", "默认角色", "balanced")


def get_character_profile(char_id: str | None) -> CharacterProfile:
    if not char_id:
        return DEFAULT_PROFILE
    cid = char_id.lower().strip()
    zh, style = _CHARACTER_META.get(cid, (cid, "balanced"))
    em, lm, fm, stutter = _STYLE_PRESETS[style]
    return CharacterProfile(cid, zh, style, em, lm, fm, stutter)


def read_hp_ratio(frame_bgr: np.ndarray, hsv: np.ndarray | None = None) -> float | None:
    """Measure the player's current HP fill fraction (0.0..1.0) from Brotato's top-left HP bar.

    Handles both vivid red fill and white hit-flash states; returns None if no HP bar is visible.
    """
    h, w = frame_bgr.shape[:2]
    if h < 120 or w < 200:
        return None
    if hsv is None:
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

    # Brotato top-left HP bar lives inside x in [0.004, 0.172], y in [0.022, 0.074]
    y1, y2 = int(h * 0.022), int(h * 0.074)
    x1, x2 = int(w * 0.004), int(w * 0.172)
    roi = hsv[y1:y2, x1:x2]
    if roi.size == 0:
        return None

    # Locate the actual inner bar horizontally by finding columns inside the framed HP track
    v_ch = roi[:, :, 2]
    s_ch = roi[:, :, 1]
    h_ch = roi[:, :, 0]

    # Filled HP pixels: bright crimson red OR bright white hit-flash
    is_red = ((h_ch <= 12) | (h_ch >= 168)) & (s_ch >= 105) & (v_ch >= 95)
    is_white_flash = (s_ch <= 28) & (v_ch >= 215)
    # Empty HP track pixels: dark charcoal gray (V ~ 25..65, low S)
    is_track = ((v_ch >= 20) & (v_ch <= 85) & (s_ch <= 45)) | is_red | is_white_flash

    col_is_bar = is_track.mean(axis=0) >= 0.42
    if not col_is_bar.any():
        return None

    xs = np.where(col_is_bar)[0]
    bx1, bx2 = int(xs[0]), int(xs[-1]) + 1
    bar_w = bx2 - bx1
    # A real Brotato HP bar spans roughly 8%..15% of frame width
    if bar_w < int(w * 0.07) or bar_w > int(w * 0.18):
        return None

    # Confirm the bar actually has either red/white fill OR is a valid dark HP track with top/bottom borders
    col_filled = (is_red[:, bx1:bx2] | is_white_flash[:, bx1:bx2]).mean(axis=0) >= 0.36
    # Verify at least a tiny bit of red/white OR dark track contrast exists so blank synthetic frames return None
    red_any = float(is_red[:, bx1:bx2].mean())
    white_any = float(is_white_flash[:, bx1:bx2].mean())
    if red_any < 0.015 and white_any < 0.04:
        return None

    # HP fills continuously from left to right: find rightmost filled column (robust to center "9 / 37" text!)
    filled_idx = np.where(col_filled)[0]
    if len(filled_idx) == 0:
        return 0.05
    # Use the 98th percentile / rightmost contiguous cluster end so a single digit pixel doesn't fake 100%
    # Count filled columns directly, plus fill across thin center text gaps (width <= 20% of bar)
    ratio = float(filled_idx[-1] + 1) / float(bar_w)
    # Guard against white HP text digits ("9 / 37") sitting in the middle of an empty bar:
    # A real filled bar is contiguous from column 0; scan from left allowing up to 4px text gaps!
    end_col = 0
    gap = 0
    for c in range(bar_w):
        if col_filled[c]:
            end_col = c + 1
            gap = 0
        else:
            gap += 1
            if gap > max(5, int(bar_w * 0.07)):
                break
    ratio = float(end_col) / float(bar_w)
    return float(np.clip(ratio, 0.02, 1.0))


class CharacterIdentifier:
    """Identifies the player's Brotato character from the Inventory ('道具') / Pause / Shop icon grid."""

    def __init__(self, icons_dir: str | Path | None = None) -> None:
        if icons_dir is None:
            icons_dir = Path(__file__).resolve().parents[2] / "assets" / "character_icons"
        self.icons_dir = Path(icons_dir)
        self._templates: list[tuple[str, np.ndarray, np.ndarray]] = []
        self._load_icons()

    def _load_icons(self) -> None:
        if not self.icons_dir.exists():
            return
        # Brotato inventory slot dark slate background (BGR)
        slot_bg = np.array([46.0, 42.0, 36.0], dtype=np.float32)
        for p in sorted(self.icons_dir.glob("*.png")):
            rgba = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
            if rgba is None or rgba.ndim != 3 or rgba.shape[2] < 4:
                continue
            alpha = rgba[:, :, 3:4].astype(np.float32) / 255.0
            if float(alpha.sum()) < 80.0:
                continue
            comp = np.clip(rgba[:, :, :3].astype(np.float32) * alpha + slot_bg * (1.0 - alpha), 0, 255).astype(np.uint8)
            self._templates.append((p.stem.lower(), comp, (rgba[:, :, 3] > 128).astype(np.uint8)))

    def identify(self, frame_bgr: np.ndarray, min_corr: float = 0.80) -> tuple[CharacterProfile, float] | None:
        """Scan the inventory/items ('道具') panel on Pause/Shop screens to identify the exact character."""
        if not self._templates:
            return None
        h, w = frame_bgr.shape[:2]
        if h < 180 or w < 320:
            return None

        # Covers '道具' (Items) grid in BOTH Pause Menu (center-left) and Shop (bottom-left/center)
        roi = frame_bgr[int(h * 0.16) : int(h * 0.88), int(w * 0.02) : int(w * 0.72)]
        rh, rw = roi.shape[:2]
        if rh < 40 or rw < 40:
            return None

        base_sz = max(20, int(round(h * 0.088)))
        scales = sorted({max(18, int(round(base_sz * s))) for s in (0.78, 0.92, 1.06, 1.22)})

        best_char: str | None = None
        best_score = -1.0

        for sz in scales:
            if rh <= sz + 2 or rw <= sz + 2:
                continue
            for char_id, comp, _alpha in self._templates:
                tpl = cv2.resize(comp, (sz, sz), interpolation=cv2.INTER_AREA)
                res = cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED)
                _mn, mx, _ml, _mxl = cv2.minMaxLoc(res)
                if not np.isfinite(mx):
                    continue
                val = float(mx)
                if val > best_score:
                    best_score = val
                    best_char = char_id

        if best_char is None or best_score < min_corr:
            return None
        return get_character_profile(best_char), best_score
