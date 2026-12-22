from __future__ import annotations

import math
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
SPRITES_DIR = ROOT / "sprites"
DATASET_DIR = ROOT / "dataset_v3"

# 9 tactical classes (distinguishing Brotato's 4 distinct monster archetypes!)
CLASS_NAMES = [
    "player",         # 0
    "enemy_chaser",   # 1 - swarm / basic chasers (baby_alien, chaser, fly, pursuer, etc.)
    "enemy_charger",  # 2 - dash / charge enemies (charger, horned_charger, slasher, rhino, croc, mantis)
    "enemy_ranged",   # 3 - bullet-shooting enemies (spitter, lamprey, invoker, monk, gargoyle, etc.)
    "enemy_heavy",    # 4 - bruisers / elites / bosses / spawners / buffers / healers
    "bullet",         # 5 - enemy glowing crimson projectiles
    "spawn",          # 6 - crimson red X spawn warnings
    "material",       # 7 - neon green materials
    "crate",          # 8 - healing fruits & item crates
]

# Higher-resolution 16:9 canvas for crisp small-object & dressed-potato detail
W, H = 800, 450
SCALE_RATIO = H / 360.0  # 1.25x relative to 640x360


def classify_enemy_archetype(filename: str) -> int:
    """Map official Brotato enemy sprite filenames to tactical archetype class ID (1..4)."""
    n = filename.lower()
    # 2: Chargers / Dashers / Slashers (require perpendicular sidestep anticipation!)
    if any(
        k in n
        for k in (
            "charger",
            "slasher",
            "rhino",
            "croc",
            "mantis",
            "boar",
            "shark",
            "swordfish",
            "raptor",
            "carnotaurus",
        )
    ):
        if "egg" not in n:
            return 2
    # 3: Ranged Spitters / Shooters (require lateral strafing anticipation!)
    if any(
        k in n
        for k in (
            "spitter",
            "lamprey",
            "invoker",
            "monk",
            "gargoyle",
            "shooter",
            "anemone",
            "jellyfish",
            "urchin",
            "spitting",
            "archer",
            "mage",
        )
    ):
        return 3
    # 4: Heavy Bruisers / Elites / Bosses / Spawners / Buffers / Healers (wide avoidance berth!)
    if any(
        k in n
        for k in (
            "bruiser",
            "boss",
            "elite",
            "colossus",
            "butcher",
            "mom",
            "predator",
            "spawner",
            "buffer",
            "healer",
            "egg",
            "tank",
            "golem",
            "whale",
            "kraken",
            "leviathan",
            "trex",
            "mammoth",
        )
    ):
        return 4
    # 1: Standard swarm / chaser aliens (baby_alien, pursuer, chaser, fly, fin, helmet, junkie, etc.)
    return 1


def _load_rgba_list(subdir: str) -> list[tuple[str, Image.Image]]:
    d = SPRITES_DIR / subdir
    if not d.exists():
        return []
    out: list[tuple[str, Image.Image]] = []
    for p in sorted(d.glob("*.png")):
        try:
            out.append((p.name.lower(), Image.open(p).convert("RGBA")))
        except Exception:
            pass
    return out


def _tint_red_spawn(sprite: Image.Image) -> Image.Image:
    arr = np.asarray(sprite, dtype=np.float32)
    arr[:, :, 0] = np.clip(arr[:, :, 0] * 0.96, 0, 255)
    arr[:, :, 1] = np.clip(arr[:, :, 1] * 0.16, 0, 255)
    arr[:, :, 2] = np.clip(arr[:, :, 2] * 0.16, 0, 255)
    return Image.fromarray(arr.astype(np.uint8), "RGBA")


_ASSETS: dict[str, list[tuple[str, Image.Image]]] = {}
_ENEMIES_BY_CLS: dict[int, list[tuple[str, Image.Image]]] = {}


def _init_worker() -> None:
    global _ASSETS, _ENEMIES_BY_CLS
    _ASSETS = {
        "player_base": _load_rgba_list("player_base"),
        "player_legs": _load_rgba_list("player_legs"),
        "player_appearances": _load_rgba_list("player_appearances"),
        "item_cosmetics": _load_rgba_list("item_cosmetics"),
        "enemies": _load_rgba_list("enemies"),
        "spawns": [(n, _tint_red_spawn(im)) for n, im in _load_rgba_list("spawns")],
        "materials": _load_rgba_list("materials"),
        "crates": _load_rgba_list("crates"),
        "weapons": _load_rgba_list("weapons"),
        "player_projectiles": _load_rgba_list("player_projectiles"),
        "trees": _load_rgba_list("trees"),
        "turrets": _load_rgba_list("turrets"),
    }
    _ENEMIES_BY_CLS = {1: [], 2: [], 3: [], 4: []}
    for name, im in _ASSETS["enemies"]:
        cid = classify_enemy_archetype(name)
        _ENEMIES_BY_CLS[cid].append((name, im))


def _paste_rgba(
    canvas: np.ndarray,
    sprite: Image.Image,
    cx: float,
    cy: float,
    *,
    scale: float = 1.0,
    angle: float = 0.0,
    flip_x: bool = False,
    alpha_mul: float = 1.0,
) -> tuple[int, int, int, int] | None:
    im = sprite
    if flip_x:
        im = im.transpose(Image.FLIP_LEFT_RIGHT)
    if abs(scale - 1.0) > 1e-3:
        nw = max(4, int(round(im.width * scale)))
        nh = max(4, int(round(im.height * scale)))
        im = im.resize((nw, nh), Image.Resampling.BILINEAR)
    if abs(angle) > 1.0:
        im = im.rotate(angle, resample=Image.Resampling.BILINEAR, expand=True)

    arr = np.asarray(im, dtype=np.uint8)
    sh, sw = arr.shape[:2]
    x1 = int(round(cx - sw * 0.5))
    y1 = int(round(cy - sh * 0.5))
    x2 = x1 + sw
    y2 = y1 + sh

    cx1, cy1 = max(0, x1), max(0, y1)
    cx2, cy2 = min(canvas.shape[1], x2), min(canvas.shape[0], y2)
    if cx2 <= cx1 or cy2 <= cy1:
        return None

    sx1, sy1 = cx1 - x1, cy1 - y1
    sx2, sy2 = sx1 + (cx2 - cx1), sy1 + (cy2 - cy1)
    patch = arr[sy1:sy2, sx1:sx2]
    alpha = (patch[:, :, 3].astype(np.float32) / 255.0) * alpha_mul
    if alpha.max() < 0.08:
        return None

    ys, xs = np.where(alpha > 0.18)
    if len(xs) < 4:
        return None
    bx1 = cx1 + int(xs.min())
    by1 = cy1 + int(ys.min())
    bx2 = cx1 + int(xs.max()) + 1
    by2 = cy1 + int(ys.max()) + 1

    fg_bgr = patch[:, :, [2, 1, 0]].astype(np.float32)
    bg_bgr = canvas[cy1:cy2, cx1:cx2].astype(np.float32)
    a3 = alpha[:, :, None]
    canvas[cy1:cy2, cx1:cx2] = np.clip(fg_bgr * a3 + bg_bgr * (1.0 - a3), 0, 255).astype(np.uint8)
    return bx1, by1, bx2, by2


def _build_dressed_player(rng: random.Random) -> Image.Image:
    """Compose realistic early-to-late-wave Brotato player (0 to 7 stacked cosmetics!)."""
    base = _ASSETS["player_base"][0][1].copy()

    if _ASSETS["player_legs"]:
        legs = _ASSETS["player_legs"][0][1]
        lx = (base.width - legs.width) // 2
        ly = min(base.height - legs.height, int(base.height * 0.62))
        leg_layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
        leg_layer.paste(legs, (lx, ly), legs)
        leg_layer.alpha_composite(base)
        base = leg_layer

    # 20% non-white character skins
    if rng.random() < 0.20:
        arr = np.asarray(base, dtype=np.float32)
        tint = np.array(
            [rng.uniform(0.55, 1.15), rng.uniform(0.55, 1.15), rng.uniform(0.55, 1.15)],
            dtype=np.float32,
        )
        mask = (arr[:, :, 3] > 20) & (arr[:, :, :3].mean(axis=2) > 90)
        arr[mask, :3] = np.clip(arr[mask, :3] * tint, 0, 255)
        base = Image.fromarray(arr.astype(np.uint8), "RGBA")

    # 45% add character appearance layer
    apps = _ASSETS["player_appearances"]
    if apps and rng.random() < 0.45:
        _, layer = rng.choice(apps)
        if layer.size == base.size:
            base.alpha_composite(layer)

    # Late-wave heavy cosmetic stacking (Wave 1: 0-1 items; Wave 8-20: 3-7 stacked hats/glasses/beards/bandanas!)
    cosmetics = _ASSETS["item_cosmetics"]
    if cosmetics and rng.random() < 0.85:
        n_cos = rng.choices([1, 2, 3, 4, 5, 6, 7], weights=[0.12, 0.16, 0.20, 0.20, 0.14, 0.10, 0.08], k=1)[0]
        for _, item in rng.sample(cosmetics, k=min(n_cos, len(cosmetics))):
            if item.size == base.size:
                base.alpha_composite(item)

    bbox = base.getbbox()
    if bbox is not None:
        base = base.crop(bbox)
    return base


def _draw_glowing_enemy_bullet(
    canvas: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    rng: random.Random,
) -> tuple[int, int, int, int] | None:
    r_outer = max(6, int(round(radius * 1.48)))
    r_mid = max(5, int(round(radius)))
    r_core = max(2, int(round(radius * 0.56)))
    ix, iy = int(round(cx)), int(round(cy))
    if ix < r_mid or iy < r_mid or ix >= W - r_mid or iy >= H - r_mid:
        return None

    x1, y1 = max(0, ix - r_outer - 2), max(0, iy - r_outer - 2)
    x2, y2 = min(W, ix + r_outer + 3), min(H, iy + r_outer + 3)
    yy, xx = np.ogrid[y1:y2, x1:x2]
    dist = np.sqrt((xx - ix) ** 2 + (yy - iy) ** 2)

    roi = canvas[y1:y2, x1:x2].astype(np.float32)
    halo = np.clip(1.0 - dist / max(float(r_outer), 1.0), 0.0, 1.0) ** 1.4
    glow_bgr = np.array([rng.uniform(20, 45), rng.uniform(10, 30), 255.0], dtype=np.float32)
    roi = roi * (1.0 - halo[:, :, None] * 0.85) + glow_bgr * (halo[:, :, None] * 0.85)
    canvas[y1:y2, x1:x2] = np.clip(roi, 0, 255).astype(np.uint8)

    cv2.circle(canvas, (ix, iy), r_mid, (rng.randint(25, 45), rng.randint(15, 35), 250), -1, cv2.LINE_AA)
    cv2.circle(canvas, (ix, iy), r_core, (rng.randint(215, 245), rng.randint(215, 245), 255), -1, cv2.LINE_AA)
    return max(0, ix - r_mid - 1), max(0, iy - r_mid - 1), min(W, ix + r_mid + 2), min(H, iy + r_mid + 2)


def _draw_death_puff_distractor(canvas: np.ndarray, cx: float, cy: float, rng: random.Random) -> None:
    ix, iy = int(round(cx)), int(round(cy))
    for _ in range(rng.randint(3, 5)):
        ox = ix + rng.randint(-9, 9)
        oy = iy + rng.randint(-8, 8)
        cv2.circle(canvas, (ox, oy), rng.randint(6, 12), (242, 245, 248), -1, cv2.LINE_AA)
    for _ in range(rng.randint(2, 4)):
        ang = rng.uniform(0, 2 * math.pi)
        length = rng.uniform(14, 24)
        p1 = (int(ix + math.cos(ang) * length), int(iy + math.sin(ang) * length))
        p2 = (int(ix - math.cos(ang) * length * 0.6), int(iy - math.sin(ang) * length * 0.6))
        cv2.line(canvas, p1, p2, (15, 15, 18), 4, cv2.LINE_AA)
        cv2.line(canvas, p1, p2, (245, 248, 250), 2, cv2.LINE_AA)
    if rng.random() < 0.65:
        cv2.circle(canvas, (ix, iy), rng.randint(2, 5), (25, 25, 195), -1, cv2.LINE_AA)


def _draw_damage_numbers(canvas: np.ndarray, positions: list[tuple[float, float]], rng: random.Random) -> None:
    for tx, ty in positions:
        for _ in range(rng.randint(2, 7)):
            ox = int(tx + rng.uniform(-28, 28))
            oy = int(ty + rng.uniform(-22, 22))
            txt = rng.choice([str(rng.randint(3, 9)), str(rng.randint(10, 99)), str(rng.randint(100, 350)), "X2"])
            col = rng.choice([(245, 245, 245), (245, 245, 245), (245, 245, 245), (70, 235, 250), (70, 235, 95)])
            cv2.putText(canvas, txt, (ox, oy), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (12, 12, 12), 3, cv2.LINE_AA)
            cv2.putText(canvas, txt, (ox, oy), cv2.FONT_HERSHEY_SIMPLEX, 0.50, col, 1, cv2.LINE_AA)


def _render_floor_and_walls(rng: random.Random) -> tuple[np.ndarray, int, int, int, int]:
    palettes = [
        (100, 100, 100),  # Classic gray
        (104, 101, 114),  # Wave 6-9 warm brown-gray
        (96, 98, 102),
        (112, 92, 82),    # Abyss
        (82, 96, 86),     # Jungle
    ]
    base_bgr = rng.choices(palettes, weights=[0.35, 0.40, 0.10, 0.08, 0.07], k=1)[0]
    jitter = rng.randint(-8, 8)
    canvas = np.full(
        (H, W, 3),
        (
            int(np.clip(base_bgr[0] + jitter, 65, 130)),
            int(np.clip(base_bgr[1] + jitter, 65, 130)),
            int(np.clip(base_bgr[2] + jitter, 65, 130)),
        ),
        dtype=np.uint8,
    )
    rng_np = np.random.default_rng(rng.randint(0, 2**31 - 1))
    canvas = np.clip(canvas.astype(np.int16) + rng_np.integers(-2, 3, canvas.shape), 0, 255).astype(np.uint8)

    for _ in range(rng.randint(65, 150)):
        px, py = rng.randint(0, W - 1), rng.randint(0, H - 1)
        r = rng.randint(1, 5)
        if rng.random() < 0.70:
            col = (rng.randint(40, 72), rng.randint(42, 74), rng.randint(44, 76))
        else:
            col = (rng.randint(95, 130), rng.randint(145, 185), rng.randint(160, 200))
        cv2.ellipse(canvas, (px, py), (r, max(1, r - rng.randint(0, 1))), rng.randint(0, 180), 0, 360, col, -1)
        if r >= 3 and rng.random() < 0.5:
            cv2.ellipse(canvas, (px, py), (r, max(1, r - 1)), 0, 0, 360, (25, 25, 28), 1)

    left, top, right, bottom = 0, 0, W, H
    void_bgr = (rng.randint(10, 24), rng.randint(14, 28), rng.randint(0, 8))
    if rng.random() < 0.62:
        h_wall = rng.choice(["none", "left", "right"])
        v_wall = rng.choice(["none", "top", "bottom"])
        if h_wall == "none" and v_wall == "none":
            v_wall = rng.choice(["top", "bottom"])

        def _jagged_band(length: int, depth: int) -> np.ndarray:
            xs = np.linspace(0, length, max(24, length // 8))
            ys = depth + np.sin(xs * 0.20 + rng.random() * 6) * 3.5 + np.array([rng.randint(-4, 4) for _ in xs])
            return np.interp(np.arange(length), xs, ys).astype(int)

        if h_wall == "left":
            d = rng.randint(10, 110)
            left = d
            prof = _jagged_band(H, d)
            for y in range(H):
                canvas[y, : max(1, prof[y])] = void_bgr
        elif h_wall == "right":
            d = rng.randint(10, 110)
            right = W - d
            prof = _jagged_band(H, d)
            for y in range(H):
                canvas[y, max(0, W - prof[y]) :] = void_bgr

        if v_wall == "top":
            d = rng.randint(40, 105)
            top = d
            prof = _jagged_band(W, d)
            for x in range(W):
                canvas[: max(1, prof[x]), x] = void_bgr
        elif v_wall == "bottom":
            d = rng.randint(8, 90)
            bottom = H - d
            prof = _jagged_band(W, d)
            for x in range(W):
                canvas[max(0, H - prof[x]) :, x] = void_bgr

    return canvas, left, top, right, bottom


def _draw_brotato_hud(canvas: np.ndarray, rng: random.Random) -> None:
    hp_ratio = rng.uniform(0.15, 1.0)
    cv2.rectangle(canvas, (12, 14), (135, 32), (25, 25, 28), -1)
    cv2.rectangle(canvas, (14, 16), (14 + int(119 * hp_ratio), 30), (25, 25, 210), -1)
    cv2.rectangle(canvas, (12, 14), (135, 32), (12, 12, 15), 1)

    xp_ratio = rng.uniform(0.05, 0.95)
    cv2.rectangle(canvas, (12, 37), (135, 50), (35, 35, 38), -1)
    cv2.rectangle(canvas, (14, 39), (14 + int(119 * xp_ratio), 48), (45, 215, 55), -1)

    cv2.circle(canvas, (22, 70), 7, (50, 225, 65), -1)
    cv2.circle(canvas, (22, 70), 7, (15, 35, 15), 1)
    cv2.putText(canvas, str(rng.randint(5, 350)), (36, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.circle(canvas, (22, 95), 7, (95, 130, 140), -1)
    cv2.putText(canvas, str(rng.randint(0, 150)), (36, 101), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (235, 235, 235), 1, cv2.LINE_AA)

    timer_str = str(rng.randint(1, 60))
    cv2.putText(canvas, f"W{rng.randint(1, 20)}", (W // 2 - 20, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (15, 15, 15), 3, cv2.LINE_AA)
    cv2.putText(canvas, f"W{rng.randint(1, 20)}", (W // 2 - 20, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (245, 245, 245), 1, cv2.LINE_AA)
    cv2.putText(canvas, timer_str, (W // 2 - 16, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.80, (15, 15, 15), 3, cv2.LINE_AA)
    cv2.putText(canvas, timer_str, (W // 2 - 16, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.80, (245, 245, 245), 2, cv2.LINE_AA)


def _render_hard_negative(rng: random.Random) -> np.ndarray:
    kind = rng.choice(["pause", "shop", "colorful"])
    if kind == "pause":
        canvas, _, _, _, _ = _render_floor_and_walls(rng)
        canvas = (canvas.astype(np.float32) * rng.uniform(0.22, 0.36)).astype(np.uint8)
        for i in range(6):
            y = 95 + i * 42
            bg = (225, 225, 225) if i == 0 else (18, 18, 22)
            cv2.rectangle(canvas, (28, y), (230, y + 30), bg, -1)
        cv2.rectangle(canvas, (570, 55), (785, 430), (16, 16, 20), -1)
        for i in range(14):
            y = 85 + i * 24
            col = rng.choice([(40, 220, 60), (40, 40, 230), (200, 60, 190), (40, 200, 240)])
            cv2.circle(canvas, (590, y), 5, col, -1)
            cv2.rectangle(canvas, (605, y - 4), (690, y + 4), (180, 180, 185), -1)
        return canvas
    elif kind == "shop":
        canvas = np.full((H, W, 3), (24, 24, 28), dtype=np.uint8)
        for i in range(4):
            x = 24 + i * 138
            cv2.rectangle(canvas, (x, 70), (x + 124, 245), (38, 40, 48), -1)
            cv2.rectangle(canvas, (x, 70), (x + 124, 245), (90, 95, 110), 1)
        cv2.rectangle(canvas, (580, 50), (780, 430), (18, 18, 22), -1)
        cv2.rectangle(canvas, (580, 388), (780, 430), (235, 235, 235), -1)
        return canvas
    else:
        rng_np = np.random.default_rng(rng.randint(0, 2**31 - 1))
        small = rng_np.integers(0, 255, (18, 32, 3), dtype=np.uint8)
        canvas = cv2.resize(small, (W, H), interpolation=cv2.INTER_CUBIC)
        for _ in range(14):
            cv2.circle(
                canvas,
                (rng.randint(0, W), rng.randint(0, H)),
                rng.randint(12, 55),
                (rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255)),
                -1,
            )
        return canvas


def _add_yolo_box(labels: list[str], cls_id: int, bbox: tuple[int, int, int, int] | None) -> None:
    if bbox is None:
        return
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    if bw < 6 or bh < 6:
        return
    xc = ((x1 + x2) * 0.5) / W
    yc = ((y1 + y2) * 0.5) / H
    wn, hn = bw / W, bh / H
    if wn <= 0.004 or hn <= 0.004:
        return
    labels.append(f"{cls_id} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")


def _pick_enemy(rng: random.Random, cls_id: int) -> tuple[str, Image.Image]:
    pool = _ENEMIES_BY_CLS[cls_id]
    crash = [e for e in pool if "crash_zone" in e[0]]
    if crash and rng.random() < 0.78:
        return rng.choice(crash)
    return rng.choice(pool)


def _generate_one(task: tuple[int, str, int]) -> None:
    idx, split, seed = task
    rng = random.Random(seed)
    labels: list[str] = []

    if rng.random() < 0.04:
        canvas = _render_hard_negative(rng)
    else:
        canvas, left, top, right, bottom = _render_floor_and_walls(rng)
        pad = 20
        play_x1 = max(pad, left + pad)
        play_x2 = min(W - pad, right - pad)
        play_y1 = max(pad, top + pad)
        play_y2 = min(H - pad, bottom - pad)

        # 1. Player position (centered on unclamped axes, anywhere including extreme corners on clamped axes!)
        if left > 0 and right == W:
            px = rng.uniform(play_x1 + 12, W * 0.52)
        elif right < W and left == 0:
            px = rng.uniform(W * 0.48, play_x2 - 12)
        else:
            px = W * 0.5 + rng.uniform(-8, 8)

        if top > 0 and bottom == H:
            py = rng.uniform(play_y1 + 12, H * 0.52)
        elif bottom < H and top == 0:
            py = rng.uniform(H * 0.48, play_y2 - 12)
        else:
            py = H * 0.5 + rng.uniform(-8, 8)

        # 2. Trees & Turrets (UNLABELED!)
        for _ in range(rng.randint(0, 3)):
            if _ASSETS["trees"]:
                _, spr = rng.choice(_ASSETS["trees"])
                _paste_rgba(
                    canvas,
                    spr,
                    rng.uniform(play_x1, play_x2),
                    rng.uniform(play_y1, play_y2),
                    scale=rng.uniform(0.22, 0.30) * SCALE_RATIO,
                    flip_x=rng.random() < 0.5,
                )
        for _ in range(rng.randint(0, 2)):
            if _ASSETS["turrets"]:
                _, spr = rng.choice(_ASSETS["turrets"])
                _paste_rgba(
                    canvas,
                    spr,
                    rng.uniform(play_x1, play_x2),
                    rng.uniform(play_y1, play_y2),
                    scale=rng.uniform(0.17, 0.24) * SCALE_RATIO,
                    flip_x=rng.random() < 0.5,
                )

        # 3. Materials (class 7) — dense realistic Wave 6-15 piles!
        mats = _ASSETS["materials"]
        if mats:
            n_mats = rng.randint(4, 24)
            clusters = [(rng.uniform(play_x1, play_x2), rng.uniform(play_y1, play_y2)) for _ in range(2)]
            for _ in range(n_mats):
                if rng.random() < 0.65:
                    ccx, ccy = rng.choice(clusters)
                    mx = float(np.clip(ccx + rng.gauss(0, 38), play_x1, play_x2))
                    my = float(np.clip(ccy + rng.gauss(0, 30), play_y1, play_y2))
                else:
                    mx, my = rng.uniform(play_x1, play_x2), rng.uniform(play_y1, play_y2)
                if math.hypot(mx - px, my - py) < 20 or (mx < 145 and my < 115):
                    continue
                _, spr = rng.choice(mats)
                bbox = _paste_rgba(
                    canvas, spr, mx, my, scale=rng.uniform(0.15, 0.22) * SCALE_RATIO, angle=rng.uniform(-25, 25)
                )
                _add_yolo_box(labels, 7, bbox)

        # 4. Crates & healing fruits (class 8)
        crates = _ASSETS["crates"]
        if crates:
            for _ in range(rng.randint(0, 5)):
                cx, cy = rng.uniform(play_x1, play_x2), rng.uniform(play_y1, play_y2)
                if math.hypot(cx - px, cy - py) < 26 or (cx < 145 and cy < 115):
                    continue
                _, spr = rng.choice(crates)
                bbox = _paste_rgba(canvas, spr, cx, cy, scale=rng.uniform(0.20, 0.28) * SCALE_RATIO)
                _add_yolo_box(labels, 8, bbox)

        # 5. Spawn warning crosses (class 6)
        spawns = _ASSETS["spawns"]
        if spawns:
            for _ in range(rng.randint(0, 8)):
                sx, sy = rng.uniform(play_x1, play_x2), rng.uniform(play_y1, play_y2)
                if sx < 145 and sy < 115:
                    continue
                _, spr = spawns[0]
                bbox = _paste_rgba(
                    canvas,
                    spr,
                    sx,
                    sy,
                    scale=rng.uniform(0.10, 0.16) * SCALE_RATIO,
                    alpha_mul=rng.uniform(0.55, 1.0),
                )
                _add_yolo_box(labels, 6, bbox)

        # 6. Multi-archetype Enemies (classes 1..4) — realistic Wave 1-20 density (up to 24 monsters!)
        enemy_centers: list[tuple[float, float]] = []
        n_enemies = rng.randint(4, 24)
        # Ensure balanced exposure across all 4 archetypes while matching real wave composition
        archetype_weights = [0.42, 0.20, 0.18, 0.20]  # chaser, charger, ranged, heavy
        wave_species: list[tuple[int, str, Image.Image]] = []
        for _ in range(rng.randint(3, 5)):
            cid = rng.choices([1, 2, 3, 4], weights=archetype_weights, k=1)[0]
            ename, espr = _pick_enemy(rng, cid)
            wave_species.append((cid, ename, espr))

        swarm_pt = (rng.uniform(play_x1, play_x2), rng.uniform(play_y1, play_y2))
        for i in range(n_enemies):
            cid, ename, espr = rng.choice(wave_species)
            if i < 7 and rng.random() < 0.60:
                ex = float(np.clip(swarm_pt[0] + rng.gauss(0, 34), play_x1, play_x2))
                ey = float(np.clip(swarm_pt[1] + rng.gauss(0, 26), play_y1, play_y2))
            else:
                ex = rng.uniform(play_x1, play_x2)
                ey = rng.uniform(play_y1, play_y2)
            # Allow close-range enemies right near player (~34px) just like Wave 9 chaos!
            if math.hypot(ex - px, ey - py) < 34:
                continue
            if ex < 145 and ey < 115:
                continue
            is_big = cid == 4 or ("boss" in ename) or ("elite" in ename)
            sc = (rng.uniform(0.24, 0.35) if is_big else rng.uniform(0.19, 0.27)) * SCALE_RATIO
            bbox = _paste_rgba(canvas, espr, ex, ey, scale=sc, flip_x=rng.random() < 0.5)
            _add_yolo_box(labels, cid, bbox)
            enemy_centers.append((ex, ey))

        # 7. Player potato (class 0) + 1..6 tightly-hugging weapons (vertical/parallel SMGs, melee, etc.)
        #    KEY FIX: Label player box with consistent torso+collar footprint so even heavily-dressed
        #    Wave-9 potatoes surrounded by 6 SMGs & damage numbers are unmistakable to YOLO!
        weapons = _ASSETS["weapons"]
        n_weap = rng.choices([1, 2, 3, 4, 5, 6], weights=[0.05, 0.08, 0.09, 0.22, 0.22, 0.34], k=1)[0] if weapons else 0
        weap_specs: list[tuple[Image.Image, float, float, float, float]] = []
        if weapons and n_weap > 0:
            build_pool = [rng.choice(weapons)] if rng.random() < 0.78 else rng.sample(weapons, k=min(3, len(weapons)))
            shared_aim = rng.choice([rng.uniform(-180, 180), rng.uniform(70, 110), rng.uniform(-110, -70)])
            base_ang = rng.uniform(0, 2 * math.pi)
            for k in range(n_weap):
                ang = base_ang + (2 * math.pi * k / n_weap) + rng.uniform(-0.20, 0.20)
                # Tight realistic Brotato hug radius (matches 4-6 SMGs hugging potato in Waves 6-9)
                rad = rng.uniform(11.0, 21.0) * SCALE_RATIO
                wx = px + math.cos(ang) * rad
                wy = py + math.sin(ang) * rad * 0.85
                _, wspr = rng.choice(build_pool)
                w_angle = shared_aim + rng.uniform(-22, 22) if rng.random() < 0.82 else rng.uniform(-180, 180)
                weap_specs.append((wspr, wx, wy, rng.uniform(0.17, 0.24) * SCALE_RATIO, w_angle))

        mid_w = len(weap_specs) // 2
        for wspr, wx, wy, wsc, wang in weap_specs[:mid_w]:
            _paste_rgba(canvas, wspr, wx, wy, scale=wsc, angle=wang)

        player_img = _build_dressed_player(rng)
        p_scale = rng.uniform(0.21, 0.27) * SCALE_RATIO
        p_bbox = _paste_rgba(canvas, player_img, px, py, scale=p_scale, flip_x=rng.random() < 0.5)
        if p_bbox is not None:
            # Ensure player bbox cleanly frames the potato + immediate inner collar (centered on px, py)
            px1, py1, px2, py2 = p_bbox
            min_half = int(round(14 * SCALE_RATIO))
            px1 = max(0, min(px1, int(px) - min_half))
            py1 = max(0, min(py1, int(py) - min_half))
            px2 = min(W, max(px2, int(px) + min_half))
            py2 = min(H, max(py2, int(py) + min_half))
            _add_yolo_box(labels, 0, (px1, py1, px2, py2))

        for wspr, wx, wy, wsc, wang in weap_specs[mid_w:]:
            _paste_rgba(canvas, wspr, wx, wy, scale=wsc, angle=wang)
            if rng.random() < 0.28:
                fx_x, fx_y = int(wx + rng.uniform(-9, 9)), int(wy + rng.uniform(-9, 9))
                cv2.circle(canvas, (fx_x, fx_y), rng.randint(7, 14), (105, 240, 255), -1, cv2.LINE_AA)
                cv2.circle(canvas, (fx_x, fx_y), rng.randint(3, 7), (235, 250, 255), -1, cv2.LINE_AA)

        # 22% chance of partial white death smoke edge grazing near player (Wave 9 close-combat chaos!)
        # while the 4-6 guns remain visible around the potato — never drawn without guns!
        if n_weap >= 4 and rng.random() < 0.22:
            sx_p = int(px + rng.choice([-1, 1]) * rng.uniform(10, 20))
            sy_p = int(py + rng.uniform(-12, 14))
            cv2.circle(canvas, (sx_p, sy_p), rng.randint(6, 11), (240, 242, 245), -1, cv2.LINE_AA)

        # Occasional floating pet/drone near player (UNLABELED distractor like Wave 8-9!)
        if _ASSETS["turrets"] and rng.random() < 0.35:
            _, pet = rng.choice(_ASSETS["turrets"])
            pet_ang = rng.uniform(0, 2 * math.pi)
            _paste_rgba(
                canvas,
                pet,
                px + math.cos(pet_ang) * 34 * SCALE_RATIO,
                py + math.sin(pet_ang) * 30 * SCALE_RATIO,
                scale=rng.uniform(0.11, 0.16) * SCALE_RATIO,
            )

        # 8. Player projectiles & white comic death puffs (UNLABELED!)
        p_projs = _ASSETS["player_projectiles"]
        if p_projs:
            for _ in range(rng.randint(0, 12)):
                _, spr = rng.choice(p_projs)
                _paste_rgba(
                    canvas,
                    spr,
                    rng.uniform(play_x1, play_x2),
                    rng.uniform(play_y1, play_y2),
                    scale=rng.uniform(0.16, 0.26) * SCALE_RATIO,
                    angle=rng.uniform(-180, 180),
                )
        for _ in range(rng.randint(1, 3)):
            dx, dy = rng.uniform(play_x1, play_x2), rng.uniform(play_y1, play_y2)
            if math.hypot(dx - px, dy - py) > 42:
                _draw_death_puff_distractor(canvas, dx, dy, rng)
                if rng.random() < 0.70:
                    _draw_damage_numbers(canvas, [(dx, dy)], rng)

        # 9. Enemy red bullets (class 5)
        n_bul = rng.randint(0, 18)
        v_cx, v_cy = rng.uniform(play_x1, play_x2), rng.uniform(play_y1, play_y2)
        for bi in range(n_bul):
            if bi < 5 and rng.random() < 0.5:
                bx = float(np.clip(v_cx + rng.gauss(0, 32), play_x1, play_x2))
                by = float(np.clip(v_cy + rng.gauss(0, 26), play_y1, play_y2))
            else:
                bx, by = rng.uniform(play_x1, play_x2), rng.uniform(play_y1, play_y2)
            if bx < 145 and by < 115:
                continue
            bbox = _draw_glowing_enemy_bullet(canvas, bx, by, radius=rng.uniform(5.2, 7.6) * SCALE_RATIO, rng=rng)
            _add_yolo_box(labels, 5, bbox)

        # 10. Dense UNLABELED damage-number + blood-splat distractors strictly AWAY from player
        #     (teaches YOLO that dense '6 4 4 18 66' digit clusters are NEVER player!)
        dmg_pts: list[tuple[float, float]] = []
        if enemy_centers:
            dmg_pts.extend(rng.sample(enemy_centers, k=min(rng.randint(2, 4), len(enemy_centers))))
        for _ in range(rng.randint(2, 4)):
            rx, ry = rng.uniform(play_x1, play_x2), rng.uniform(play_y1, play_y2)
            if math.hypot(rx - px, ry - py) > 52:
                dmg_pts.append((rx, ry))
                # Draw scattered dark-red blood splatter dots like Wave 9 combat ground
                for _ in range(rng.randint(4, 9)):
                    bx = int(rx + rng.uniform(-24, 24))
                    by = int(ry + rng.uniform(-18, 18))
                    cv2.circle(canvas, (bx, by), rng.randint(2, 5), (25, 25, 145), -1)
                    cv2.circle(canvas, (bx, by), rng.randint(2, 5), (15, 15, 20), 1)
        _draw_damage_numbers(canvas, dmg_pts, rng)

        # 11. Top HUD overlay (UNLABELED!)
        _draw_brotato_hud(canvas, rng)

    img_path = DATASET_DIR / "images" / split / f"{split}_{idx:05d}.jpg"
    lbl_path = DATASET_DIR / "labels" / split / f"{split}_{idx:05d}.txt"
    cv2.imwrite(str(img_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    lbl_path.write_text("\n".join(labels), encoding="utf-8")


def main(n_train: int = 2600, n_val: int = 300) -> None:
    # Print archetype distribution before generating
    en_dir = SPRITES_DIR / "enemies"
    counts = {1: 0, 2: 0, 3: 0, 4: 0}
    for p in en_dir.glob("*.png"):
        counts[classify_enemy_archetype(p.name)] += 1
    print("Enemy sprite archetype distribution:", {CLASS_NAMES[k]: v for k, v in counts.items()})

    for split in ("train", "val"):
        (DATASET_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (DATASET_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    tasks = [(i, "train", 20000 + i) for i in range(n_train)] + [
        (i, "val", 95000 + i) for i in range(n_val)
    ]
    print(f"Generating {n_train} train + {n_val} val high-res ({W}x{H}) 9-class Brotato frames...")
    with ProcessPoolExecutor(initializer=_init_worker) as pool:
        list(pool.map(_generate_one, tasks, chunksize=24))

    yaml_text = (
        f"path: {DATASET_DIR.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        f"nc: {len(CLASS_NAMES)}\n"
        f"names: {CLASS_NAMES}\n"
    )
    (DATASET_DIR / "data.yaml").write_text(yaml_text, encoding="utf-8")
    print("Dataset v3 ready at:", DATASET_DIR / "data.yaml")


if __name__ == "__main__":
    main()
