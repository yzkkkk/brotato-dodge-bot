from __future__ import annotations

import io
import re
import struct
from pathlib import Path

from PIL import Image

PCK_PATH = Path(r"D:\Steam\steamapps\common\Brotato\Brotato.pck")
OUT_DIR = Path(__file__).resolve().parent / "sprites"


def decode_stex_to_rgba(raw: bytes) -> Image.Image | None:
    """Decode a Godot 3 .stex payload (embedded WEBP or PNG) into an RGBA PIL Image."""
    idx = raw.find(b"RIFF")
    if idx != -1 and raw[idx + 8 : idx + 12] == b"WEBP":
        try:
            return Image.open(io.BytesIO(raw[idx:])).convert("RGBA")
        except Exception:
            pass
    idx = raw.find(b"\x89PNG")
    if idx != -1:
        try:
            return Image.open(io.BytesIO(raw[idx:])).convert("RGBA")
        except Exception:
            pass
    return None


def trim_alpha(img: Image.Image) -> Image.Image | None:
    bbox = img.getbbox()
    if bbox is None:
        return None
    cropped = img.crop(bbox)
    if cropped.width < 4 or cropped.height < 4:
        return None
    return cropped


def categorize_import(path: str) -> str | None:
    p = path.lower()
    name = p.rsplit("/", 1)[-1].replace(".png.import", "")

    # Skip UI icons, splash/screen previews, outlines/highlights
    if name.endswith("_icon") or name.endswith("_screen") or "splash" in p or "ui/menus" in p:
        return None

    if p == "res://entities/units/player/potato.png.import":
        return "player_base"
    if p == "res://entities/units/player/legs.png.import":
        return "player_legs"
    if "/appearances/" in p:
        return "player_appearances"
    if p.startswith("res://entities/units/enemies/"):
        if "corrupted_tree" in p or "warning" in name or "shadow" in name:
            return None
        return "enemies"
    if p == "res://entities/birth/entity_birth.png.import":
        return "spawns"
    if "bullet_enemy" in p or "bullet_environment" in p:
        return "enemy_bullets"
    if p.startswith("res://items/materials/material_"):
        return "materials"
    if p.startswith("res://items/consumables/") or (
        "consumables/" in p and ("fruit" in name or "item_box" in name)
    ):
        return "crates"
    if p.startswith("res://weapons/melee/") or p.startswith("res://weapons/ranged/") or "/weapons/" in p:
        if "projectile" in name or "empty" in name:
            return "player_projectiles"
        return "weapons"
    if p.startswith("res://projectiles/"):
        if "enemy" in p or "pillar" in p or "acid_projectile" in p:
            return None
        return "player_projectiles"
    if p.startswith("res://visual_effects/hit_effect/") or p.startswith("res://particles/sprites/particle_"):
        return "fx"
    if ("neutral/tree" in p or "neutrals/tree" in p) and "claw" not in p:
        return "trees"
    if p.startswith("res://entities/structures/turret/"):
        return "turrets"
    if p.startswith("res://resources/tiles/") or "/resources/tiles/" in p:
        return "tiles"
    return None


def main() -> None:
    if not PCK_PATH.exists():
        raise FileNotFoundError(f"Brotato.pck not found at {PCK_PATH}")

    with open(PCK_PATH, "rb") as f:
        f.seek(20 + 64)
        n = struct.unpack("<I", f.read(4))[0]
        entries: dict[str, tuple[int, int]] = {}
        for _ in range(n):
            plen = struct.unpack("<I", f.read(4))[0]
            path = f.read(plen).rstrip(b"\x00").decode("utf-8", errors="replace")
            offset, size = struct.unpack("<QQ", f.read(16))
            f.seek(16, 1)
            entries[path] = (offset, size)

        counts: dict[str, int] = {}
        for imp_path, (off, sz) in entries.items():
            if not imp_path.endswith(".png.import"):
                continue
            cat = categorize_import(imp_path)
            if cat is None:
                continue

            f.seek(off)
            txt = f.read(sz).decode("utf-8", errors="replace")
            m = re.search(r'path="(res://\.import/[^"]+\.stex)"', txt)
            if not m:
                continue
            stex_path = m.group(1)
            if stex_path not in entries:
                continue
            soff, ssz = entries[stex_path]
            f.seek(soff)
            raw = f.read(ssz)
            img = decode_stex_to_rgba(raw)
            if img is None:
                continue

            # Keep full canvas for player_appearances (they align with potato.png!) and tiles
            if cat not in ("player_base", "player_appearances", "player_legs", "tiles"):
                img = trim_alpha(img)
                if img is None:
                    continue

            cat_dir = OUT_DIR / cat
            cat_dir.mkdir(parents=True, exist_ok=True)
            stem = imp_path.replace("res://", "").replace(".png.import", "").replace("/", "__")
            out_file = cat_dir / f"{stem}.png"
            img.save(out_file)
            counts[cat] = counts.get(cat, 0) + 1

    print("Extracted real Brotato sprites:")
    for k in sorted(counts):
        print(f"  {k:22s}: {counts[k]}")


if __name__ == "__main__":
    main()
