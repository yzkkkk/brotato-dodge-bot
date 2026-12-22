from __future__ import annotations

import struct

PCK = r"D:\Steam\steamapps\common\Brotato\Brotato.pck"


def main() -> None:
    with open(PCK, "rb") as f:
        f.seek(20 + 64)
        n = struct.unpack("<I", f.read(4))[0]
        imports: list[str] = []
        for _ in range(n):
            plen = struct.unpack("<I", f.read(4))[0]
            path = f.read(plen).rstrip(b"\x00").decode("utf-8", errors="replace")
            f.seek(32, 1)
            if path.endswith(".png.import"):
                imports.append(path)

    for grp, pred in [
        ("particles", lambda p: "particles/" in p),
        ("visual_effects", lambda p: "visual_effects/" in p),
        ("birth/warning/cross", lambda p: any(k in p.lower() for k in ("birth", "warn", "spawn", "cross", "entity_birth"))),
        ("enemy_projectiles", lambda p: "projectiles/" in p and ("enemy" in p.lower() or "bullet" in p.lower() or "proj" in p.lower())),
        ("tiles_and_zones", lambda p: "tiles/" in p or "zones/" in p),
        ("player_files", lambda p: "entities/units/player/" in p),
        ("ui_hud", lambda p: "ui/hud/" in p),
    ]:
        hits = [p for p in imports if pred(p) and "_icon" not in p.lower()]
        print(f"\n=== {grp} ({len(hits)}) ===")
        for h in hits[:30]:
            print(" ", h)


if __name__ == "__main__":
    main()
