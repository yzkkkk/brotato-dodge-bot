from __future__ import annotations

import re
import struct
from pathlib import Path

from PIL import Image
from extract_sprites import PCK_PATH, OUT_DIR, decode_stex_to_rgba


def main() -> None:
    out = OUT_DIR / "item_cosmetics"
    out.mkdir(parents=True, exist_ok=True)
    added = 0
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

        for imp_path, (off, sz) in entries.items():
            p = imp_path.lower()
            if not p.endswith(".png.import") or not p.startswith("res://items/all/"):
                continue
            if "_icon" in p or "projectile" in p:
                continue
            f.seek(off)
            txt = f.read(sz).decode("utf-8", errors="replace")
            m = re.search(r'path="(res://\.import/[^"]+\.stex)"', txt)
            if not m or m.group(1) not in entries:
                continue
            soff, ssz = entries[m.group(1)]
            f.seek(soff)
            img = decode_stex_to_rgba(f.read(ssz))
            if img is None:
                continue
            # Wearable cosmetics on the potato are 150x150 aligned canvases (same as potato.png!)
            if img.size == (150, 150):
                stem = imp_path.replace("res://", "").replace(".png.import", "").replace("/", "__")
                img.save(out / f"{stem}.png")
                added += 1

    print(f"Extracted {added} 150x150 wearable item cosmetics!")


if __name__ == "__main__":
    main()
