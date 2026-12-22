from __future__ import annotations

import re
import struct
from pathlib import Path

from extract_sprites import OUT_DIR, PCK_PATH, decode_stex_to_rgba


def main() -> None:
    out_dir = OUT_DIR / "character_icons"
    out_dir.mkdir(parents=True, exist_ok=True)
    found: list[str] = []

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
            if not p.endswith(".png.import"):
                continue
            if "/characters/" not in p or not p.endswith("_icon.png.import"):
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
            char_id = imp_path.rsplit("/", 1)[-1].replace("_icon.png.import", "").lower()
            img.save(out_dir / f"{char_id}.png")
            found.append(char_id)

    found.sort()
    print(f"Extracted {len(found)} official Brotato character icons:")
    print(", ".join(found))


if __name__ == "__main__":
    main()
