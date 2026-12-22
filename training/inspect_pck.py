from __future__ import annotations

import re
import struct
from collections import Counter

PCK = r"D:\Steam\steamapps\common\Brotato\Brotato.pck"


def main() -> None:
    with open(PCK, "rb") as f:
        f.seek(20 + 64)
        n = struct.unpack("<I", f.read(4))[0]
        entries: dict[str, tuple[int, int]] = {}
        for _ in range(n):
            plen = struct.unpack("<I", f.read(4))[0]
            path = f.read(plen).rstrip(b"\x00").decode("utf-8", errors="replace")
            offset, size = struct.unpack("<QQ", f.read(16))
            f.seek(16, 1)
            entries[path] = (offset, size)

        imports = [p for p in entries if p.endswith(".png.import")]
        print("Total .png.import:", len(imports))
        prefixes = Counter("/".join(p.split("/")[:4]) for p in imports)
        for k, v in prefixes.most_common(35):
            print(f"  {k:55s}: {v}")

        print("\nKeyword samples (non-icon):")
        for kw in [
            "player",
            "character",
            "appear",
            "spawn",
            "mark",
            "floor",
            "zone",
            "map",
            "crate",
            "chest",
            "consumable",
            "material",
            "projectile",
            "muzzle",
            "smoke",
            "explosion",
            "tree",
            "turret",
        ]:
            hits = [p for p in imports if kw in p.lower() and "_icon" not in p.lower()]
            if hits:
                print(f"  {kw:12s} ({len(hits):3d}): {hits[:5]}")

        # Check a few .stex headers
        for sample_imp in [p for p in imports if "enemies" in p and "_icon" not in p][:3]:
            off, sz = entries[sample_imp]
            f.seek(off)
            txt = f.read(sz).decode("utf-8", errors="replace")
            m = re.search(r'path="(res://\.import/[^"]+\.stex)"', txt)
            if not m:
                continue
            stex_path = m.group(1)
            soff, ssz = entries[stex_path]
            f.seek(soff)
            raw = f.read(min(ssz, 64))
            print(
                f"\nSTEX {sample_imp} -> size={ssz}, PNG@{raw.find(b'\\x89PNG')}, WEBP@{raw.find(b'RIFF')}, head={raw[:36]!r}"
            )


if __name__ == "__main__":
    main()
