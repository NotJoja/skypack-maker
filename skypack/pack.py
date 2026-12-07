"""Assemble the resource pack zip."""
from __future__ import annotations

import io
import json
import re
import zipfile
from pathlib import Path

from PIL import Image

VERSIONS = {
    # key: (label, nuit build tag)
    "1.21.11": ("1.21.11", "mc1.21.11-1.0.0-beta.6"),
    "26.2": ("26.2", "mc26.2-1.0.0-beta.6"),
    "26.3": ("26.3", "mc26.3-1.0.0-beta.6"),
}


def slugify(name: str) -> str:
    s = re.sub(r"[^a-z0-9_]+", "_", name.lower()).strip("_")
    return s or "custom_sky"


def _fade(day: bool) -> dict:
    kf = {"0": 1.0, "11500": 1.0, "13000": 0.0, "23000": 0.0} if day else {"0": 0.0, "11500": 0.0, "13000": 1.0, "23000": 1.0}
    return {"duration": 24000, "keyFrames": kf}


def _layer(slug: str, which: str, layer: int) -> dict:
    return {
        "schemaVersion": 1,
        "type": "square-textured",
        "texture": f"{slug}:textures/sky/{which}.png",
        "properties": {
            "layer": layer,
            "blend": "normal",
            "fade": _fade(which == "day"),
            "transitionInDuration": 40,
            "transitionOutDuration": 40,
        },
    }


def _mcmeta(description: str, version: str) -> dict:
    # Same broad range that worked in-game for 26.x; min/max_format are ignored by older loaders.
    return {
        "pack": {
            "pack_format": 15,
            "supported_formats": [1, 999],
            "min_format": 1.0,
            "max_format": 999.0,
            "description": description,
        }
    }


def build_pack(out_path: Path, name: str, version: str, day: Image.Image, night: Image.Image,
               icon: Image.Image, hide_clouds: bool = True) -> Path:
    slug = slugify(name)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def png(im: Image.Image, level: int = 3) -> bytes:
        b = io.BytesIO()
        im.save(b, "PNG", compress_level=level)
        return b.getvalue()

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=2) as ex:  # zlib releases the GIL
        fd, fn = ex.submit(png, day), ex.submit(png, night)
        day_png, night_png = fd.result(), fn.result()

    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("pack.mcmeta", json.dumps(_mcmeta(f"{name} - custom sky ({version}, needs Nuit)", version), indent=2))
        z.writestr("pack.png", png(icon.convert("RGB").resize((256, 256), Image.LANCZOS)))
        z.writestr(f"assets/{slug}/textures/sky/day.png", day_png, compress_type=zipfile.ZIP_STORED)
        z.writestr(f"assets/{slug}/textures/sky/night.png", night_png, compress_type=zipfile.ZIP_STORED)
        z.writestr(f"assets/nuit/sky/{slug}_day.json", json.dumps(_layer(slug, "day", 1), indent=2))
        z.writestr(f"assets/nuit/sky/{slug}_night.json", json.dumps(_layer(slug, "night", 2), indent=2))
        if hide_clouds:
            blank = Image.new("LA", (1, 1), (255, 0))
            z.writestr("assets/minecraft/textures/environment/clouds.png", png(blank))
    return out_path
