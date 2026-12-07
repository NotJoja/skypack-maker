"""Background removal (rembg / isnet-anime) plus edge-halo cleanup."""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

_session = None


def model_ready() -> bool:
    from pathlib import Path
    return (Path.home() / ".u2net" / "isnet-anime.onnx").exists()


def _get_session():
    global _session
    if _session is None:
        from rembg import new_session
        _session = new_session("isnet-anime")
    return _session


def has_real_alpha(img: Image.Image) -> bool:
    if img.mode not in ("RGBA", "LA", "PA") and "transparency" not in img.info:
        return False
    a = np.asarray(img.convert("RGBA").getchannel("A"))
    return (a < 250).mean() > 0.02


def _estimate_bg(rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    k = max(4, min(h, w) // 40)
    patches = [rgb[:k, :k], rgb[:k, -k:], rgb[-k:, :k], rgb[-k:, -k:]]
    return np.median(np.concatenate([p.reshape(-1, 3) for p in patches]), axis=0).astype(np.float32)


def clean_cutout(rgb_src: Image.Image, cut: Image.Image) -> Image.Image:
    """Un-premultiply the old background out of semi-transparent edges and drop specks."""
    src = np.asarray(rgb_src.convert("RGB")).astype(np.float32)
    bg = _estimate_bg(src)
    im = np.asarray(cut.convert("RGBA")).astype(np.float32)
    rgb = im[..., :3]
    a = im[..., 3:] / 255
    fg = np.clip((rgb - (1 - a) * bg) / np.maximum(a, 0.08), 0, 255)
    lo, hi = 0.15, 0.82
    a2 = np.clip((a - lo) / (hi - lo), 0, 1)
    a2 = a2 * a2 * (3 - 2 * a2)
    m = (a2[..., 0] > 0.05).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, 4] >= max(200, int(m.size * 0.0012))
    a2 = a2 * keep[lab][..., None]
    out = np.concatenate([fg, a2 * 255], -1).astype(np.uint8)
    return Image.fromarray(out, "RGBA")


def remove_background(img: Image.Image, max_side=1600) -> Image.Image:
    from rembg import remove
    img = img.convert("RGB")
    if max(img.size) > max_side:
        k = max_side / max(img.size)
        img = img.resize((round(img.width * k), round(img.height * k)), Image.LANCZOS)
    cut = remove(img, session=_get_session(), alpha_matting=False)
    return clean_cutout(img, cut)
