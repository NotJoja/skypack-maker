"""Background removal (rembg / isnet-anime) plus edge-halo cleanup."""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

MODEL_URL = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-anime.onnx"
MODEL_MD5 = "6f184e756bb3bd901c8849220a83e38e"
_session = None


def _model_path():
    from pathlib import Path
    return Path.home() / ".u2net" / "isnet-anime.onnx"  # same cache as rembg


def model_ready() -> bool:
    return _model_path().exists()


def _download_model():
    import hashlib
    import urllib.request
    path = _model_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    urllib.request.urlretrieve(MODEL_URL, part)
    if hashlib.md5(part.read_bytes()).hexdigest() != MODEL_MD5:
        part.unlink(missing_ok=True)
        raise RuntimeError("Model download was corrupted, please try again.")
    part.replace(path)


def _get_session():
    """isnet-anime run directly with onnxruntime (same maths as rembg's DisSession, far fewer deps)."""
    global _session
    if _session is None:
        import onnxruntime as ort
        if not model_ready():
            _download_model()
        _session = ort.InferenceSession(str(_model_path()), providers=["CPUExecutionProvider"])
    return _session


def _predict_mask(img: Image.Image) -> Image.Image:
    sess = _get_session()
    im = img.convert("RGB").resize((1024, 1024), Image.LANCZOS)
    px = np.asarray(im)
    levels = np.arange(256, dtype=np.float64) / max(px.max(), 1e-6)
    t = np.empty((1, 3, 1024, 1024), np.float32)
    for c, mean in enumerate((0.485, 0.456, 0.406)):
        t[0, c] = (levels - mean).astype(np.float32)[px[:, :, c]]
    pred = sess.run(None, {sess.get_inputs()[0].name: t})[0][:, 0, :, :]
    pred = np.squeeze((pred - pred.min()) / (pred.max() - pred.min()))
    return Image.fromarray((pred * 255).astype("uint8"), mode="L").resize(img.size, Image.LANCZOS)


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
    img = img.convert("RGB")
    if max(img.size) > max_side:
        k = max_side / max(img.size)
        img = img.resize((round(img.width * k), round(img.height * k)), Image.LANCZOS)
    mask = _predict_mask(img)
    cut = Image.composite(img.convert("RGBA"), Image.new("RGBA", img.size, 0), mask)
    return clean_cutout(img, cut)
