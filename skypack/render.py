"""Procedural sky renderer.

Produces the 3x2 "square-textured" cube sheet used by Nuit:
    row 0: down | up   | side0
    row 1: side1| side2| side3
Sides are azimuth 0/90/180/270 degrees; consecutive sides are seamless.
"""
from __future__ import annotations

import colorsys
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image

from skypack import nuit

D2R = np.pi / 180


# --------------------------------------------------------------------------- math helpers
def ss(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def mix(a, b, t):
    return a + (b - a) * t[..., None]


def face_basis(kind: str, k: int = 0):
    """(forward, right, down-in-image) vectors of a cube face."""
    if kind == "side":
        phi = (k * 90) * D2R
        f = np.array([np.sin(phi), 0, np.cos(phi)])
        r = np.array([np.cos(phi), 0, -np.sin(phi)])
        up = np.array([0, 1, 0.0])
    elif kind == "up":
        f = np.array([0, 1, 0.0]); r = np.array([1, 0, 0.0]); up = np.array([0, 0, -1.0])
    else:
        f = np.array([0, -1, 0.0]); r = np.array([1, 0, 0.0]); up = np.array([0, 0, 1.0])
    return f, r, -up


def face_dirs(kind: str, S: int, k: int = 0) -> np.ndarray:
    u = (np.arange(S) + 0.5) / S * 2 - 1
    U, V = np.meshgrid(u, u)
    f, r, dn = face_basis(kind, k)
    d = f[None, None] + U[..., None] * r[None, None] + V[..., None] * dn[None, None]
    return (d / np.linalg.norm(d, axis=-1, keepdims=True)).astype(np.float32)


# --------------------------------------------------------------------------- stars
_STAR_CACHE: dict = {}


def _star_catalog(seed: int):
    """Stars spread uniformly over the sphere, so their density does not depend on the cube face."""
    if seed not in _STAR_CACHE:
        g = np.random.default_rng(seed + 4242)
        n = 42000
        d = g.normal(size=(n, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        e = np.degrees(np.arcsin(d[:, 1]))
        keep = g.random(n) < ss(-2, 25, e) * (0.5 + 0.5 * ss(20, 80, e))
        d = d[keep]
        m = len(d)
        big = g.random(m) < 0.07
        amp = np.where(big, 0.75, 0.3 + 0.7 * g.random(m) ** 3)
        _STAR_CACHE[seed] = (d.astype(np.float32), amp.astype(np.float32), big)
    return _STAR_CACHE[seed]


def star_layer(basis, S: int, seed: int) -> np.ndarray:
    """Draw every star as a gaussian with a fixed size in *degrees*, so stars look identical on all
    faces (per-pixel stars bunch up near cube edges and outline the faces)."""
    stars, amp, big = _star_catalog(seed)
    f, r, dn = (np.asarray(v, np.float64) for v in basis)
    t = stars @ f
    sel = t > 0.5
    stars, amp, big, t = stars[sel], amp[sel], big[sel], t[sel]
    U = (stars @ r) / t
    V = (stars @ dn) / t
    ok = (np.abs(U) < 1.05) & (np.abs(V) < 1.05)
    stars, amp, big, U, V = stars[ok], amp[ok], big[ok], U[ok], V[ok]
    texel = 2.0 / S  # angular size of a texel at the face centre (radians)
    sig_small = max(0.0007, 0.55 * texel)
    sig = np.where(big, 2.2 * sig_small, sig_small).astype(np.float32)
    img = np.zeros((S, S), np.float32)
    if len(stars) == 0:
        return img
    cx = (U + 1) / 2 * S - 0.5
    cy = (V + 1) / 2 * S - 0.5
    for group in (~big, big):
        if not group.any():
            continue
        gs = sig[group]
        # radius in texels: 3 sigma, times 3 because texels shrink towards the face corners
        R = int(np.ceil(3 * gs.max() / texel * 3)) + 1
        st, am = stars[group], amp[group]
        ix0 = np.round(cx[group]).astype(int)
        iy0 = np.round(cy[group]).astype(int)
        for dy in range(-R, R + 1):
            for dx in range(-R, R + 1):
                ix = ix0 + dx
                iy = iy0 + dy
                inb = (ix >= 0) & (ix < S) & (iy >= 0) & (iy < S)
                if not inb.any():
                    continue
                pu = (ix[inb] + 0.5) / S * 2 - 1
                pv = (iy[inb] + 0.5) / S * 2 - 1
                pd = f[None] + pu[:, None] * r[None] + pv[:, None] * dn[None]
                pd /= np.linalg.norm(pd, axis=1, keepdims=True)
                ang = np.linalg.norm(pd - st[inb], axis=1)  # chord ~ angle for tiny angles
                val = am[inb] * np.exp(-0.5 * (ang / gs[inb]) ** 2)
                np.add.at(img, (iy[inb], ix[inb]), val.astype(np.float32))
    return img


def _waves(n, kmin, kmax, vstretch, seed):
    g = np.random.default_rng(seed)
    dirs = g.normal(size=(n, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    k = g.uniform(kmin, kmax, size=(n, 1))
    K = dirs * k
    K[:, 1] *= vstretch
    K[:, [0, 2]] *= 1 / vstretch ** 0.5
    return K, g.uniform(0, 2 * np.pi, n), g.uniform(0.5, 1, n)


def fbm(d, seed, octaves=4, base=(2.2, 3.5), vstretch=2.2):
    """Smooth, seamless direction noise built from random plane waves."""
    out = np.zeros(d.shape[:2], np.float32)
    amp = 1.0
    tot = 0.0
    for o in range(octaves):
        K, ph, a = _waves(14, base[0] * 2 ** o, base[1] * 2 ** o, vstretch, seed + o)
        acc = np.zeros(d.shape[:2], np.float32)
        for i in range(len(K)):
            acc += a[i] * np.sin(d[..., 0] * K[i, 0] + d[..., 1] * K[i, 1] + d[..., 2] * K[i, 2] + ph[i])
        acc /= (a.sum() ** 0.5) * 1.6
        out += amp * acc
        tot += amp
        amp *= 0.5
    return out / tot


def az_profile(az, seed, n=14, amp=1.0):
    g = np.random.default_rng(seed)
    s = np.zeros_like(az)
    for _ in range(n):
        f = g.integers(2, 40)
        s += g.uniform(0.3, 1) / f ** 0.8 * np.sin(f * az + g.uniform(0, 6.28))
    return s * amp


# --------------------------------------------------------------------------- palettes
def _rgb(h: str):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def _hls(h, l, s):
    r, g, b = colorsys.hls_to_rgb(h % 1.0, min(max(l, 0), 1), min(max(s, 0), 1))
    return (round(r * 255), round(g * 255), round(b * 255))


def _mixc(a, b, t):
    return tuple(round(a[i] + (b[i] - a[i]) * t) for i in range(3))


def palettes_from_color(hex_color: str) -> dict:
    """Derive a day and a night palette from one sky colour."""
    c = _rgb(hex_color)
    h, l, s = colorsys.rgb_to_hls(c[0] / 255, c[1] / 255, c[2] / 255)
    white = (255, 255, 255)
    s = max(s, 0.35)  # avoid grey skies turning into mud
    day = dict(
        zen=_hls(h, l * 0.9, s * 1.1),
        mid=c,
        hor=_mixc(c, white, 0.72),
        glow=_mixc(c, white, 0.88),
        cloud=_mixc(c, white, 0.94),
        cloudsh=_hls(h, l * 0.95, s * 1.05),
        sea1=_mixc(c, white, 0.6),
        sea2=_hls(h, l * 0.93, s * 1.0),
        sea3=_hls(h, l * 0.8, s * 1.05),
        tint=(1, 1, 1),
    )
    night = dict(
        zen=_hls(h, 0.10, 0.5),
        mid=_hls(h, 0.22, 0.5),
        hor=_hls(h, 0.40, 0.42),
        glow=_hls(h, 0.74, 0.9),
        cloud=_hls(h, 0.62, 0.38),
        cloudsh=_hls(h, 0.20, 0.4),
        sea1=_hls(h, 0.43, 0.38),
        sea2=_hls(h, 0.27, 0.4),
        sea3=_hls(h, 0.16, 0.45),
        tint=(0.60, 0.50, 0.78),
    )
    return {"day": day, "night": night}


# --------------------------------------------------------------------------- sprites
@dataclass
class Sprite:
    rgba: np.ndarray  # premultiplied float32 HxWx4
    az: float = 0.0
    el: float = 11.0
    height: float = 1.2


def prepare_sprite(img: Image.Image, fade_bottom=0.10, fade_side=0.07, max_side=1400) -> np.ndarray:
    """Crop to content, soften the borders, premultiply."""
    img = img.convert("RGBA")
    a = np.asarray(img.getchannel("A"))
    ys, xs = np.where(a > 12)
    if len(xs):
        pad = 4
        img = img.crop((max(xs.min() - pad, 0), max(ys.min() - pad, 0),
                        min(xs.max() + pad + 1, img.width), min(ys.max() + pad + 1, img.height)))
    if max(img.size) > max_side:
        k = max_side / max(img.size)
        img = img.resize((max(1, round(img.width * k)), max(1, round(img.height * k))), Image.LANCZOS)
    im = np.asarray(img).astype(np.float32) / 255
    h, w = im.shape[:2]
    xs = np.linspace(0, 1, w)[None]
    ys = np.linspace(0, 1, h)[:, None]
    m = ss(0, fade_side, xs) * ss(0, fade_side, 1 - xs) * ss(0, fade_bottom, 1 - ys)
    im[..., 3] *= m
    im[..., :3] *= im[..., 3:]
    return im


def sample_sprite(d, sp: Sprite):
    arr = sp.rgba
    h, w = arr.shape[:2]
    aspect = w / h
    az = sp.az * D2R
    el = sp.el * D2R
    c = np.array([np.cos(el) * np.sin(az), np.sin(el), np.cos(el) * np.cos(az)])
    R = np.array([-np.cos(az), 0, np.sin(az)])  # the viewer's right when looking at the sprite
    Uv = np.cross(R, c)
    t = d @ c
    ok = t > 0.05
    safe = np.where(ok, t, 1)
    x = (d @ R) / safe
    y = (d @ Uv) / safe
    mx = (x / (sp.height * aspect) + 0.5) * (w - 1)
    my = (0.5 - y / sp.height) * (h - 1)
    mx = np.where(ok, mx, -10).astype(np.float32)
    my = np.where(ok, my, -10).astype(np.float32)
    out = cv2.remap(arr, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return np.clip(out, 0, 1), c


# --------------------------------------------------------------------------- custom base sky
@dataclass
class BaseSky:
    """A user supplied sky image. Either an equirectangular panorama or a 3x2 cube sheet."""
    image: Image.Image
    kind: str = "auto"  # auto | panorama | cube

    def resolved_kind(self) -> str:
        if self.kind != "auto":
            return self.kind
        r = self.image.width / self.image.height
        return "cube" if abs(r - 1.5) < 0.04 else "panorama"


def _sample_base(base: BaseSky, d, tile, S):
    kind = base.resolved_kind()
    if kind == "cube":
        w, h = base.image.size
        fw, fh = w // 3, h // 2
        c, r = tile
        tile = base.image.convert("RGB").crop((c * fw, r * fh, (c + 1) * fw, (r + 1) * fh)).resize((S, S), Image.LANCZOS)
        return np.asarray(tile).astype(np.float32) / 255
    arr = np.asarray(base.image.convert("RGB")).astype(np.float32) / 255
    h, w = arr.shape[:2]
    lon = np.arctan2(d[..., 0], d[..., 2])
    lat = np.arcsin(np.clip(d[..., 1], -1, 1))
    mx = ((lon / (2 * np.pi) + 0.5) % 1.0) * w
    my = (0.5 - lat / np.pi) * h
    return cv2.remap(arr, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_WRAP)


# --------------------------------------------------------------------------- render
@dataclass
class SkySpec:
    sprites: list = field(default_factory=list)
    color: str = "#f6a0c8"
    base: BaseSky | None = None
    cloud_sea: bool = True
    clouds: bool = True
    stars: bool = True
    seed: int = 7


def render_sheet(spec: SkySpec, mode: str, S: int, only: list[int] | None = None, progress=None) -> np.ndarray:
    """Return uint8 image of the 3x2 sheet (or float faces list if `only` given -> same sheet, other tiles black)."""
    pal = palettes_from_color(spec.color)[mode]
    C = lambda k: np.array(pal[k], np.float32) / 255
    tint = np.array(pal["tint"], np.float32)
    idx = list(range(6)) if only is None else only
    cs = int(min(S, max(128, S // 4)))  # noise is smooth: compute it coarse, upsample

    def do_face(fi):
        rng = np.random.default_rng(spec.seed * 100 + fi)
        name, tile, _ = nuit.FACES[fi]
        kind = nuit.kind(name)
        d = nuit.tile_dirs(name, S)
        dc = nuit.tile_dirs(name, cs) if cs < S else d
        up = (lambda a: cv2.resize(a, (S, S), interpolation=cv2.INTER_CUBIC)) if cs < S else (lambda a: a)
        fb = lambda seed, octv=4, base=(2.2, 3.5), vs=2.2: up(fbm(dc, seed, octv, base, vs))
        e = np.degrees(np.arcsin(np.clip(d[..., 1], -1, 1)))
        az = np.arctan2(d[..., 0], d[..., 2])
        bc = lambda key: np.broadcast_to(C(key), d.shape).copy()

        if spec.base is None:
            t1 = ss(-5, 22, e)
            x2 = np.clip((e - 15) / 75, 0, 1)
            t2 = 2 * x2 ** 2 - x2 ** 3  # ease-in, but still changing at the zenith (no flat patch)
            col = mix(bc("hor"), bc("mid"), t1)
            col = mix(col, bc("zen"), t2)
            gl = np.exp(-((e - 6) / 18) ** 2) * (0.28 if mode == "day" else 0.5)
            col = col + gl[..., None] * C("glow") * 0.55
            if spec.clouds and kind == "side":
                nz = fb(100 if mode == "day" else 200, 4)
                cm = ss(-0.02, 0.22, nz) * ss(-4, 4, e) * (1 - ss(16, 36, e))
                shade = ss(-0.2, 0.6, fb(300, 3))
                ccol = mix(bc("cloudsh"), bc("cloud"), shade)
                col = mix(col, ccol, cm * (0.95 if mode == "day" else 0.6))
        else:
            col = _sample_base(spec.base, d, tile, S)
            if mode == "night":
                lum = col.mean(-1, keepdims=True)
                col = (col * 0.25 + lum * 0.1) * np.array([0.9, 0.8, 1.5], np.float32)
                col = np.clip(col, 0, 1)

        if mode == "night" and spec.stars:
            sm = np.clip(star_layer(nuit.basis(name), S, spec.seed), 0, 1.2)
            col = col + sm[..., None] * np.array([1, 0.9, 1], np.float32) * (1 - ss(4, 10, -e))[..., None] * (e > 8)[..., None]

        for sp in spec.sprites:
            spr, c = sample_sprite(d, sp)
            ang = np.degrees(np.arccos(np.clip(d @ c, -1, 1)))
            halo = np.exp(-(ang / 20) ** 2) * (0.55 if mode == "day" else 0.38)
            col = col + halo[..., None] * C("glow") * 0.5
            col = col * (1 - spr[..., 3:]) + spr[..., :3] * tint

        if spec.cloud_sea and kind in ("side", "down"):
            layers = [("far", 3, 3.0, 11, "sea1", 0.8), ("mid", -1, 3.0, 23, "sea2", 1.0), ("near", -7, 3.0, 37, "sea3", 1.2)]
            for name, base_h, amp, sd, ck, soft in layers:
                azc = np.arctan2(dc[..., 0], dc[..., 2])
                h = base_h + up(amp * az_profile(azc, sd) * 1.6 + amp * 0.8 * fbm(dc, sd * 7, 3, (5, 9), 1.0))
                a = ss(1, -1, (e - h) / soft)
                if name == "far":
                    a *= 0.9
                sea = bc(ck)
                if name != "near":
                    tex = ss(-0.15, 0.35, fb(sd * 3 + 5, 4, (6, 10), 1.3))
                    sea = sea + (C("glow") - sea) * (tex * (0.35 if mode == "day" else 0.15))[..., None]
                rim = np.exp(-((e - h) / 2.6) ** 2)
                sea = sea + rim[..., None] * C("glow") * (0.12 if mode == "day" else 0.18)
                col = mix(col, sea, a)

        col = col + (rng.random(col.shape, dtype=np.float32) - 0.5) / 255 * 1.2
        if progress:
            progress(fi)
        return np.clip(col, 0, 1)

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {fi: ex.submit(do_face, fi) for fi in idx}
        faces = [futs[fi].result() if fi in futs else np.zeros((S, S, 3), np.float32) for fi in range(6)]
    top = np.concatenate(faces[0:3], 1)
    bot = np.concatenate(faces[3:6], 1)
    return (np.concatenate([top, bot], 0) * 255 + 0.5).astype(np.uint8)


def side_strip(sheet: np.ndarray) -> np.ndarray:
    """360-degree view around the horizon exactly as Nuit shows the sheet (centre = first character)."""
    return nuit.panorama(sheet, sheet.shape[0] // 2)


def place_sprites(sprites: list[np.ndarray], size: float = 1.0, elevation: float = 11.0) -> list[Sprite]:
    """Distribute 1-4 sprites evenly around the horizon. Fewer characters get a bit more size."""
    n = len(sprites)
    boost = {1: 1.12, 2: 1.0, 3: 0.92, 4: 0.85}.get(n, 1.0)
    out = []
    for i, arr in enumerate(sprites):
        out.append(Sprite(arr, az=(360 / n) * i, el=elevation, height=1.2 * size * boost))
    return out
