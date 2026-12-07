"""Exact geometry of Nuit's `square-textured` skybox (Utils.TEXTURE_FACES + MATRIX4F_ROTATED_FACE).

Every face is the floor quad at y=-1 with u along +x and v along +z, rotated by a per-face matrix.
Tile grid (col,row):  (0,0) bottom  (1,0) top   (2,0) south
                      (0,1) west    (1,1) north (2,1) east
Minecraft world axes: +x east, +y up, +z south.
"""
from __future__ import annotations

import numpy as np


def _rx(a):
    c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _ry(a):
    c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rz(a):
    c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


# name, (col,row), rotation matrix (JOML post-multiplication order)
FACES = [
    ("bottom", (0, 0), np.eye(3)),
    ("top", (1, 0), _rx(180)),
    ("south", (2, 0), _rx(-90) @ _ry(180)),
    ("west", (0, 1), _rz(-90) @ _ry(90)),
    ("north", (1, 1), _rx(90)),
    ("east", (2, 1), _rz(90) @ _ry(-90)),
]
TILE = {name: cr for name, cr, _ in FACES}


def tile_dirs(name: str, S: int) -> np.ndarray:
    """Unit world direction for every pixel (row, col) of a tile."""
    M = dict((n, m) for n, _, m in FACES)[name]
    t = (np.arange(S) + 0.5) / S * 2 - 1
    U, V = np.meshgrid(t, t)  # U across columns, V down rows
    p = np.stack([U, -np.ones_like(U), V], -1)
    d = p @ M.T
    return (d / np.linalg.norm(d, axis=-1, keepdims=True)).astype(np.float32)


def sample(sheet: np.ndarray, d: np.ndarray, linear: bool = False) -> np.ndarray:
    """Look up directions in a 3x2 sheet the way Nuit draws it (for previews/tests)."""
    S = sheet.shape[0] // 2
    out = np.zeros(d.shape[:-1] + (sheet.shape[2],), np.float32)
    big = np.abs(d).max(-1)
    for name, (c, r), M in FACES:
        q = d @ M  # back to the floor-quad frame (M orthonormal: inverse = transpose)
        on = (q[..., 1] < 0) & (np.abs(-q[..., 1] - big) < 1e-6)
        with np.errstate(all="ignore"):
            u = q[..., 0] / -q[..., 1]
            v = q[..., 2] / -q[..., 1]
        x = np.clip(((u + 1) / 2 * S).astype(int), 0, S - 1) + c * S
        y = np.clip(((v + 1) / 2 * S).astype(int), 0, S - 1) + r * S
        out[on] = sheet[y[on], x[on]]
    return out


def view(sheet: np.ndarray, pitch: float, yaw: float = 0.0, fov: float = 100.0, W: int = 900, H: int = 560) -> np.ndarray:
    """A player's view: pitch>0 looks up, yaw 0 looks south (+z)."""
    f = np.tan(np.radians(fov) / 2)
    x = ((np.arange(W) + 0.5) / W * 2 - 1) * f
    y = (1 - (np.arange(H) + 0.5) / H * 2) * f * H / W
    X, Y = np.meshgrid(x, y)
    fwd = np.array([np.sin(np.radians(yaw)) * np.cos(np.radians(pitch)), np.sin(np.radians(pitch)), np.cos(np.radians(yaw)) * np.cos(np.radians(pitch))])
    right = np.cross(fwd, [0, 1, 0]); right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    d = fwd[None, None] + X[..., None] * right[None, None] + Y[..., None] * up[None, None]
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    return sample(sheet, d).astype(np.uint8)


def edge_report(sheet: np.ndarray, n: int = 400) -> dict:
    """Mean colour jump across each of the 12 cube edges, as the game would show it."""
    eps = 2.0 / (sheet.shape[0] // 2)  # ~1 texel to each side of the edge
    axes = np.eye(3)
    out = {}
    names = {(0, 1): "east", (0, -1): "west", (1, 1): "top", (1, -1): "bottom", (2, 1): "south", (2, -1): "north"}
    for a in range(3):
        for b in range(a + 1, 3):
            for sa in (1, -1):
                for sb in (1, -1):
                    c = [x for x in range(3) if x not in (a, b)][0]
                    t = np.linspace(-0.95, 0.95, n)
                    base = np.zeros((n, 3)); base[:, a] = sa; base[:, b] = sb; base[:, c] = t
                    pa = base.copy(); pa[:, b] = sb * (1 - eps)  # inside face a
                    pb = base.copy(); pb[:, a] = sa * (1 - eps)  # inside face b
                    A = sample(sheet, pa[None] / np.linalg.norm(pa, axis=-1)[None, :, None])[0].astype(float)
                    B = sample(sheet, pb[None] / np.linalg.norm(pb, axis=-1)[None, :, None])[0].astype(float)
                    out[f"{names[(a, sa)]}-{names[(b, sb)]}"] = round(float(np.abs(A - B).mean()), 1)
    return out


def basis(name: str):
    """(forward, right, down) so that a tile pixel at (U across, V down) looks along f + U*r + V*dn."""
    M = dict((n, m) for n, _, m in FACES)[name]
    return -M[:, 1], M[:, 0], M[:, 2]


def kind(name: str) -> str:
    return {"top": "up", "bottom": "down"}.get(name, "side")


def panorama(sheet: np.ndarray, H: int) -> np.ndarray:
    """360-degree strip around the horizon as the game shows it; centre = south (+z), turning right."""
    W = 4 * H
    a = ((np.arange(W) + 0.5) / W * 2 - 1) * np.pi
    y = 1 - (np.arange(H) + 0.5) / H * 2
    A, Y = np.meshgrid(a, y)
    d = np.stack([-np.sin(A), Y, np.cos(A)], -1)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    return sample(sheet, d).astype(np.uint8)
