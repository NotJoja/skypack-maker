"""Simulate a player's view into the cube sheet (bilinear), to look for seams."""
import sys, numpy as np, cv2
from PIL import Image
sys.path.insert(0, '.')
from skypack import render as R
def look(sheet, pitch_deg, yaw_deg=0, fov=100, W=900, H=600):
    S = sheet.shape[0] // 2
    f = np.tan(np.radians(fov) / 2)
    x = (np.arange(W) + .5) / W * 2 - 1; y = 1 - (np.arange(H) + .5) / H * 2
    X, Y = np.meshgrid(x * f, y * f * H / W)
    d = np.stack([X, Y, np.ones_like(X)], -1)
    p, q = np.radians(pitch_deg), np.radians(yaw_deg)
    Rp = np.array([[1, 0, 0], [0, np.cos(p), np.sin(p)], [0, -np.sin(p), np.cos(p)]])
    Ry = np.array([[np.cos(q), 0, np.sin(q)], [0, 1, 0], [-np.sin(q), 0, np.cos(q)]])
    d = d @ Rp.T @ Ry.T
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    out = np.zeros((H, W, 3), np.float32)
    ax = np.abs(d).argmax(-1)
    shf = sheet.astype(np.float32)
    for fi, (kind, k) in enumerate(R.FACES):
        dirs = R.face_dirs(kind, 64, k)  # derive basis from face_dirs corners
        c = dirs[32, 32] / np.linalg.norm(dirs[32, 32])
        rvec = (dirs[32, 63] - dirs[32, 0]); rvec /= np.linalg.norm(rvec)
        uvec = (dirs[63, 32] - dirs[0, 32]); uvec /= np.linalg.norm(uvec)
        t = d @ c
        m = t >= np.abs(d).max(-1) - 1e-6
        with np.errstate(all='ignore'):
            u = (d @ rvec) / t; v = (d @ uvec) / t
        m &= (np.abs(u) <= 1.0001) & (np.abs(v) <= 1.0001)
        col, row = fi % 3, fi // 3
        px = col * S + (u + 1) / 2 * S - .5; py = row * S + (v + 1) / 2 * S - .5
        samp = cv2.remap(shf, np.nan_to_num(px).astype(np.float32), np.nan_to_num(py).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        out[m] = samp[m]
    return out.clip(0, 255).astype(np.uint8)
if __name__ == '__main__':
    sh = np.asarray(Image.open(sys.argv[1]).convert('RGB'))
    ims = [look(sh, 85), look(sh, 55, 20)]
    Image.fromarray(np.concatenate(ims, 0)).save(sys.argv[2])
