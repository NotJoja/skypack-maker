"""Draws assets/icon.png and assets/icon.ico (pink sky, cloud bank, sparkle)."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

N = 1024
root = Path(__file__).resolve().parent.parent / "assets"
y, x = np.mgrid[0:N, 0:N] / N
top = np.array([201, 164, 255]); mid = np.array([246, 160, 200]); low = np.array([255, 214, 230])
t = y[..., None]
bg = np.where(t < 0.55, top + (mid - top) * (t / 0.55), mid + (low - mid) * ((t - 0.55) / 0.45))
glow = np.exp(-(((x - 0.5) / 0.35) ** 2 + ((y - 0.62) / 0.18) ** 2))[..., None]
bg = np.clip(bg + glow * 40, 0, 255)
img = Image.fromarray(bg.astype(np.uint8)).convert("RGBA")

# cloud bank
cloud = Image.new("L", (N, N), 0)
d = ImageDraw.Draw(cloud)
for cx, cy, r in [(150, 800, 170), (330, 740, 190), (540, 760, 200), (740, 720, 180), (900, 790, 170),
                  (240, 900, 200), (520, 920, 230), (820, 910, 210)]:
    d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=255)
d.rectangle((0, 860, N, N), fill=255)
cloud = cloud.filter(ImageFilter.GaussianBlur(6))
shade = Image.new("RGBA", (N, N), (255, 246, 250, 255))
img.paste(shade, (0, 0), cloud)
under = Image.new("L", (N, N), 0)
ImageDraw.Draw(under).rectangle((0, 900, N, N), fill=255)
under = Image.composite(under, Image.new("L", (N, N), 0), cloud).filter(ImageFilter.GaussianBlur(30))
img.paste(Image.new("RGBA", (N, N), (246, 170, 206, 255)), (0, 0), under.point(lambda v: v * 0.55))

# sparkle (4-point star) + two small ones
def sparkle(cx, cy, R, w):
    m = Image.new("L", (N, N), 0)
    p = []
    for i in range(8):
        a = np.pi / 4 * i - np.pi / 2
        rr = R if i % 2 == 0 else w
        p.append((cx + rr * np.cos(a), cy + rr * np.sin(a)))
    ImageDraw.Draw(m).polygon(p, fill=255)
    return m.filter(ImageFilter.GaussianBlur(2))
for cx, cy, R, w in [(560, 330, 230, 48), (300, 230, 80, 18), (790, 470, 64, 14)]:
    halo = sparkle(cx, cy, R * 1.05, w * 1.6).filter(ImageFilter.GaussianBlur(26))
    img.paste(Image.new("RGBA", (N, N), (255, 255, 255, 255)), (0, 0), halo.point(lambda v: v * 0.7))
    img.paste(Image.new("RGBA", (N, N), (255, 255, 255, 255)), (0, 0), sparkle(cx, cy, R, w))

# rounded-square mask
mask = Image.new("L", (N * 2, N * 2), 0)
ImageDraw.Draw(mask).rounded_rectangle((40, 40, 2 * N - 40, 2 * N - 40), radius=420, fill=255)
mask = mask.resize((N, N), Image.LANCZOS)
img.putalpha(mask)
img.save(root / "icon.png")
sizes = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]
img.resize((256, 256), Image.LANCZOS).save(root / "icon.ico", sizes=sizes)
print("ok", (root / "icon.ico").stat().st_size)
