import sys, base64, io, zipfile, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
from PIL import Image
import app
T = Path(sys.argv[1]); src = Path(sys.argv[2])
def uri(im, f="PNG"):
    b = io.BytesIO(); im.save(b, f); return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()
api = app.Api()
ids = []
for p in sorted(src.glob("*.jpg"))[:2]:
    r = api.add_image(p.name, uri(Image.open(p).convert("RGB"), "PNG")); ids.append(r["id"]); print("img", r["name"], r["has_alpha"])
# fake panorama 2:1
w, h = 2048, 1024
y = np.linspace(0, 1, h)[:, None, None]; x = np.linspace(0, 6.28, w)[None, :, None]
pano = (np.array([40, 90, 200]) * (1 - y) + np.array([250, 190, 120]) * y + 25 * np.sin(x * 3)).clip(0, 255).astype("uint8") * np.ones((1, 1, 3), "uint8")
b = api.add_base("pano.png", uri(Image.fromarray(pano))); print("base", b["kind"])
s = {"images": [{"id": i, "remove_bg": True} for i in ids], "mode": "custom", "color": "#8cc8f5", "base_id": b["id"], "size": 1, "elevation": 11,
     "cloud_sea": False, "stars": True, "name": "Test Pano", "version": "26.3", "quality": "standard", "out_dir": str(T), "hide_clouds": True}
pv = api.preview(s); print("preview ok", len(pv["day"]))
for k in ("day", "night"):
    Image.open(io.BytesIO(base64.b64decode(pv[k].split(",")[1]))).save(T / f"pano_{k}.png")
r = api.build(s); print(r)
z = zipfile.ZipFile(r["path"]); print(*z.namelist(), sep="\n"); print(z.read("assets/nuit/sky/test_pano_day.json").decode()[:200])
im = Image.open(io.BytesIO(z.read("assets/test_pano/textures/sky/day.png"))); print(im.size)
