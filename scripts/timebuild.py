import sys, time, base64, io
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from PIL import Image
import app
T = Path(sys.argv[1]); api = app.Api()
def uri(p):
    return "data:image/png;base64," + base64.b64encode(open(p, "rb").read()).decode()
ids = [api.add_image(f"c{i}.png", uri(T / f"cut{i}.png"))["id"] for i in (0, 1)]
for q in ("standard", "high", "ultra"):
    s = {"images": [{"id": i, "remove_bg": False} for i in ids], "mode": "color", "color": "#f6a0c8", "name": "T_" + q, "version": "26.2",
         "quality": q, "out_dir": str(T / "out"), "hide_clouds": True}
    t = time.time(); pv = api.preview(s); tp = time.time() - t
    t = time.time(); r = api.build(s); print(q, "preview", round(tp, 1), "s | build", round(time.time() - t, 1), "s", r.get("mb"), "MB", r.get("error", ""))
