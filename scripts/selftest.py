import sys, time, zipfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from PIL import Image
from skypack import cutout, render as R
from skypack.pack import build_pack
src = Path(sys.argv[1]); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
imgs = [Image.open(p) for p in sorted(src.glob("*.jpg"))][:2]
t = time.time()
cuts = [cutout.remove_background(i) for i in imgs]; print("cutout", round(time.time() - t, 1), "s")
for i, c in enumerate(cuts): c.save(out / f"cut{i}.png")
arr = [R.prepare_sprite(c) for c in cuts]
spec = R.SkySpec(sprites=R.place_sprites(arr, 1.0, 11), color="#f6a0c8")
t = time.time()
day = R.render_sheet(spec, "day", 256, only=[2, 3, 4, 5]); night = R.render_sheet(spec, "night", 256, only=[2, 3, 4, 5])
print("preview", round(time.time() - t, 1), "s")
Image.fromarray(R.side_strip(day)).save(out / "day_strip.png"); Image.fromarray(R.side_strip(night)).save(out / "night_strip.png")
