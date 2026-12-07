import sys, time, cProfile, pstats
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from PIL import Image
import numpy as np
from skypack import render as R
src = Path(sys.argv[1]); S = int(sys.argv[2])
cuts = [Image.open(p).convert("RGBA") for p in sorted(Path(sys.argv[3]).glob("cut*.png"))]
spec = R.SkySpec(sprites=R.place_sprites([R.prepare_sprite(c) for c in cuts]))
t = time.time(); a = R.render_sheet(spec, "day", S); print("day", S, round(time.time()-t,1), "s")
Image.fromarray(a).save(sys.argv[4])
if len(sys.argv) > 5:
    cProfile.run("R.render_sheet(spec,'day',512)", "p.out"); pstats.Stats("p.out").sort_stats("cumtime").print_stats(12)
