# Sky Pack Maker

Desktop tool that builds a Minecraft custom-sky resource pack (Nuit format) with 1-4 of your characters.

- Run: `dist\SkyPackMaker.exe` - a single ~78 MB file you can share as is (or `python app.py`)
- Characters: drop 1-4 images; optional background removal (isnet-anime run directly via onnxruntime; the model downloads once to `~/.u2net`, ~170 MB).
- Sky: pick a colour, or upload a panorama (2:1) / a 3x2 cube sheet.
- Versions: 1.21.11, 26.2, 26.3. All need the Nuit mod (Fabric or NeoForge).
- Output: `<name>.zip`, put it in `.minecraft/resourcepacks` (the app can install it for you).

Icon: `python scripts/make_icon.py` regenerates `assets/icon.ico` / `.png`.

Build the exe: `build.bat` (uses `SkyPackMaker.spec`, one-file build with a splash screen). Headless check of the built exe:
`SkyPackMaker.exe --selftest out.txt`.

Layout: `skypack/render.py` (sky + characters), `skypack/cutout.py` (background removal), `skypack/pack.py` (zip + Nuit JSON), `ui/index.html`, `app.py`.
Note: pack.mcmeta format numbers are the broad range that worked on 26.2; not verified on 1.21.11 / 26.3.
