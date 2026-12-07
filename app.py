"""Sky Pack Maker - desktop app entry point (pywebview + HTML UI)."""
from __future__ import annotations

import base64
import io
import json
import os
import shutil
import sys
import threading
import uuid
from pathlib import Path

import webview
from PIL import Image

from skypack import render as R
from skypack.pack import VERSIONS, build_pack, slugify

Image.MAX_IMAGE_PIXELS = None
ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).parent))


def _data_uri(im: Image.Image, fmt="JPEG", q=88) -> str:
    b = io.BytesIO()
    if fmt == "JPEG":
        im.convert("RGB").save(b, "JPEG", quality=q)
        mime = "image/jpeg"
    else:
        im.save(b, "PNG")
        mime = "image/png"
    return f"data:{mime};base64," + base64.b64encode(b.getvalue()).decode()


def _decode(data_url: str) -> Image.Image:
    raw = base64.b64decode(data_url.split(",", 1)[1])
    im = Image.open(io.BytesIO(raw))
    im.load()
    return im


class Api:
    def __init__(self):
        self._window: webview.Window | None = None
        self._images: dict[str, Image.Image] = {}
        self._names: dict[str, str] = {}
        self._cuts: dict[str, Image.Image] = {}
        self._sprites: dict[tuple, object] = {}
        self._bases: dict[str, Image.Image] = {}
        self._lock = threading.Lock()
        self._last_output: Path | None = None

    # ------------------------------------------------------------------ helpers
    def _js(self, code: str):
        if self._window:
            try:
                self._window.evaluate_js(code)
            except Exception:
                pass

    def _status(self, text: str, pct: float | None = None):
        self._js(f"window.onStatus && window.onStatus({json.dumps(text)}, {json.dumps(pct)})")

    # ------------------------------------------------------------------ images
    def add_image(self, name: str, data_url: str) -> dict:
        from skypack import cutout
        im = _decode(data_url)
        iid = uuid.uuid4().hex[:8]
        self._images[iid] = im
        self._names[iid] = name
        thumb = im.convert("RGBA")
        thumb.thumbnail((360, 360))
        return {"id": iid, "name": name, "has_alpha": cutout.has_real_alpha(im),
                "thumb": _data_uri(thumb, "PNG"), "w": im.width, "h": im.height}

    def drop_image(self, iid: str):
        for d in (self._images, self._names, self._cuts):
            d.pop(iid, None)
        for k in [k for k in self._sprites if k[0] == iid]:
            self._sprites.pop(k, None)
        return True

    def add_base(self, name: str, data_url: str) -> dict:
        im = _decode(data_url).convert("RGB")
        bid = uuid.uuid4().hex[:8]
        self._bases[bid] = im
        t = im.copy()
        t.thumbnail((480, 480))
        r = im.width / im.height
        kind = "cube" if abs(r - 1.5) < 0.04 else "panorama"
        return {"id": bid, "name": name, "thumb": _data_uri(t), "kind": kind, "w": im.width, "h": im.height}

    def drop_base(self, bid: str):
        self._bases.pop(bid, None)
        return True

    def model_ready(self) -> bool:
        from skypack import cutout
        return cutout.model_ready()

    def cutout_preview(self, iid: str) -> dict:
        """Run background removal for one image (cached) and return a preview."""
        cut = self._get_cut(iid)
        t = cut.copy()
        t.thumbnail((360, 360))
        return {"id": iid, "thumb": _data_uri(t, "PNG")}

    def _get_cut(self, iid: str) -> Image.Image:
        from skypack import cutout
        if iid in self._cuts:
            return self._cuts[iid]
        with self._lock:
            if iid in self._cuts:
                return self._cuts[iid]
            if not cutout.model_ready():
                self._status("Downloading the background-removal model (one time, ~170 MB)...", None)
            else:
                self._status("Removing background...", None)
            self._cuts[iid] = cutout.remove_background(self._images[iid])
            self._status("", None)
        return self._cuts[iid]

    def _sprite_arrays(self, items: list[dict], sea: bool = True):
        out = []
        for it in items:
            iid = it["id"]
            key = (iid, bool(it.get("remove_bg")), sea)
            if key not in self._sprites:
                src = self._get_cut(iid) if it.get("remove_bg") else self._images[iid]
                self._sprites[key] = R.prepare_sprite(src, fade_bottom=0.10 if sea else 0.28)
            out.append(self._sprites[key])
        return out

    def _spec(self, s: dict) -> R.SkySpec:
        arrays = self._sprite_arrays(s.get("images", [])[:4], bool(s.get("cloud_sea", True)))
        sprites = R.place_sprites(arrays, float(s.get("size", 1.0)), float(s.get("elevation", 11)))
        base = None
        if s.get("mode") == "custom" and s.get("base_id") in self._bases:
            base = R.BaseSky(self._bases[s["base_id"]])
        return R.SkySpec(sprites=sprites, color=s.get("color", "#f6a0c8"), base=base,
                         cloud_sea=bool(s.get("cloud_sea", True)), clouds=bool(s.get("clouds", True)),
                         stars=bool(s.get("stars", True)))

    # ------------------------------------------------------------------ preview / build
    def preview(self, s: dict) -> dict:
        spec = self._spec(s)
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=2) as ex:
            fd = ex.submit(R.render_sheet, spec, "day", 256, [2, 3, 4, 5])
            fn = ex.submit(R.render_sheet, spec, "night", 256, [2, 3, 4, 5])
            day, night = R.side_strip(fd.result()), R.side_strip(fn.result())
        return {"day": _data_uri(Image.fromarray(day)), "night": _data_uri(Image.fromarray(night))}

    def default_dir(self) -> str:
        d = Path.home() / "Documents" / "SkyPacks"
        return str(d)

    def choose_dir(self) -> str | None:
        r = self._window.create_file_dialog(webview.FOLDER_DIALOG, directory=str(Path.home() / "Documents"))
        return r[0] if r else None

    def build(self, s: dict) -> dict:
        try:
            name = (s.get("name") or "My Sky").strip()
            version = s.get("version", "26.2")
            size = {"standard": 1024, "high": 1536, "ultra": 2048}.get(s.get("quality", "high"), 1536)
            out_dir = Path(s.get("out_dir") or self.default_dir())
            spec = self._spec(s)
            total = 12
            done = [0]

            def tick(_):
                done[0] += 1
                self._status("Painting the sky...", min(0.95, done[0] / total))

            self._status("Painting the sky...", 0.0)
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=2) as ex:  # day and night are independent
                fd = ex.submit(R.render_sheet, spec, "day", size, None, tick)
                fn = ex.submit(R.render_sheet, spec, "night", size, None, tick)
                day, night = Image.fromarray(fd.result()), Image.fromarray(fn.result())
            icon = Image.fromarray(R.render_sheet(spec, "day", 512, only=[2])[0:512, 1024:1536])
            self._status("Packing...", 0.97)
            out = build_pack(out_dir / f"{name}.zip", name, version, day, night, icon, bool(s.get("hide_clouds", True)))
            self._last_output = out
            self._status("", None)
            return {"ok": True, "path": str(out), "mb": round(out.stat().st_size / 1e6, 1)}
        except Exception as e:  # noqa: BLE001
            self._status("", None)
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}

    def mc_packs_dir(self) -> str | None:
        p = Path(os.environ.get("APPDATA", "")) / ".minecraft" / "resourcepacks"
        return str(p) if p.exists() else None

    def install(self) -> dict:
        d = self.mc_packs_dir()
        if not self._last_output or not d:
            return {"ok": False, "error": "Minecraft resourcepacks folder not found."}
        dest = Path(d) / self._last_output.name
        shutil.copy2(self._last_output, dest)
        return {"ok": True, "path": str(dest)}

    def reveal(self):
        if self._last_output and sys.platform == "win32":
            os.startfile(self._last_output.parent)  # noqa: S606
        return True

    def versions(self):
        return {k: {"label": v[0], "nuit": v[1]} for k, v in VERSIONS.items()}


def _close_splash(*_):
    """Close PyInstaller's startup splash (only exists in the one-file exe)."""
    try:
        import pyi_splash  # noqa: PLC0415
        pyi_splash.close()
    except Exception:  # noqa: BLE001
        pass


def selftest(out: str):
    """Headless check used on the frozen exe: cutout + render + pack."""
    import traceback
    log = []
    try:
        from skypack import cutout
        im = Image.new("RGB", (300, 400), (240, 240, 240))
        from PIL import ImageDraw
        ImageDraw.Draw(im).ellipse((80, 60, 220, 340), fill=(200, 60, 90))
        cut = cutout.remove_background(im)
        log.append(f"cutout ok {cut.size}")
        spec = R.SkySpec(sprites=R.place_sprites([R.prepare_sprite(cut)]))
        R.render_sheet(spec, "night", 128)
        log.append("render ok")
    except Exception:
        log.append(traceback.format_exc())
    Path(out).write_text(chr(10).join(log), encoding="utf8")


def main():
    if "--selftest" in sys.argv:
        _close_splash()
        return selftest(sys.argv[sys.argv.index("--selftest") + 1])
    api = Api()
    index = ROOT / "ui" / "index.html"
    win = webview.create_window(
        "Sky Pack Maker", url=str(index), js_api=api, width=1240, height=820,
        min_size=(1040, 700), background_color="#0e0b14",
    )
    api._window = win
    win.events.loaded += _close_splash
    if "--uitest" in sys.argv:  # headless-ish check: did the UI boot and bind the API?
        out = sys.argv[sys.argv.index("--uitest") + 1]

        def probe():
            import time
            time.sleep(8)
            try:
                n = win.evaluate_js("document.querySelectorAll('.sw').length")
                v = win.evaluate_js("typeof window.pywebview.api.add_image")
                Path(out).write_text(f"swatches={n} add_image={v}")
            finally:
                win.destroy()
        threading.Thread(target=probe, daemon=True).start()
    icon = ROOT / "assets" / "icon.ico"
    webview.start(debug="--debug" in sys.argv, icon=str(icon) if icon.exists() else None)


if __name__ == "__main__":
    main()
