# -*- mode: python ; coding: utf-8 -*-
# One-file build: pyinstaller --noconfirm SkyPackMaker.spec  ->  dist/SkyPackMaker.exe
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

a = Analysis(
    ['app.py'],
    datas=[('ui', 'ui'), ('assets', 'assets')] + collect_data_files('onnxruntime'),
    binaries=collect_dynamic_libs('onnxruntime'),
    hiddenimports=['webview.platforms.edgechromium', 'onnxruntime.capi._pybind_state'],
    # rembg's alpha-matting stack is not used: we run the isnet-anime model directly
    excludes=['rembg', 'pymatting', 'numba', 'llvmlite', 'scipy', 'skimage', 'pooch',
              'matplotlib', 'pandas', 'IPython', 'jupyter', 'pytest'],
    noarchive=False,
)
# OpenCV's video I/O plugin (~41 MB) is never used
a.binaries = [b for b in a.binaries if 'opencv_videoio_ffmpeg' not in b[0].lower()]
pyz = PYZ(a.pure)
splash = Splash('assets/splash.png', binaries=a.binaries, datas=a.datas, text_pos=None, always_on_top=False)
exe = EXE(
    pyz, a.scripts, a.binaries, a.datas, splash, splash.binaries, [],
    name='SkyPackMaker', icon='assets/icon.ico',
    console=False, upx=False, runtime_tmpdir=None,
)
