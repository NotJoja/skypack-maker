@echo off
rem Builds dist\SkyPackMaker\SkyPackMaker.exe
python -m pip install -r requirements.txt pyinstaller
python -m PyInstaller --noconfirm --clean --windowed --name SkyPackMaker ^
  --add-data "ui;ui" ^
  --collect-all rembg --collect-all pymatting --collect-submodules onnxruntime --collect-data onnxruntime ^
  --hidden-import webview.platforms.edgechromium ^
  app.py
