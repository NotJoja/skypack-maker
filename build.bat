@echo off
rem Builds dist\SkyPackMaker.exe (single file)
python -m pip install -r requirements.txt pyinstaller
python -m PyInstaller --noconfirm --clean SkyPackMaker.spec
