from pathlib import Path
import sys

from PyInstaller.utils.hooks import collect_data_files


ROOT = Path(SPECPATH).parent
APP_NAME = "LumaMatrixStudio"
ICON = ROOT / "assets" / "icon.png"

datas = collect_data_files("pyqtgraph")
datas += [
    (str(ROOT / "README.md"), "."),
    (str(ROOT / "LICENSE"), "."),
    (str(ROOT / "THIRD_PARTY_NOTICES.md"), "."),
]

a = Analysis(
    [str(ROOT / "src" / "luma_matrix_studio" / "__main__.py")],
    pathex=[str(ROOT / "src")],
    binaries=[],
    datas=datas,
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["PyQt5", "PyQt6", "PySide2", "matplotlib"],
    noarchive=False,
    optimize=1,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=APP_NAME,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    icon=str(ICON),
)

collection = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name=APP_NAME,
)

if sys.platform == "darwin":
    app = BUNDLE(
        collection,
        name=f"{APP_NAME}.app",
        icon=str(ICON),
        bundle_identifier="org.lumatools.lumamatrixstudio",
        info_plist={
            "CFBundleName": "Luma Matrix Studio",
            "CFBundleDisplayName": "Luma Matrix Studio",
            "CFBundleShortVersionString": "0.2.1",
            "NSHighResolutionCapable": True,
            "NSRequiresAquaSystemAppearance": False,
        },
    )
