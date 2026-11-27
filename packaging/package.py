#!/usr/bin/env python3
"""Assemble a distributable DeepBryo bundle for the current operating system.

    python packaging/package.py --bin-dir target/release --ort-dir dist/ort \
        [--model-dir models/deepbryo-tiny] --out dist --name linux-x64

Layout
  Windows  DeepBryo/deepbryo.exe, deepbryo-cli.exe, onnxruntime.dll, DirectML.dll, models/...   -> .zip
  Linux    DeepBryo/deepbryo, deepbryo-cli, lib/libonnxruntime.so, models/...                    -> .tar.gz
  macOS    DeepBryo.app/Contents/{MacOS,Frameworks,Resources/models}                             -> .zip

The application looks for ONNX Runtime and the model in exactly these places,
so the bundle runs from wherever it is unpacked.  Without --model-dir the
bundle is built without a model and the app asks for the model folder.
"""
import argparse
import os
import platform
import plistlib
import shutil
import subprocess
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def version() -> str:
    for line in (ROOT / "Cargo.toml").read_text().splitlines():
        if line.startswith("version"):
            return line.split('"')[1]
    raise SystemExit("version not found in Cargo.toml")


def copy_model(model_dir, dest: Path):
    if not model_dir:
        return
    model_dir = Path(model_dir)
    if not (model_dir / "model.json").is_file():
        raise SystemExit(f"{model_dir} has no model.json")
    target = dest / model_dir.name
    target.mkdir(parents=True, exist_ok=True)
    for f in model_dir.iterdir():
        if f.suffix in (".onnx", ".json"):
            shutil.copy2(f, target / f.name)


def zip_dir(folder: Path, archive: Path):
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(folder.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(folder.parent))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin-dir", type=Path, default=ROOT / "target" / "release")
    ap.add_argument("--ort-dir", type=Path, required=True)
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--out", type=Path, default=ROOT / "dist")
    ap.add_argument("--name", required=True, help="suffix of the archive, e.g. windows-x64")
    args = ap.parse_args()

    ver = version()
    system = platform.system()
    args.out.mkdir(parents=True, exist_ok=True)
    readme = (
        "DeepBryo " + ver + "\n\n"
        "Start the 'deepbryo' application; 'deepbryo-cli' processes whole folders\n"
        "from a terminal (run it with --help).\n\n"
        "Documentation: " + "https://github.com/agporto/DeepBryo\n"
    )

    if system == "Darwin":
        app = args.out / "DeepBryo.app"
        shutil.rmtree(app, ignore_errors=True)
        macos, frameworks, resources = (app / "Contents" / d for d in ("MacOS", "Frameworks", "Resources"))
        for d in (macos, frameworks, resources):
            d.mkdir(parents=True)
        for b in ("deepbryo", "deepbryo-cli"):
            shutil.copy2(args.bin_dir / b, macos / b)
        for lib in args.ort_dir.iterdir():
            shutil.copy2(lib, frameworks / lib.name)
        shutil.copy2(ROOT / "assets" / "icon.icns", resources / "icon.icns")
        shutil.copy2(ROOT / "LICENSE", resources / "LICENSE")
        copy_model(args.model_dir, resources / "models")
        info = {
            "CFBundleName": "DeepBryo",
            "CFBundleDisplayName": "DeepBryo",
            "CFBundleIdentifier": "io.github.agporto.deepbryo",
            "CFBundleExecutable": "deepbryo",
            "CFBundleIconFile": "icon",
            "CFBundlePackageType": "APPL",
            "CFBundleShortVersionString": ver,
            "CFBundleVersion": ver,
            "LSMinimumSystemVersion": "13.0",
            "NSHighResolutionCapable": True,
            "CFBundleDocumentTypes": [
                {
                    "CFBundleTypeName": "Image",
                    "CFBundleTypeRole": "Viewer",
                    "LSItemContentTypes": ["public.jpeg", "public.png", "public.tiff", "com.microsoft.bmp"],
                }
            ],
        }
        with open(app / "Contents" / "Info.plist", "wb") as f:
            plistlib.dump(info, f)
        # ad-hoc signature: required on Apple Silicon for the app to start
        subprocess.run(["codesign", "--force", "--deep", "--sign", "-", str(app)], check=True)
        archive = args.out / f"DeepBryo-{ver}-{args.name}.zip"
        archive.unlink(missing_ok=True)
        subprocess.run(["ditto", "-c", "-k", "--keepParent", str(app), str(archive)], check=True)
    else:
        folder = args.out / "DeepBryo"
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        exe = ".exe" if system == "Windows" else ""
        for b in ("deepbryo", "deepbryo-cli"):
            shutil.copy2(args.bin_dir / f"{b}{exe}", folder / f"{b}{exe}")
        # Windows resolves DLLs from the executable's folder
        lib_dir = folder if system == "Windows" else folder / "lib"
        lib_dir.mkdir(exist_ok=True)
        for lib in args.ort_dir.iterdir():
            shutil.copy2(lib, lib_dir / lib.name)
        copy_model(args.model_dir, folder / "models")
        shutil.copy2(ROOT / "LICENSE", folder / "LICENSE.txt")
        (folder / "README.txt").write_text(readme)
        if system == "Windows":
            archive = args.out / f"DeepBryo-{ver}-{args.name}.zip"
            archive.unlink(missing_ok=True)
            zip_dir(folder, archive)
        else:
            shutil.copy2(ROOT / "assets" / "icon-256.png", folder / "deepbryo.png")
            shutil.copy2(ROOT / "packaging" / "deepbryo.desktop", folder / "deepbryo.desktop")
            for b in ("deepbryo", "deepbryo-cli"):
                os.chmod(folder / b, 0o755)
            archive = args.out / f"DeepBryo-{ver}-{args.name}.tar.gz"
            archive.unlink(missing_ok=True)
            with tarfile.open(archive, "w:gz") as t:
                t.add(folder, arcname="DeepBryo")
    print(f"wrote {archive} ({archive.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
