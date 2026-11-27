#!/usr/bin/env python3
"""Download the ONNX Runtime shared libraries that DeepBryo ships with.

The libraries are taken from Microsoft's official Python wheels on PyPI
(they contain the same C library as the release archives), so one script
covers every platform:

    python packaging/fetch_onnxruntime.py --target linux-x64      --out dist/ort
    python packaging/fetch_onnxruntime.py --target linux-x64-cuda --out dist/ort
    python packaging/fetch_onnxruntime.py --target macos-universal --out dist/ort
    python packaging/fetch_onnxruntime.py --target windows-x64    --out dist/ort

Targets
  linux-x64        CPU build
  linux-x64-cuda   adds the CUDA provider (needs the CUDA 13 runtime and cuDNN on the machine)
  linux-arm64      CPU build
  macos-universal  arm64 + x86_64 merged with lipo (CoreML built in); macOS 13+
  macos-arm64      Apple Silicon only
  windows-x64      DirectML build (any DirectX 12 GPU, falls back to the CPU)

DeepBryo needs ONNX Runtime 1.23 or newer.
"""
import argparse
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

# (package, version, pip platform tags, files to keep)
TARGETS = {
    "linux-x64": [("onnxruntime", "1.32.0", ["manylinux_2_28_x86_64", "manylinux_2_27_x86_64"])],
    "linux-arm64": [("onnxruntime", "1.32.0", ["manylinux_2_28_aarch64", "manylinux_2_27_aarch64"])],
    "linux-x64-cuda": [("onnxruntime-gpu", "1.32.0", ["manylinux_2_28_x86_64", "manylinux_2_27_x86_64"])],
    # 1.23.2 is the last release with wheels for Intel Macs
    "macos-universal": [
        ("onnxruntime", "1.23.2", ["macosx_13_0_arm64"]),
        ("onnxruntime", "1.23.2", ["macosx_13_0_x86_64"]),
    ],
    "macos-arm64": [("onnxruntime", "1.23.2", ["macosx_13_0_arm64"])],
    # the DirectML build is published separately and lags behind
    "windows-x64": [("onnxruntime-directml", "1.24.4", ["win_amd64"])],
}
SKIP = ("pybind11", "tensorrt")


def download(package, version, platforms, dest: Path) -> Path:
    cmd = [sys.executable, "-m", "pip", "download", f"{package}=={version}", "--no-deps",
           "--only-binary=:all:", "--python-version", "3.12", "--implementation", "cp", "-d", str(dest)]
    for p in platforms:
        cmd += ["--platform", p]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    wheels = list(dest.glob("*.whl"))
    if len(wheels) != 1:
        raise SystemExit(f"expected one wheel for {package} {version} {platforms}, got {wheels}")
    return wheels[0]


def extract_libs(wheel: Path, dest: Path) -> list[Path]:
    out = []
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(wheel) as z:
        for name in z.namelist():
            base = name.rsplit("/", 1)[-1]
            if "/capi/" not in name or any(s in base for s in SKIP):
                continue
            if base.endswith(".dll") or base.endswith(".dylib") or ".so" in base:
                target = dest / base
                with z.open(name) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                out.append(target)
    if not out:
        raise SystemExit(f"no libraries found in {wheel.name}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", required=True, choices=sorted(TARGETS))
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        per_wheel = []
        for i, (package, version, platforms) in enumerate(TARGETS[args.target]):
            wheel = download(package, version, platforms, tmp / f"w{i}")
            per_wheel.append(extract_libs(wheel, tmp / f"x{i}"))
            print(f"{wheel.name}: {', '.join(p.name for p in per_wheel[-1])}")

        if args.target == "macos-universal":
            arm, intel = (next(p for p in libs if p.name.startswith("libonnxruntime")) for libs in per_wheel)
            subprocess.run(["lipo", "-create", str(arm), str(intel), "-output", str(out / "libonnxruntime.dylib")], check=True)
        else:
            for lib in per_wheel[0]:
                name = lib.name
                # give the main library its plain name
                if name.startswith("libonnxruntime.") and "providers" not in name:
                    name = "libonnxruntime.dylib" if name.endswith(".dylib") else "libonnxruntime.so"
                shutil.copy2(lib, out / name)
    print(f"{args.target}: " + ", ".join(sorted(p.name for p in out.iterdir())))


if __name__ == "__main__":
    main()
