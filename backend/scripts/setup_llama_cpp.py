"""Download the tested prebuilt llama.cpp libraries for llama-cpp-python.

The Windows ``llama-cpp-python`` wheel is CPU-only. llama.cpp publishes CUDA
builds of every release. This script installs the tested DLL release into
``backend/vendor/llama.cpp``. Its C API works with the pinned Python bindings,
but it is not built from the same llama.cpp source commit; private loop-pass
control is enabled only for this recorded, hash-verified pair.

    python scripts/setup_llama_cpp.py                # CUDA 12.4 (NVIDIA driver >= 551)
    python scripts/setup_llama_cpp.py --variant cuda-13.5
    python scripts/setup_llama_cpp.py --variant vulkan
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import urllib.request
import zipfile
import uuid
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path, PurePosixPath

# Supported llama-cpp-python release -> tested llama.cpp DLL release.
# The DLL release is not the same source revision as the Python wheel's submodule;
# the C API pair is runtime-tested, but private-structure features remain guarded.
SUPPORTED_LLAMA_CPP_RELEASES = {
    "0.3.38": "b13041",
}

DEST = Path(__file__).resolve().parent.parent / "vendor" / "llama.cpp"
RELEASES = "https://github.com/ggml-org/llama.cpp/releases/download"


def _download(url: str) -> bytes:
    print(f"  downloading {url}", flush=True)
    with urllib.request.urlopen(url) as resp:
        return resp.read()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", default="cuda-12.4", help="cuda-12.4 (default), cuda-13.5, vulkan or cpu")
    parser.add_argument("--tag", help="llama.cpp release tag (defaults to the tested release for this binding)")
    args = parser.parse_args()

    if sys.platform != "win32":
        print(
            "Prebuilt llama.cpp downloads are only automated on Windows.\n"
            "On Linux, build the bindings with CUDA instead:\n"
            '  CMAKE_ARGS="-DGGML_CUDA=on" pip install --force-reinstall --no-cache-dir "llama-cpp-python==0.3.38"'
        )
        return 1

    tag = args.tag
    if not tag:
        try:
            installed = version("llama-cpp-python")
        except PackageNotFoundError:
            print("llama-cpp-python is not installed; run `pip install -r requirements.txt` first.")
            return 1
        tag = SUPPORTED_LLAMA_CPP_RELEASES.get(installed)
        if not tag:
            print(f"No known llama.cpp release for llama-cpp-python {installed}; pass --tag bNNNN explicitly.")
            return 1

    assets = [f"llama-{tag}-bin-win-{args.variant}-x64.zip"]
    if args.variant.startswith("cuda"):
        assets.append(f"cudart-llama-bin-win-{args.variant}-x64.zip")

    DEST.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".llama.cpp-stage-", dir=DEST.parent))
    backup = DEST.parent / f".llama.cpp-backup-{uuid.uuid4().hex}"
    try:
        print(f"Preparing llama.cpp {tag} ({args.variant}) in {DEST}")
        dlls = set()
        for asset in assets:
            with zipfile.ZipFile(io.BytesIO(_download(f"{RELEASES}/{tag}/{asset}"))) as zf:
                bad_member = zf.testzip()
                if bad_member:
                    raise RuntimeError(f"Corrupt entry in {asset}: {bad_member}")
                for member in zf.infolist():
                    name = PurePosixPath(member.filename).name
                    if member.is_dir() or not name.lower().endswith(".dll"):
                        continue
                    (stage / name).write_bytes(zf.read(member))
                    dlls.add(name.lower())
        required = {"llama.dll", "ggml.dll", "ggml-base.dll"}
        if args.variant.startswith("cuda"):
            required.add("ggml-cuda.dll")
        missing = required - dlls
        if missing:
            raise RuntimeError(f"Release archives are missing required DLLs: {', '.join(sorted(missing))}")
        binding_version = version("llama-cpp-python")
        manifest = {
            "llamaCppTag": tag,
            "variant": args.variant,
            "llamaCppPythonVersion": binding_version,
            "sha256": {
                "llama.dll": hashlib.sha256((stage / "llama.dll").read_bytes()).hexdigest(),
            },
        }
        (stage / "inky-build.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        if DEST.exists():
            os.replace(DEST, backup)
        try:
            os.replace(stage, DEST)
        except Exception:
            if backup.exists() and not DEST.exists():
                os.replace(backup, DEST)
            raise
        if backup.exists():
            shutil.rmtree(backup, ignore_errors=True)
    except PermissionError:
        print(f"Could not replace {DEST}; stop the running Inky server first.")
        return 1
    finally:
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)
    print("Done. The llama.cpp engine loads these libraries automatically.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
