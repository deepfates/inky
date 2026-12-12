"""Download the prebuilt llama.cpp libraries that match the installed llama-cpp-python.

The Windows ``llama-cpp-python`` wheel is CPU-only. llama.cpp publishes CUDA
builds of every release; this script fetches the one built from the exact
llama.cpp commit that the installed ``llama-cpp-python`` bindings were generated
from (so the C ABI matches) and unpacks it into ``backend/vendor/llama.cpp``,
which the llama.cpp engine picks up automatically.

    python scripts/setup_llama_cpp.py                # CUDA 12.4 (NVIDIA driver >= 551)
    python scripts/setup_llama_cpp.py --variant cuda-13.5
    python scripts/setup_llama_cpp.py --variant vulkan
"""

from __future__ import annotations

import argparse
import io
import shutil
import sys
import urllib.request
import zipfile
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

# llama-cpp-python release -> llama.cpp release tag built from its vendored commit
LLAMA_CPP_TAGS = {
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
    parser.add_argument("--tag", help="llama.cpp release tag (defaults to the one matching llama-cpp-python)")
    args = parser.parse_args()

    if sys.platform != "win32":
        print(
            "Prebuilt llama.cpp downloads are only automated on Windows.\n"
            "On Linux, build the bindings with CUDA instead:\n"
            '  CMAKE_ARGS="-DGGML_CUDA=on" pip install --force-reinstall --no-cache-dir "llama-cpp-python>=0.3.38"'
        )
        return 1

    tag = args.tag
    if not tag:
        try:
            installed = version("llama-cpp-python")
        except PackageNotFoundError:
            print("llama-cpp-python is not installed; run `pip install -r requirements.txt` first.")
            return 1
        tag = LLAMA_CPP_TAGS.get(installed)
        if not tag:
            print(f"No known llama.cpp release for llama-cpp-python {installed}; pass --tag bNNNN explicitly.")
            return 1

    assets = [f"llama-{tag}-bin-win-{args.variant}-x64.zip"]
    if args.variant.startswith("cuda"):
        assets.append(f"cudart-llama-bin-win-{args.variant}-x64.zip")

    if DEST.exists():
        try:
            shutil.rmtree(DEST)
        except PermissionError:
            print(f"Could not replace {DEST}; stop the running Inky server first.")
            return 1
    DEST.mkdir(parents=True)
    print(f"Installing llama.cpp {tag} ({args.variant}) into {DEST}")
    for asset in assets:
        with zipfile.ZipFile(io.BytesIO(_download(f"{RELEASES}/{tag}/{asset}"))) as zf:
            for member in zf.infolist():
                name = Path(member.filename).name
                if member.is_dir() or not name.lower().endswith(".dll"):
                    continue
                (DEST / name).write_bytes(zf.read(member))
    print("Done. The llama.cpp engine loads these libraries automatically.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
