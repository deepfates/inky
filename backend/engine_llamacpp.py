"""llama.cpp inference engine for Inky (NVIDIA CUDA on Windows / Linux, or CPU).

Implements the same public interface as the MLX engine in ``engine.py`` on top of
the llama.cpp C API (via the ``llama-cpp-python`` ctypes bindings) and a GGUF
build of Inkling-2-Mini-Base:

- Full-vocabulary logits for exact per-token logprobs, top-K and entropy
- Batched parallel sibling decoding (one llama.cpp sequence per branch)
- Prefix sharing through llama.cpp sequences (``seq_cp``) with an LRU of cached prompts
- Loop-pass override (1-N passes) with one llama.cpp context per pass count, so
  Loop Lens, loop deltas, contrastive steering and the 1x-4x race all work
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import re
import struct
import sys
import threading
import time
from collections import OrderedDict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Generator

import numpy as np

from params import SampleParams

DEFAULT_GGUF_REPO = "AtomicChat/Inkling-2-Mini-Base-GGUF"
DEFAULT_GGUF_FILE = "Inkling-2-Mini-Base-AD-IQ2_XXS.gguf"
MODEL_ID = DEFAULT_GGUF_REPO

BACKEND_DIR = Path(__file__).resolve().parent
VENDORED_LIB_DIR = BACKEND_DIR / "vendor" / "llama.cpp"
SUPPORTED_LLAMA_CPP_TAG = "b13041"
SUPPORTED_BINDINGS_VERSION = "0.3.38"


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def _env_enabled(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _verified_loop_pass_build() -> bool:
    if _env_enabled("INKY_DISABLE_LOOP_PASS_CONTROL"):
        return False
    try:
        if version("llama-cpp-python") != SUPPORTED_BINDINGS_VERSION:
            return False
    except PackageNotFoundError:
        return False

    lib_dir = Path(_Native.lib_dir or "").resolve()
    if sys.platform != "win32" or lib_dir != VENDORED_LIB_DIR.resolve():
        return _env_enabled("INKY_ENABLE_UNVERIFIED_LOOP_PASS_CONTROL")

    try:
        manifest = json.loads((lib_dir / "inky-build.json").read_text(encoding="utf-8"))
        if (
            manifest.get("llamaCppTag") != SUPPORTED_LLAMA_CPP_TAG
            or manifest.get("llamaCppPythonVersion") != SUPPORTED_BINDINGS_VERSION
            or version("llama-cpp-python") != manifest["llamaCppPythonVersion"]
        ):
            return False
        expected = manifest["sha256"]["llama.dll"]
        actual = hashlib.sha256((lib_dir / "llama.dll").read_bytes()).hexdigest()
        return actual == expected
    except (OSError, KeyError, TypeError, ValueError):
        return False


# --------------------------------------------------------------------------------------
# GGUF header (metadata + tensor sizes) without loading tensor data
# --------------------------------------------------------------------------------------

_GGUF_SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def read_gguf_header(path: str) -> tuple[dict[str, Any], dict[str, int]]:
    """Return (metadata, tensor_name -> byte size) from a GGUF file header."""
    with open(path, "rb") as f:

        def rd(fmt: str):
            fmt = "<" + fmt
            return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

        def rstr() -> str:
            return f.read(rd("Q")).decode("utf-8", "replace")

        def rval(t: int):
            if t == 8:
                return rstr()
            if t == 9:
                item_t, n = rd("I"), rd("Q")
                vals = [rval(item_t) for _ in range(n)]
                return vals if n <= 4096 else None
            return rd(_GGUF_SCALARS[t])

        if f.read(4) != b"GGUF":
            raise ValueError(f"{path} is not a GGUF file")
        rd("I")  # version
        n_tensors, n_kv = rd("Q"), rd("Q")
        meta: dict[str, Any] = {}
        for _ in range(n_kv):
            key = rstr()
            meta[key] = rval(rd("I"))
        infos = []
        for _ in range(n_tensors):
            name = rstr()
            n_dims = rd("I")
            for _ in range(n_dims):
                rd("Q")
            rd("I")  # ggml type
            infos.append((rd("Q"), name))
        align = int(meta.get("general.alignment", 32))
        data_start = (f.tell() + align - 1) // align * align
    data_size = os.path.getsize(path) - data_start
    infos.sort()
    sizes = {}
    for i, (off, name) in enumerate(infos):
        end = infos[i + 1][0] if i + 1 < len(infos) else data_size
        sizes[name] = end - off
    return meta, sizes


# --------------------------------------------------------------------------------------
# Library bootstrap
# --------------------------------------------------------------------------------------

_LIB_EXT = {"win32": "dll", "darwin": "dylib"}.get(sys.platform, "so")
_LIB_PREFIX = "" if sys.platform == "win32" else "lib"


def _lib_file(base: str) -> str:
    return f"{_LIB_PREFIX}{base}.{_LIB_EXT}"


class _Native:
    """Lazily loaded llama.cpp + ggml handles."""

    llama: Any = None
    ggml_libs: list[Any] = []
    lib_dir: str | None = None

    @classmethod
    def load(cls) -> Any:
        if cls.llama is not None:
            return cls.llama
        lib_dir = os.environ.get("LLAMA_CPP_LIB_PATH")
        if not lib_dir and (VENDORED_LIB_DIR / _lib_file("llama")).exists():
            lib_dir = str(VENDORED_LIB_DIR)
            os.environ["LLAMA_CPP_LIB_PATH"] = lib_dir

        import llama_cpp  # noqa: E402  (must be imported after LLAMA_CPP_LIB_PATH is set)

        if os.environ.get("INKY_LLAMA_VERBOSE", "0") != "1":
            cls._install_quiet_logger(llama_cpp)

        if not lib_dir:
            lib_dir = str(Path(llama_cpp.__file__).resolve().parent / "lib")
        cls.lib_dir = lib_dir

        for base in ("ggml", "ggml-base"):
            p = Path(lib_dir) / _lib_file(base)
            if p.exists():
                try:
                    cls.ggml_libs.append(ctypes.CDLL(str(p)))
                except OSError:
                    pass

        # Release builds of llama.cpp ship ggml backends (CUDA, CPU variants) as
        # dynamically loaded modules that must be registered before use.
        load_all = cls._ggml_fn("ggml_backend_load_all_from_path", None, [ctypes.c_char_p])
        if load_all is not None:
            load_all(lib_dir.encode())

        llama_cpp.llama_backend_init()
        cls.llama = llama_cpp
        return llama_cpp

    @classmethod
    def _install_quiet_logger(cls, llama_cpp) -> None:
        """Forward only llama.cpp/ggml warnings and errors (set INKY_LLAMA_VERBOSE=1 for everything)."""
        state = {"show": False}

        def log(level: int, text: bytes, _user) -> None:
            if level != 5:  # GGML_LOG_LEVEL_CONT continues the previous message
                state["show"] = level >= 3  # WARN, ERROR
            if state["show"] and text:
                sys.stderr.write(text.decode("utf-8", "replace"))

        cls._log_cb = llama_cpp.llama_log_callback(log)
        llama_cpp.llama_log_set(cls._log_cb, ctypes.c_void_p(0))

    @classmethod
    def _ggml_fn(cls, name: str, restype, argtypes):
        for lib in cls.ggml_libs:
            fn = getattr(lib, name, None)
            if fn is not None:
                fn.restype = restype
                fn.argtypes = argtypes
                return fn
        return None

    @classmethod
    def gpu_devices(cls) -> list[tuple[ctypes.c_void_p, str]]:
        count = cls._ggml_fn("ggml_backend_dev_count", ctypes.c_size_t, [])
        get = cls._ggml_fn("ggml_backend_dev_get", ctypes.c_void_p, [ctypes.c_size_t])
        dtype = cls._ggml_fn("ggml_backend_dev_type", ctypes.c_int, [ctypes.c_void_p])
        desc = cls._ggml_fn("ggml_backend_dev_description", ctypes.c_char_p, [ctypes.c_void_p])
        if not all((count, get, dtype, desc)):
            return []
        out = []
        for i in range(count()):
            dev = get(i)
            if dtype(dev) == 1:  # GGML_BACKEND_DEVICE_TYPE_GPU
                out.append((dev, (desc(dev) or b"").decode("utf-8", "replace")))
        return out

    @classmethod
    def device_memory(cls, dev) -> tuple[int, int]:
        fn = cls._ggml_fn(
            "ggml_backend_dev_memory",
            None,
            [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)],
        )
        if fn is None:
            return 0, 0
        free, total = ctypes.c_size_t(0), ctypes.c_size_t(0)
        fn(dev, ctypes.byref(free), ctypes.byref(total))
        return int(free.value), int(total.value)

    @classmethod
    def cpu_buffer_type(cls):
        by_type = cls._ggml_fn("ggml_backend_dev_by_type", ctypes.c_void_p, [ctypes.c_int])
        buft = cls._ggml_fn("ggml_backend_dev_buffer_type", ctypes.c_void_p, [ctypes.c_void_p])
        if by_type is None or buft is None:
            return None
        dev = by_type(0)  # GGML_BACKEND_DEVICE_TYPE_CPU
        return buft(dev) if dev else None


class _TensorBuftOverride(ctypes.Structure):
    _fields_ = [("pattern", ctypes.c_char_p), ("buft", ctypes.c_void_p)]


# --------------------------------------------------------------------------------------
# Runtime loop-pass control for inkling2_loop
# --------------------------------------------------------------------------------------


class _SelfMemory:
    """Fault-tolerant reads of this process's memory (used to locate model fields)."""

    def __init__(self) -> None:
        self._fd = None
        if sys.platform == "win32":
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            self._rpm = k32.ReadProcessMemory
            self._rpm.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_size_t),
            ]
            self._rpm.restype = ctypes.c_int
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            self._proc = k32.GetCurrentProcess()
        else:
            self._fd = os.open("/proc/self/mem", os.O_RDONLY)

    def read(self, addr: int, size: int) -> bytes | None:
        if self._fd is not None:
            try:
                return os.pread(self._fd, size, addr)
            except OSError:
                return None
        buf = ctypes.create_string_buffer(size)
        got = ctypes.c_size_t(0)
        if not self._rpm(self._proc, ctypes.c_void_p(addr), buf, size, ctypes.byref(got)):
            return buf.raw[: got.value] if got.value else None
        return buf.raw[: got.value]

    def region(self, addr: int) -> tuple[int, int, bool, int] | None:
        if sys.platform == "win32":
            class MemoryBasicInformation(ctypes.Structure):
                _fields_ = [
                    ("base", ctypes.c_void_p),
                    ("allocation_base", ctypes.c_void_p),
                    ("allocation_protect", ctypes.c_ulong),
                    ("region_size", ctypes.c_size_t),
                    ("state", ctypes.c_ulong),
                    ("protect", ctypes.c_ulong),
                    ("kind", ctypes.c_ulong),
                ]

            info = MemoryBasicInformation()
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            query = kernel32.VirtualQuery
            query.argtypes = [ctypes.c_void_p, ctypes.POINTER(MemoryBasicInformation), ctypes.c_size_t]
            query.restype = ctypes.c_size_t
            if not query(ctypes.c_void_p(addr), ctypes.byref(info), ctypes.sizeof(info)):
                return None
            start = int(info.base or 0)
            end = start + int(info.region_size)
            allocation = int(info.allocation_base or 0)
            writable = info.state == 0x1000 and info.protect in {0x04, 0x08, 0x40, 0x80}
            return (start, end, writable, allocation) if start <= addr < end else None

        try:
            with open("/proc/self/maps", encoding="ascii") as maps:
                for line in maps:
                    bounds, perms, *_ = line.split(maxsplit=2)
                    start_s, end_s = bounds.split("-", 1)
                    start, end = int(start_s, 16), int(end_s, 16)
                    if start <= addr < end:
                        return start, end, "w" in perms, start
        except (OSError, ValueError):
            return None
        return None

    def close(self) -> None:
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None


class LoopPassControl:
    """Selects how many loop passes an ``inkling2_loop`` model runs.

    llama.cpp fixes the pass count when a model is loaded, so the model is loaded
    with the maximum pass count (one KV slot per looped layer visit). Each llama.cpp
    context is then created, and always run, with the model's ``n_passes`` and
    ``hparams.n_layer_all`` set to the values a model loaded with that pass count
    would have. The physical weights are shared by every pass count.

    The two fields are located at runtime: ``n_passes`` sits in the
    ``{n_phys, core_start, core_end, n_passes, gate_rank}`` block of
    ``llama_model_inkling2_loop``, and ``n_layer_all`` is confirmed through the
    public ``llama_model_n_layer()`` API before it is ever changed.
    """

    SCAN_BYTES = 4 << 20

    def __init__(self, llama, model, n_phys: int, core_start: int, core_end: int, max_passes: int, gate_rank: int):
        self.llama = llama
        self.model = model
        self.n_phys = n_phys
        self.core = core_end - core_start
        self.max_passes = max_passes
        self.current = max_passes
        base = ctypes.cast(model, ctypes.c_void_p).value
        mem = _SelfMemory()
        try:
            region = mem.region(base)
            if region is None or not region[2]:
                raise RuntimeError("model object is not in a writable memory region")
            self.allocation_base = region[3]
            scan_limit = min(self.SCAN_BYTES, region[1] - base)
            pattern = struct.pack("<iIIII", n_phys, core_start, core_end, max_passes, gate_rank)
            blocks = self._find(mem, base, pattern, scan_limit)
            if len(blocks) != 1:
                raise RuntimeError(f"expected one loop configuration, found {len(blocks)}")
            block = blocks[0]
            self.passes_addr = block + 12
            self.n_layer_addr = self._find_n_layer_all(mem, base, block, region)
            pass_region = mem.region(self.passes_addr)
            layer_region = mem.region(self.n_layer_addr)
            if (
                pass_region is None
                or layer_region is None
                or not pass_region[2]
                or not layer_region[2]
                or pass_region[3] != self.allocation_base
                or layer_region[3] != self.allocation_base
            ):
                raise RuntimeError(
                    "loop fields are outside the verified model memory region "
                    f"(model={region}, passes={pass_region}, layers={layer_region})"
                )
            if ctypes.string_at(self.passes_addr, 4) != struct.pack("<I", max_passes):
                raise RuntimeError("loop pass field changed during discovery")
            if ctypes.string_at(self.n_layer_addr, 4) != struct.pack("<I", self.slots(max_passes)):
                raise RuntimeError("loop layer field changed during discovery")
        finally:
            mem.close()

    def slots(self, passes: int) -> int:
        return self.n_phys + (passes - 1) * self.core

    def _find(self, mem: _SelfMemory, base: int, pattern: bytes, limit: int) -> list[int]:
        limit = limit or self.SCAN_BYTES
        chunk = 1 << 16
        pos = 0
        matches = set()
        carry = b""
        while pos < limit:
            data = mem.read(base + pos, min(chunk, limit - pos))
            if not data:
                break
            search_data = carry + data
            data_base = pos - len(carry)
            search_from = 0
            while (idx := search_data.find(pattern, search_from)) >= 0:
                if (data_base + idx) % 4 == 0:
                    matches.add(base + data_base + idx)
                search_from = idx + 1
            carry = search_data[-(len(pattern) - 1) :] if len(pattern) > 1 else b""
            pos += len(data)
        return sorted(matches)

    def _find_n_layer_all(
        self, mem: _SelfMemory, base: int, end: int, region: tuple[int, int, bool, int]
    ) -> int:
        expected = self.slots(self.max_passes)
        if int(self.llama.llama_model_n_layer(self.model)) != expected:
            raise RuntimeError("unexpected llama_model_n_layer()")
        data = mem.read(base, end - base) or b""
        needle = struct.pack("<I", expected)
        probe = expected + 7
        matches = []
        for off in range(0, len(data) - 3, 4):
            if data[off : off + 4] != needle:
                continue
            addr = base + off
            if addr < region[0] or addr + 4 > region[1]:
                continue
            candidate_region = mem.region(addr)
            if (
                candidate_region is None
                or not candidate_region[2]
                or candidate_region[3] != region[3]
            ):
                continue
            try:
                ctypes.memmove(addr, struct.pack("<I", probe), 4)
                if int(self.llama.llama_model_n_layer(self.model)) == probe:
                    matches.append(addr)
            finally:
                ctypes.memmove(addr, needle, 4)
        if len(matches) != 1:
            raise RuntimeError(f"expected one hparams.n_layer_all field, found {len(matches)}")
        return matches[0]

    def apply(self, passes: int) -> None:
        if passes == self.current:
            return
        mem = _SelfMemory()
        try:
            for addr in (self.passes_addr, self.n_layer_addr):
                region = mem.region(addr)
                if region is None or not region[2] or region[3] != self.allocation_base:
                    raise RuntimeError("loop field memory protection changed after discovery")
        finally:
            mem.close()
        old_passes = ctypes.string_at(self.passes_addr, 4)
        old_layers = ctypes.string_at(self.n_layer_addr, 4)
        try:
            ctypes.memmove(self.passes_addr, struct.pack("<I", passes), 4)
            ctypes.memmove(self.n_layer_addr, struct.pack("<I", self.slots(passes)), 4)
            if int(self.llama.llama_model_n_layer(self.model)) != self.slots(passes):
                raise RuntimeError("llama_model_n_layer() rejected the requested loop count")
        except Exception:
            ctypes.memmove(self.passes_addr, old_passes, 4)
            ctypes.memmove(self.n_layer_addr, old_layers, 4)
            raise
        self.current = passes


# --------------------------------------------------------------------------------------
# Sampling / statistics on full-vocabulary log-probabilities (numpy)
# --------------------------------------------------------------------------------------


def _logsumexp(x: np.ndarray) -> float:
    m = float(np.max(x))
    return m + math.log(float(np.sum(np.exp(x - m))))


def _log_softmax(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32, copy=False)
    return x - np.float32(_logsumexp(x))


def _apply_repetition_penalty(lp: np.ndarray, history_ids: list[int], penalty: float) -> np.ndarray:
    if penalty == 1.0 or not history_ids:
        return lp
    idx = np.array(sorted(set(history_ids[-128:])), dtype=np.int64)
    idx = idx[idx < lp.shape[0]]
    out = lp.copy()
    sel = out[idx]
    out[idx] = np.where(sel < 0, sel * penalty, sel / penalty)
    return out


def _categorical(logits: np.ndarray, rng: np.random.Generator) -> int:
    p = np.exp(logits - np.max(logits))
    c = np.cumsum(p, dtype=np.float64)
    return int(min(np.searchsorted(c, rng.random() * c[-1], side="right"), len(c) - 1))


def _sample_one(
    lp: np.ndarray,
    temperature: float,
    top_p: float,
    min_p: float,
    top_k: int,
    rng: np.random.Generator,
) -> int:
    if temperature <= 1e-5:
        return int(np.argmax(lp))

    scaled = lp / np.float32(temperature)
    scaled = scaled - np.float32(_logsumexp(scaled))
    # Tokens below 1e-10 of the max are numerically irrelevant; dropping them keeps
    # the sort below cheap on a 200k vocabulary.
    cand = np.nonzero(scaled >= np.max(scaled) - 23.0)[0]
    vals = scaled[cand]

    if min_p > 0.0:
        keep = np.exp(vals - np.max(vals)) >= min_p
        cand, vals = cand[keep], vals[keep]

    if 0 < top_k < len(vals):
        kth = np.partition(vals, -top_k)[-top_k]
        keep = vals >= kth
        cand, vals = cand[keep], vals[keep]

    if 0.0 < top_p < 1.0:
        order = np.argsort(-vals, kind="stable")
        sorted_vals = vals[order]
        probs = np.exp(sorted_vals - _logsumexp(sorted_vals))
        cum = np.cumsum(probs)
        keep_count = max(1, int(np.sum((cum - probs) < top_p)))
        cand, vals = cand[order[:keep_count]], sorted_vals[:keep_count]

    return int(cand[_categorical(vals, rng)])


def _extract_token_stats(lp: np.ndarray, chosen_id: int, top_k: int, decode_fn) -> dict[str, Any]:
    probs = np.exp(lp)
    mask = probs > 1e-12
    entropy_bits = float(-np.sum(probs[mask] * lp[mask])) / math.log(2.0)
    chosen_lp = float(lp[chosen_id])

    k = max(1, min(top_k, lp.shape[0]))
    part = np.argpartition(-lp, k - 1)[:k]
    top_ids = part[np.argsort(-lp[part], kind="stable")]
    top_list = [
        {
            "id": int(tid),
            "text": decode_fn(int(tid)),
            "logprob": round(float(lp[tid]), 5),
            "prob": round(math.exp(float(lp[tid])), 6),
        }
        for tid in top_ids
    ]
    return {
        "logprob": round(chosen_lp, 5),
        "prob": round(math.exp(chosen_lp), 6),
        "entropy": round(entropy_bits, 4),
        "top_k": top_list,
    }


class ByteStreamDetokenizer:
    """Lossless streaming detokenizer over raw token bytes (never strips leading spaces)."""

    def __init__(self, piece_fn):
        self.piece_fn = piece_fn
        self.buf = b""
        self.emitted = ""
        self.last_segment = ""

    def add_token(self, token_id: int) -> None:
        self.buf += self.piece_fn(token_id)
        decoded = self.buf.decode("utf-8", errors="replace")
        if decoded.endswith("\ufffd"):
            # Wait for the remaining UTF-8 bytes of a multi-byte character
            self.last_segment = ""
            return
        self.last_segment = decoded[len(self.emitted) :]
        self.emitted = decoded


# --------------------------------------------------------------------------------------
# One llama.cpp context per loop-pass count, with sequence-level prefix sharing
# --------------------------------------------------------------------------------------


class _Entry:
    __slots__ = ("seq", "logprobs")

    def __init__(self, seq: int, logprobs: np.ndarray | None):
        self.seq = seq
        self.logprobs = logprobs


class PassContext:
    """A llama.cpp context running the model with a fixed number of loop passes.

    Cached prompts are kept as read-only llama.cpp sequences; work sequences are
    created from them with ``seq_cp`` so shared prefixes are never recomputed.
    """

    def __init__(self, engine: "InklingLoomEngine", passes: int):
        self.engine = engine
        self.llama = engine.llama
        self.passes = passes
        self.n_seq_max = engine.n_seq_max
        self.n_batch = engine.n_batch
        self.max_entries = max(1, self.n_seq_max - 12)

        engine._activate_passes(passes)
        L = self.llama
        cp = L.llama_context_default_params()
        cp.n_ctx = engine._ctx_size(passes)
        cp.n_batch = self.n_batch
        cp.n_ubatch = min(self.n_batch, engine.n_ubatch)
        cp.n_seq_max = self.n_seq_max
        cp.n_threads = engine.n_threads
        cp.n_threads_batch = engine.n_threads
        cp.type_k = engine.kv_ggml_type
        cp.type_v = engine.kv_ggml_type
        cp.kv_unified = True
        cp.swa_full = False
        cp.no_perf = True
        cp.op_offload = os.environ.get("INKY_OP_OFFLOAD", "0") == "1"
        self.ctx = L.llama_init_from_model(engine.model, cp)
        if not self.ctx:
            raise RuntimeError(f"failed to create llama.cpp context for {passes} loop passes")
        try:
            self.n_ctx = int(L.llama_n_ctx(self.ctx))
            self.mem = L.llama_get_memory(self.ctx)
            self.batch = L.llama_batch_init(self.n_batch, 0, 1)
        except Exception:
            L.llama_free(self.ctx)
            self.ctx = None
            raise
        self.free_seqs = list(range(self.n_seq_max))
        self.entries: OrderedDict[tuple[int, ...], _Entry] = OrderedDict()
        self.pinned: set[int] = set()

    def close(self) -> None:
        L = self.llama
        try:
            if self.batch is not None:
                L.llama_batch_free(self.batch)
        finally:
            self.batch = None
            try:
                if self.ctx:
                    L.llama_free(self.ctx)
            finally:
                self.ctx = None
                self.mem = None

    def _activate(self) -> None:
        self.engine._activate_passes(self.passes)

    # --- sequence bookkeeping -------------------------------------------------------

    def _evict_one(self) -> bool:
        for key, entry in self.entries.items():
            if entry.seq in self.pinned:
                continue
            del self.entries[key]
            self.free_seq(entry.seq)
            return True
        return False

    def alloc_seq(self) -> int:
        while not self.free_seqs:
            if not self._evict_one():
                raise RuntimeError("out of llama.cpp sequences")
        return self.free_seqs.pop()

    def free_seq(self, seq: int) -> None:
        self._activate()
        self.llama.llama_memory_seq_rm(self.mem, seq, -1, -1)
        self.pinned.discard(seq)
        if seq not in self.free_seqs:
            self.free_seqs.append(seq)

    def fork(self, src: int | None) -> int:
        dst = self.alloc_seq()
        if src is not None:
            self._activate()
            self.llama.llama_memory_seq_cp(self.mem, src, dst, -1, -1)
        return dst

    def put_entry(self, tokens: list[int], seq: int, logprobs: np.ndarray | None) -> None:
        key = tuple(tokens)
        old = self.entries.pop(key, None)
        if old is not None and old.seq != seq:
            self.free_seq(old.seq)
        self.entries[key] = _Entry(seq, logprobs)
        while len(self.entries) > self.max_entries and self._evict_one():
            pass

    def clear(self) -> None:
        for entry in list(self.entries.values()):
            self.free_seq(entry.seq)
        self.entries.clear()

    def cached_tokens(self) -> int:
        return sum(len(k) for k in self.entries)

    # --- decoding -------------------------------------------------------------------

    def _decode(self, items: list[tuple[int, int, int, bool]]) -> list[np.ndarray]:
        """Decode (seq, pos, token, want_logits) items in one batch; returns raw logits rows."""
        L = self.llama
        b = self.batch
        for i, (seq, pos, tok, want) in enumerate(items):
            b.token[i] = tok
            b.pos[i] = pos
            b.n_seq_id[i] = 1
            b.seq_id[i][0] = seq
            b.logits[i] = 1 if want else 0
        b.n_tokens = len(items)
        while True:
            self._activate()
            rc = L.llama_decode(self.ctx, b)
            if rc == 0:
                break
            # rc == 1: no KV slot for the batch -> free cached prefixes and retry
            if rc == 1 and self._evict_one():
                continue
            raise RuntimeError(f"llama_decode failed ({rc}); try a shorter document or raise INKY_N_CTX")
        n_vocab = self.engine.n_vocab
        rows = []
        for i, (_, _, _, want) in enumerate(items):
            if want:
                ptr = L.llama_get_logits_ith(self.ctx, i)
                rows.append(np.ctypeslib.as_array(ptr, shape=(n_vocab,)).copy())
        return rows

    def decode_tokens(self, seq: int, start_pos: int, tokens: list[int], logits: str | None = "last") -> list[np.ndarray]:
        """Append ``tokens`` to ``seq``. logits: "last", "all" or None."""
        out: list[np.ndarray] = []
        self.pinned.add(seq)
        try:
            for c0 in range(0, len(tokens), self.n_batch):
                chunk = tokens[c0 : c0 + self.n_batch]
                items = []
                for j, tok in enumerate(chunk):
                    absolute = c0 + j
                    want = logits == "all" or (logits == "last" and absolute == len(tokens) - 1)
                    items.append((seq, start_pos + absolute, tok, want))
                out.extend(self._decode(items))
        finally:
            self.pinned.discard(seq)
        return out

    def decode_step(self, seqs: list[int], positions: list[int], tokens: list[int]) -> list[np.ndarray]:
        """Decode one token for each sequence in a single batch; returns one logits row per sequence."""
        self.pinned.update(seqs)
        try:
            return self._decode([(s, p, t, True) for s, p, t in zip(seqs, positions, tokens)])
        finally:
            self.pinned.difference_update(seqs)

    def prefill(self, token_ids: list[int]) -> tuple[int, np.ndarray, int, float]:
        """Return (cached read-only seq covering token_ids, next-token logprobs, reused prefix len, ms)."""
        t0 = time.perf_counter()
        key = tuple(token_ids)
        hit = self.entries.get(key)
        if hit is not None and hit.logprobs is not None:
            self.entries.move_to_end(key)
            return hit.seq, hit.logprobs, len(token_ids), round((time.perf_counter() - t0) * 1000.0, 1)

        n = len(token_ids)
        best_len, best = 0, None
        for k, entry in self.entries.items():
            klen = len(k)
            if best_len < klen < n and key[:klen] == k:
                best_len, best = klen, entry
        src = None
        if best is not None:
            self.entries.move_to_end(key[:best_len])
            src = best.seq
            self.pinned.add(src)
        try:
            seq = self.fork(src)
        finally:
            if src is not None:
                self.pinned.discard(src)
        try:
            rows = self.decode_tokens(seq, best_len, list(token_ids[best_len:]), logits="last")
        except Exception:
            self.free_seq(seq)
            raise
        lp = _log_softmax(rows[-1])
        self.put_entry(list(token_ids), seq, lp)
        return seq, lp, best_len, round((time.perf_counter() - t0) * 1000.0, 1)


class _PrefixCacheView:
    """``engine.prefix_cache`` facade matching the MLX engine (used by the server)."""

    def __init__(self, engine: "InklingLoomEngine"):
        self.engine = engine

    def clear(self) -> None:
        with self.engine._gpu_lock:
            for ctx in self.engine._contexts.values():
                ctx.clear()

    def __len__(self) -> int:
        return sum(len(c.entries) for c in self.engine._contexts.values())

    def total_bytes(self) -> int:
        # K+V bytes per token per KV slot (8 kv heads x 128 dims x f16, keys and values)
        per_token = self.engine.kv_bytes_per_token
        return sum(c.cached_tokens() * per_token * self.engine._slots(c.passes) for c in self.engine._contexts.values())


# --------------------------------------------------------------------------------------
# Engine
# --------------------------------------------------------------------------------------


class InklingLoomEngine:
    backend_name = "llama.cpp"

    def __init__(self, model_id: str = MODEL_ID):
        self.model_id = model_id
        self.model_path: str | None = None
        self.llama = None
        self.model = None
        self.vocab = None
        self.n_vocab = 0
        self.bos_token_id: int | None = None
        self.eos_token_id: int | None = None
        self.status = "idle"  # idle | loading | ready | error
        self.error: str | None = None
        self.load_seconds: float | None = None
        self.default_num_passes: int = 3
        self.max_num_passes: int = 3
        self.supports_batch: bool | None = True
        self.loop: LoopPassControl | None = None
        self.loop_meta: dict[str, int] | None = None
        self.n_ctx = _env_int("INKY_N_CTX", 8192)
        # Contexts for pass counts only used by Inspect (2x, 4x, ...) get a smaller window
        self.n_ctx_aux = _env_int("INKY_AUX_N_CTX", 4096)
        self.n_batch = _env_int("INKY_N_BATCH", 256)
        self.n_ubatch = _env_int("INKY_N_UBATCH", 128)
        self.n_seq_max = _env_int("INKY_N_SEQ", 32)
        self.n_threads = _env_int("INKY_THREADS", max(1, (os.cpu_count() or 2) // 2))
        self.kv_type = os.environ.get("INKY_KV_TYPE", "q8_0").lower()
        self.n_cpu_moe: int = 0
        self.kv_bytes_per_token = 0
        self.device_name: str | None = None
        self._gpu_dev = None
        self._peak_used = 0
        self._contexts: dict[int, PassContext] = {}
        self._gpu_lock = threading.RLock()
        self._token_decode_cache: dict[int, str] = {}
        self._piece_cache: dict[int, bytes] = {}
        self._rng = np.random.default_rng()
        self._buft_overrides = None
        self._kv_overrides = None
        self.prefix_cache = _PrefixCacheView(self)

    # --- loading --------------------------------------------------------------------

    def _resolve_model_path(self) -> str:
        spec = os.path.expanduser(self.model_id)
        p = Path(spec)
        if p.is_file():
            return str(p)
        if p.is_dir():
            ggufs = sorted(x for x in p.glob("*.gguf") if not x.name.startswith("mmproj"))
            if not ggufs:
                raise FileNotFoundError(f"No .gguf model found in {p}")
            return str(ggufs[0])
        # Hugging Face: "owner/repo" (file from INKLING_GGUF_FILE) or "owner/repo/file.gguf"
        parts = spec.split("/")
        repo = "/".join(parts[:2])
        filename = "/".join(parts[2:]) or os.environ.get("INKLING_GGUF_FILE", DEFAULT_GGUF_FILE)
        from huggingface_hub import hf_hub_download

        return hf_hub_download(repo_id=repo, filename=filename)

    def _plan_expert_offload(self, tensor_sizes: dict[str, int], n_phys: int, n_vocab: int) -> int:
        """Number of leading layers whose MoE experts stay in system RAM (like --n-cpu-moe)."""
        env = os.environ.get("INKY_N_CPU_MOE")
        if env not in (None, "", "auto"):
            return max(0, min(n_phys, int(env)))
        if self._gpu_dev is None:
            return 0
        free, _ = _Native.device_memory(self._gpu_dev)
        exp_re = re.compile(r"^blk\.(\d+)\.ffn_\w+_exps\.")
        per_layer = [0] * n_phys
        other = 0
        for name, size in tensor_sizes.items():
            m = exp_re.match(name)
            if m and int(m.group(1)) < n_phys:
                per_layer[int(m.group(1))] += size
            else:
                other += size
        # KV caches and compute buffers of every pass context Inky creates (default,
        # Pass 1 for loop deltas, and the Inspect-only 2x/4x ones), plus headroom.
        contexts = {self.default_num_passes, 1}
        if self.loop_meta is not None:
            contexts.update(range(1, min(self.max_num_passes, 4) + 1))
        reserve = int(float(os.environ.get("INKY_VRAM_HEADROOM_GB", "0.6")) * (1 << 30))
        for p in contexts:
            reserve += self._slots_planned(p) * self._ctx_size(p) * self.kv_bytes_per_token
            # compute buffer is dominated by the output logits of one micro-batch
            reserve += int(min(self.n_batch, self.n_ubatch) * max(n_vocab, 1) * 4 * 2.0)
        budget = free - reserve - other - sum(per_layer)
        n_cpu = 0
        while budget < 0 and n_cpu < n_phys:
            budget += per_layer[n_cpu]
            n_cpu += 1
        return n_cpu

    @property
    def kv_ggml_type(self) -> int:
        return {"f16": 1, "q8_0": 8}.get(self.kv_type, 8)

    def _ctx_size(self, passes: int) -> int:
        if passes in (self.default_num_passes, 1):
            return self.n_ctx
        return min(self.n_ctx, self.n_ctx_aux)

    def _slots_planned(self, passes: int) -> int:
        lm = self.loop_meta
        if lm is None:
            return 0
        return lm["n_phys"] + (passes - 1) * (lm["core_end"] - lm["core_start"])

    def load_model(self) -> None:
        if self.status in ("loading", "ready"):
            return
        self.status = "loading"
        self.error = None
        t0 = time.perf_counter()
        try:
            L = _Native.load()
            self.llama = L
            gpus = _Native.gpu_devices()
            if gpus:
                self._gpu_dev, self.device_name = gpus[0]

            self.model_path = self._resolve_model_path()
            meta, tensor_sizes = read_gguf_header(self.model_path)
            arch = meta.get("general.architecture", "")
            n_phys = int(meta.get(f"{arch}.block_count", 0))
            n_kv = meta.get(f"{arch}.attention.head_count_kv", 8)
            n_kv = max(n_kv) if isinstance(n_kv, list) else int(n_kv)
            head_dim = int(meta.get(f"{arch}.attention.key_length", 128))
            # K + V bytes per cached token per KV layer slot (q8_0 stores 34 bytes per 32 values)
            elem = 34 / 32 if self.kv_ggml_type == 8 else 2
            self.kv_bytes_per_token = int(2 * n_kv * head_dim * elem)

            mp = L.llama_model_default_params()
            mp.n_gpu_layers = 999 if self._gpu_dev is not None else 0

            # Load looped models with the maximum pass count; fewer passes are selected per context.
            if arch == "inkling2_loop" and f"{arch}.loop.count" in meta:
                native = int(meta[f"{arch}.loop.count"])
                self.default_num_passes = native
                self.max_num_passes = max(native, _env_int("INKY_MAX_LOOP_PASSES", 4))
                self.loop_meta = {
                    "n_phys": n_phys,
                    "core_start": int(meta[f"{arch}.loop.start"]),
                    "core_end": int(meta[f"{arch}.loop.end"]),
                    "gate_rank": int(meta[f"{arch}.loop.gate_rank"]),
                }
                if self.max_num_passes != native:
                    ov = (L.llama_model_kv_override * 2)()
                    ov[0].tag = L.LLAMA_KV_OVERRIDE_TYPE_INT
                    ov[0].key = f"{arch}.loop.count".encode()
                    ov[0].value.val_i64 = self.max_num_passes
                    self._kv_overrides = ov
                    mp.kv_overrides = ctypes.cast(ov, type(mp.kv_overrides))

            self.n_cpu_moe = self._plan_expert_offload(tensor_sizes, n_phys, int(meta.get(f"{arch}.vocab_size", 0))) if n_phys else 0
            if self.n_cpu_moe > 0:
                cpu_buft = _Native.cpu_buffer_type()
                if cpu_buft is not None:
                    arr = (_TensorBuftOverride * (self.n_cpu_moe + 1))()
                    self._patterns = [
                        rf"blk\.{i}\.ffn_(up|down|gate|gate_up)_(ch|)exps".encode() for i in range(self.n_cpu_moe)
                    ]
                    for i, pat in enumerate(self._patterns):
                        arr[i].pattern = pat
                        arr[i].buft = cpu_buft
                    self._buft_overrides = arr
                    mp.tensor_buft_overrides = ctypes.cast(arr, ctypes.c_void_p)
                else:
                    self.n_cpu_moe = 0

            model = L.llama_model_load_from_file(self.model_path.encode("utf-8"), mp)
            if not model:
                raise RuntimeError(f"llama.cpp failed to load {self.model_path}")
            self.model = model
            self.vocab = L.llama_model_get_vocab(model)
            self.n_vocab = int(L.llama_vocab_n_tokens(self.vocab))
            eos = int(L.llama_vocab_eos(self.vocab))
            self.eos_token_id = eos if eos >= 0 else None

            bos = None
            cand = self._tokenize("<|begin_of_text|>", parse_special=True)
            if len(cand) == 1:
                bos = cand[0]
            elif int(L.llama_vocab_bos(self.vocab)) >= 0 and L.llama_vocab_get_add_bos(self.vocab):
                bos = int(L.llama_vocab_bos(self.vocab))
            self.bos_token_id = bos

            if self.loop_meta is not None and self.max_num_passes > 1 and _verified_loop_pass_build():
                try:
                    lm = self.loop_meta
                    self.loop = LoopPassControl(
                        L, model, lm["n_phys"], lm["core_start"], lm["core_end"], self.max_num_passes, lm["gate_rank"]
                    )
                except Exception as exc:
                    print(f"[inky] Loop-pass override unavailable ({exc}); using {self.max_num_passes} passes", flush=True)
                    self.loop = None
                    self.default_num_passes = self.max_num_passes
            elif self.loop_meta is not None and self.max_num_passes > 1:
                self.default_num_passes = self.max_num_passes
                print(
                    "[inky] Loop-pass control disabled: build is unverified or explicitly disabled "
                    "(see README)",
                    flush=True,
                )

            self._context(self.default_num_passes)
            self.load_seconds = round(time.perf_counter() - t0, 2)
            print(
                f"[inky] llama.cpp: {Path(self.model_path).name} on {self.device_name or 'CPU'} "
                f"({self.n_cpu_moe} expert layers in system RAM, loop passes "
                f"{'1-' + str(self.max_num_passes) if self.loop else self.default_num_passes}) "
                f"loaded in {self.load_seconds}s",
                flush=True,
            )
            self.status = "ready"
        except Exception as exc:
            for ctx in self._contexts.values():
                try:
                    ctx.close()
                except Exception as cleanup_exc:
                    print(f"[inky] Context cleanup failed after load error: {cleanup_exc}", flush=True)
            self._contexts.clear()
            if self.model is not None and self.llama is not None:
                try:
                    self.llama.llama_model_free(self.model)
                except Exception as cleanup_exc:
                    print(f"[inky] Model cleanup failed after load error: {cleanup_exc}", flush=True)
            self.model = None
            self.vocab = None
            self.loop = None
            self.error = str(exc)
            self.status = "error"
            raise

    def _slots(self, passes: int) -> int:
        if self.loop is not None:
            return self.loop.slots(passes)
        return int(self.llama.llama_model_n_layer(self.model)) if self.model else 0

    def _activate_passes(self, passes: int) -> None:
        if self.loop is not None:
            self.loop.apply(passes)

    def _effective_passes(self, num_passes: int) -> int:
        if self.loop is None:
            return self.default_num_passes
        return max(1, min(self.max_num_passes, int(num_passes)))

    def _context(self, num_passes: int) -> PassContext:
        passes = self._effective_passes(num_passes)
        ctx = self._contexts.get(passes)
        if ctx is None:
            try:
                ctx = PassContext(self, passes)
            except Exception as exc:
                raise RuntimeError(
                    f"could not allocate the {passes}-pass context; existing contexts were kept open "
                    "because they may be in use. Reduce INKY_N_CTX or free GPU memory and restart Inky."
                ) from exc
            self._contexts[passes] = ctx
        return ctx

    # --- status ---------------------------------------------------------------------

    def get_status(self) -> dict[str, Any]:
        active_gb = 0.0
        peak_gb = 0.0
        if self._gpu_dev is not None:
            free, total = _Native.device_memory(self._gpu_dev)
            used = max(0, total - free)
            self._peak_used = max(self._peak_used, used)
            active_gb = round(used / (1024**3), 2)
            peak_gb = round(self._peak_used / (1024**3), 2)
        return {
            "status": self.status,
            "error": self.error,
            "modelId": Path(self.model_path).name if self.model_path else self.model_id,
            "loadSeconds": self.load_seconds,
            "defaultNumPasses": self.default_num_passes,
            "bosTokenId": self.bos_token_id,
            "eosTokenId": self.eos_token_id,
            "activeMemoryGb": active_gb,
            "peakMemoryGb": peak_gb,
            "prefixCacheEntries": len(self.prefix_cache),
            "prefixCacheMb": round(self.prefix_cache.total_bytes() / (1024**2), 1),
            "batchedDecode": self.supports_batch,
            "backend": self.backend_name,
            "device": self.device_name or "CPU",
            "maxNumPasses": self.max_num_passes if self.loop is not None else self.default_num_passes,
            "loopPassControl": self.loop is not None,
            "cpuMoeLayers": self.n_cpu_moe,
        }

    # --- tokenizer ------------------------------------------------------------------

    def _tokenize(self, text: str, parse_special: bool = True) -> list[int]:
        L = self.llama
        data = text.encode("utf-8")
        cap = len(data) + 16
        buf = (L.llama_token * cap)()
        n = L.llama_tokenize(self.vocab, data, len(data), buf, cap, False, parse_special)
        if n < 0:
            cap = -n
            buf = (L.llama_token * cap)()
            n = L.llama_tokenize(self.vocab, data, len(data), buf, cap, False, parse_special)
        return [int(buf[i]) for i in range(max(0, n))]

    def _piece(self, token_id: int) -> bytes:
        cached = self._piece_cache.get(token_id)
        if cached is not None:
            return cached
        L = self.llama
        buf = ctypes.create_string_buffer(64)
        n = L.llama_token_to_piece(self.vocab, token_id, buf, 64, 0, True)
        if n < 0:
            buf = ctypes.create_string_buffer(-n)
            n = L.llama_token_to_piece(self.vocab, token_id, buf, -n, 0, True)
        out = buf.raw[: max(0, n)]
        if len(self._piece_cache) < 262144:
            self._piece_cache[token_id] = out
        return out

    def decode_single_token(self, token_id: int) -> str:
        cached = self._token_decode_cache.get(token_id)
        if cached is not None:
            return cached
        try:
            text = self._piece(token_id).decode("utf-8", errors="replace")
        except Exception:
            text = f"<{token_id}>"
        if len(self._token_decode_cache) < 65536:
            self._token_decode_cache[token_id] = text
        return text

    def _new_stream_detokenizer(self) -> ByteStreamDetokenizer:
        return ByteStreamDetokenizer(self._piece)

    def encode_prompt(self, text: str, prepend_bos: bool = True) -> list[int]:
        ids = self._tokenize(text, parse_special=True)
        bos = self.bos_token_id
        if prepend_bos and bos is not None and (not ids or ids[0] != bos):
            ids = [int(bos)] + ids
        if not ids:
            ids = [int(bos)] if bos is not None else self._tokenize("\n")
        return ids

    def _fit(self, ids: list[int], reserve: int, n_ctx: int) -> list[int]:
        """Keep the most recent tokens so the prompt plus ``reserve`` new tokens fit the context."""
        limit = max(16, n_ctx - reserve - 8)
        if len(ids) <= limit:
            return ids
        bos = self.bos_token_id
        tail = ids[-(limit - 1) :] if bos is not None and ids[0] == bos else ids[-limit:]
        return ([bos] + tail) if bos is not None and ids[0] == bos else tail

    def _fit_branches(
        self, ids: list[int], max_tokens: int, branches: int, n_ctx: int
    ) -> tuple[list[int], int]:
        max_tokens = min(max_tokens, max(1, (n_ctx - 24) // branches + 1))
        reserve = branches * (max_tokens - 1)
        return self._fit(ids, reserve, n_ctx), max_tokens

    def tokenize_text(self, text: str, prepend_bos: bool = False) -> list[dict[str, Any]]:
        ids = self.encode_prompt(text, prepend_bos=prepend_bos)
        return [{"id": tid, "text": self.decode_single_token(tid)} for tid in ids]

    def _seed(self, seed: int | None) -> None:
        if seed is not None:
            self._rng = np.random.default_rng(int(seed))

    def _require_ready(self) -> None:
        if self.status != "ready":
            raise RuntimeError(f"Model not ready (status={self.status})")

    # --- probes ---------------------------------------------------------------------

    def probe_next_tokens(
        self,
        prompt_text: str,
        top_k: int = 12,
        loop_lens: bool = False,
        num_passes: int = 3,
        prepend_bos: bool = True,
    ) -> dict[str, Any]:
        """Exact next-token distribution (and optional Loop-Lens Pass 1/2/3 comparison)."""
        self._require_ready()
        with self._gpu_lock:
            prompt_ids = self.encode_prompt(prompt_text, prepend_bos=prepend_bos)
            t_all = time.perf_counter()
            if not loop_lens:
                ctx = self._context(num_passes)
                prompt_ids = self._fit(prompt_ids, 1, ctx.n_ctx)
                _, lp, cached_len, prefill_ms = ctx.prefill(prompt_ids)
                stats = _extract_token_stats(lp, int(np.argmax(lp)), top_k, self.decode_single_token)
                return {
                    "promptTokens": len(prompt_ids),
                    "cachedTokens": cached_len,
                    "prefillMs": prefill_ms,
                    "numPasses": ctx.passes,
                    "entropy": stats["entropy"],
                    "topK": stats["top_k"],
                }
            if self.loop is None:
                ctx = self._context(self.default_num_passes)
                prompt_ids = self._fit(prompt_ids, 1, ctx.n_ctx)
                _, lp, _, prefill_ms = ctx.prefill(prompt_ids)
                stats = _extract_token_stats(lp, int(np.argmax(lp)), top_k, self.decode_single_token)
                return {
                    "promptTokens": len(prompt_ids),
                    "totalMs": round((time.perf_counter() - t_all) * 1000.0, 1),
                    "passes": [
                        {
                            "numPasses": ctx.passes,
                            "prefillMs": prefill_ms,
                            "entropy": stats["entropy"],
                            "topK": stats["top_k"],
                        }
                    ],
                }

            passes_out = []
            lens_ctxs = [self._context(p) for p in (1, 2, 3)]
            prompt_ids = self._fit(prompt_ids, 1, min(c.n_ctx for c in lens_ctxs))
            for p, ctx in zip((1, 2, 3), lens_ctxs):
                _, lp, _, prefill_ms = ctx.prefill(prompt_ids)
                stats = _extract_token_stats(lp, int(np.argmax(lp)), top_k, self.decode_single_token)
                passes_out.append(
                    {"numPasses": p, "prefillMs": prefill_ms, "entropy": stats["entropy"], "topK": stats["top_k"]}
                )
            return {
                "promptTokens": len(prompt_ids),
                "totalMs": round((time.perf_counter() - t_all) * 1000.0, 1),
                "passes": passes_out,
            }

    # --- branch generation ----------------------------------------------------------

    def generate_branches_stream(
        self,
        prompt_text: str,
        params: SampleParams,
        cancel_event: threading.Event,
    ) -> Generator[dict[str, Any], None, None]:
        """Stream N parallel sibling continuations (same event protocol as the MLX engine)."""
        self._require_ready()
        n = max(1, min(8, int(params.n)))
        max_tokens = max(1, min(1024, int(params.max_tokens)))

        with self._gpu_lock:
            self._seed(params.seed)
            ctx = self._context(params.num_passes)
            num_passes = ctx.passes
            prompt_ids, max_tokens = self._fit_branches(
                self.encode_prompt(prompt_text, prepend_bos=params.prepend_bos), max_tokens, n, ctx.n_ctx
            )
            parent_seq, init_lp, cached_len, prefill_ms = ctx.prefill(prompt_ids)

            # Loop-Contrastive Steering (alpha != 0): logits_p + alpha * (logits_p - logits_1)
            use_contrastive = abs(params.loop_alpha) > 1e-4 and num_passes != 1 and self.loop is not None
            ctx1 = None
            parent_seq1 = None
            if use_contrastive:
                ctx1 = self._context(1)
                parent_seq1, lp1, _, _ = ctx1.prefill(prompt_ids)
                init_lp = _log_softmax(init_lp + params.loop_alpha * (init_lp - lp1))

            yield {
                "type": "meta",
                "promptTokens": len(prompt_ids),
                "cachedTokens": cached_len,
                "prefillMs": prefill_ms,
                "n": n,
                "numPasses": num_passes,
            }

            eos_id = self.eos_token_id
            stop_strings = [s for s in params.stop_strings if s]
            branch_tokens: list[list[int]] = [[] for _ in range(n)]
            branch_texts = ["" for _ in range(n)]
            branch_detoks = [self._new_stream_detokenizer() for _ in range(n)]
            branch_done = [False] * n
            branch_finish: list[str | None] = [None] * n
            total_generated = 0
            t_gen_start = time.perf_counter()

            def record(b: int, raw_lp: np.ndarray, tok_id: int, step: int) -> dict[str, Any]:
                nonlocal total_generated
                stats = _extract_token_stats(raw_lp, tok_id, params.top_logprobs, self.decode_single_token)
                branch_detoks[b].add_token(tok_id)
                seg = branch_detoks[b].last_segment
                branch_tokens[b].append(tok_id)
                branch_texts[b] += seg
                total_generated += 1
                if eos_id is not None and tok_id == eos_id:
                    branch_done[b], branch_finish[b] = True, "eos"
                elif stop_strings and any(s in branch_texts[b] for s in stop_strings):
                    branch_done[b], branch_finish[b] = True, "stop"
                elif step == max_tokens - 1 and step > 0:
                    branch_done[b], branch_finish[b] = True, "length"
                return {
                    "branchIndex": b,
                    "tokenId": tok_id,
                    "text": seg,
                    "tokenStr": self.decode_single_token(tok_id),
                    "logprob": stats["logprob"],
                    "prob": stats["prob"],
                    "entropy": stats["entropy"],
                    "topK": stats["top_k"],
                    "finished": branch_done[b],
                    "finishReason": branch_finish[b],
                }

            # Step 0: sample each branch's first token from the prompt distribution
            # (or use forced_first_token_id for click-any-token branching).
            first_items = []
            for b in range(n):
                lp_b = init_lp
                if params.repetition_penalty != 1.0:
                    lp_b = _log_softmax(_apply_repetition_penalty(lp_b, prompt_ids, params.repetition_penalty))
                if params.forced_first_token_id is not None:
                    tok_id = int(params.forced_first_token_id)
                else:
                    tok_id = _sample_one(lp_b, params.temperature, params.top_p, params.min_p, params.top_k, self._rng)
                first_items.append(record(b, init_lp, tok_id, 0))
            yield {"type": "step", "step": 0, "items": first_items}

            if max_tokens <= 1 or all(branch_done) or cancel_event.is_set():
                elapsed = max(1e-6, time.perf_counter() - t_gen_start)
                yield {
                    "type": "done",
                    "totalTokens": total_generated,
                    "tokensPerSec": round(total_generated / elapsed, 1),
                    "elapsedSec": round(elapsed, 2),
                    "batched": False,
                    "cancelled": cancel_event.is_set(),
                }
                return

            ctx.pinned.add(parent_seq)
            seqs = [ctx.fork(parent_seq) for _ in range(n)]
            ctx.pinned.discard(parent_seq)
            seqs1: list[int] = []
            if ctx1 is not None:
                ctx1.pinned.add(parent_seq1)
                seqs1 = [ctx1.fork(parent_seq1) for _ in range(n)]
                ctx1.pinned.discard(parent_seq1)
            ctx.pinned.update(seqs)
            keep_caches = False
            try:
                base_pos = len(prompt_ids)
                for step in range(1, max_tokens):
                    if cancel_event.is_set() or all(branch_done):
                        break
                    active = [b for b in range(n) if not branch_done[b]]
                    positions = [base_pos + step - 1] * len(active)
                    toks = [branch_tokens[b][-1] for b in active]
                    rows = ctx.decode_step([seqs[b] for b in active], positions, toks)
                    lps = [_log_softmax(r) for r in rows]
                    if ctx1 is not None:
                        rows1 = ctx1.decode_step([seqs1[b] for b in active], positions, toks)
                        lps = [
                            _log_softmax(lp + params.loop_alpha * (lp - _log_softmax(r1)))
                            for lp, r1 in zip(lps, rows1)
                        ]

                    step_items = []
                    for b, raw_lp in zip(active, lps):
                        lp_b = raw_lp
                        if params.repetition_penalty != 1.0:
                            lp_b = _log_softmax(
                                _apply_repetition_penalty(lp_b, prompt_ids + branch_tokens[b], params.repetition_penalty)
                            )
                        tok_id = _sample_one(lp_b, params.temperature, params.top_p, params.min_p, params.top_k, self._rng)
                        step_items.append(record(b, raw_lp, tok_id, step))
                    if step_items:
                        yield {"type": "step", "step": step, "items": step_items}
                keep_caches = not cancel_event.is_set()
            finally:
                ctx.pinned.difference_update(seqs)
                # Each branch sequence covers prompt + branch[:-1]; keep it as a prefix entry so
                # stepping into a branch and generating again skips the prefill.
                for b in range(n):
                    if keep_caches:
                        ctx.put_entry(prompt_ids + branch_tokens[b][:-1], seqs[b], None)
                    else:
                        ctx.free_seq(seqs[b])
                for s in seqs1:
                    ctx1.free_seq(s)

            elapsed = max(1e-6, time.perf_counter() - t_gen_start)
            yield {
                "type": "done",
                "totalTokens": total_generated,
                "tokensPerSec": round(total_generated / elapsed, 1),
                "elapsedSec": round(elapsed, 2),
                "batched": True,
                "cancelled": cancel_event.is_set(),
            }

    # --- lookahead ------------------------------------------------------------------

    def compute_horizon(
        self,
        prompt_text: str,
        k: int = 4,
        rollout_tokens: int = 9,
        num_passes: int = 3,
        include_loop_delta: bool = True,
        prepend_bos: bool = True,
    ) -> dict[str, Any]:
        """Multi-PV lookahead: take the top-K next tokens and greedily roll each out in one batch."""
        self._require_ready()
        k = max(1, min(8, int(k)))
        rollout_tokens = max(1, min(20, int(rollout_tokens)))

        with self._gpu_lock:
            t0 = time.perf_counter()
            ctx = self._context(num_passes)
            rollout_tokens = min(rollout_tokens, max(1, (ctx.n_ctx - 24) // k + 1))
            prompt_ids = self._fit(
                self.encode_prompt(prompt_text, prepend_bos=prepend_bos),
                k * (rollout_tokens - 1),
                ctx.n_ctx,
            )
            parent_seq, lp_main, cached_len, _ = ctx.prefill(prompt_ids)

            lp_p1 = None
            kl_bits = None
            if include_loop_delta and ctx.passes != 1 and self.loop is not None:
                _, lp_p1, _, _ = self._context(1).prefill(prompt_ids)
                p_main = np.exp(lp_main)
                mask = p_main > 1e-12
                kl_nats = float(np.sum(p_main[mask] * (lp_main[mask] - lp_p1[mask])))
                kl_bits = round(max(0.0, kl_nats / math.log(2.0)), 3)

            stats = _extract_token_stats(lp_main, int(np.argmax(lp_main)), k, self.decode_single_token)
            candidates = stats["top_k"]
            detoks = [self._new_stream_detokenizer() for _ in candidates]
            cand_token_ids = [[c["id"]] for c in candidates]
            for i, c in enumerate(candidates):
                detoks[i].add_token(c["id"])

            if rollout_tokens > 1 and candidates:
                eos_id = self.eos_token_id
                ctx.pinned.add(parent_seq)
                seqs = [ctx.fork(parent_seq) for _ in candidates]
                ctx.pinned.discard(parent_seq)
                ctx.pinned.update(seqs)
                try:
                    cur = [c["id"] for c in candidates]
                    done = [eos_id is not None and cid == eos_id for cid in cur]
                    for step in range(rollout_tokens - 1):
                        active = [i for i in range(len(cur)) if not done[i]]
                        if not active:
                            break
                        rows = ctx.decode_step(
                            [seqs[i] for i in active], [len(prompt_ids) + step] * len(active), [cur[i] for i in active]
                        )
                        for i, row in zip(active, rows):
                            nt = int(np.argmax(row))
                            if eos_id is not None and nt == eos_id:
                                done[i] = True
                                continue
                            cand_token_ids[i].append(nt)
                            detoks[i].add_token(nt)
                            cur[i] = nt
                finally:
                    for s in seqs:
                        ctx.free_seq(s)

            items = []
            for i, c in enumerate(candidates):
                loop_delta = None
                p1_prob = None
                if lp_p1 is not None:
                    p1_prob = round(math.exp(float(lp_p1[c["id"]])), 6)
                    loop_delta = round(c["prob"] - p1_prob, 5)
                full_preview = detoks[i].emitted
                first_str = c["text"]
                rest = full_preview[len(first_str) :] if full_preview.startswith(first_str) else full_preview
                items.append(
                    {
                        "tokenId": c["id"],
                        "tokenStr": first_str,
                        "prob": c["prob"],
                        "logprob": c["logprob"],
                        "p1Prob": p1_prob,
                        "loopDelta": loop_delta,
                        "preview": full_preview,
                        "continuation": rest,
                        "tokenIds": cand_token_ids[i],
                    }
                )

            return {
                "promptTokens": len(prompt_ids),
                "cachedTokens": cached_len,
                "elapsedMs": round((time.perf_counter() - t0) * 1000.0, 1),
                "numPasses": ctx.passes,
                "entropy": stats["entropy"],
                "klBits": kl_bits,
                "items": items,
            }

    # --- loop diff ------------------------------------------------------------------

    def compute_loop_diff(
        self,
        prefix_text: str,
        target_token_ids: list[int],
        prepend_bos: bool = True,
    ) -> dict[str, Any]:
        """Per-token D_KL(P3 || P1) and Pass-1 vs Pass-3 probabilities for a node."""
        self._require_ready()
        if not target_token_ids:
            return {"tokens": [], "elapsedMs": 0.0}
        if self.loop is None:
            raise RuntimeError("Loop-pass comparisons are unavailable with this llama.cpp build")

        with self._gpu_lock:
            t0 = time.perf_counter()
            targets = [int(x) for x in target_token_ids]
            n_ctx = min(self._ctx_size(1), self._ctx_size(3))
            prefix_ids = self._fit(self.encode_prompt(prefix_text, prepend_bos=prepend_bos), len(targets), n_ctx)
            # Position i predicts targets[i] from [prefix[-1], targets[0..T-2]]
            eval_inputs = [prefix_ids[-1]] + targets[:-1]
            base_prefix = prefix_ids[:-1]

            def run_pass(p: int) -> np.ndarray:
                ctx = self._context(p)
                src = ctx.prefill(base_prefix)[0] if base_prefix else None
                if src is not None:
                    ctx.pinned.add(src)
                seq = ctx.fork(src)
                if src is not None:
                    ctx.pinned.discard(src)
                try:
                    rows = ctx.decode_tokens(seq, len(base_prefix), eval_inputs, logits="all")
                finally:
                    ctx.free_seq(seq)
                return np.stack([_log_softmax(r) for r in rows])

            lps_1 = run_pass(1)
            lps_3 = run_pass(3)

            p3 = np.exp(lps_3)
            kl_bits_arr = np.sum(np.where(p3 > 1e-12, p3 * (lps_3 - lps_1), 0.0), axis=-1) / math.log(2.0)
            t_idx = np.arange(len(targets))
            tok = np.array(targets)
            p1_chosen = np.exp(lps_1[t_idx, tok])
            p3_chosen = np.exp(lps_3[t_idx, tok])
            top1_p1 = np.argmax(lps_1, axis=-1)
            top1_p3 = np.argmax(lps_3, axis=-1)

            out = []
            for i, tid in enumerate(targets):
                out.append(
                    {
                        "tokenId": tid,
                        "klBits": round(max(0.0, float(kl_bits_arr[i])), 4),
                        "p1Prob": round(float(p1_chosen[i]), 6),
                        "p3Prob": round(float(p3_chosen[i]), 6),
                        "probDelta": round(float(p3_chosen[i] - p1_chosen[i]), 6),
                        "top1Changed": int(top1_p1[i]) != int(top1_p3[i]),
                        "p1Top1": self.decode_single_token(int(top1_p1[i])),
                        "p3Top1": self.decode_single_token(int(top1_p3[i])),
                    }
                )
            return {"elapsedMs": round((time.perf_counter() - t0) * 1000.0, 1), "tokens": out}

    # --- probability cone -----------------------------------------------------------

    def compute_cone(
        self,
        prompt_text: str,
        depth: int = 3,
        max_children: int = 3,
        top_p: float = 0.85,
        num_passes: int = 3,
        prepend_bos: bool = True,
    ) -> dict[str, Any]:
        """Expand a bounded recursive next-token probability tree from the cursor."""
        self._require_ready()
        depth = max(1, min(4, int(depth)))
        max_children = max(1, min(5, int(max_children)))

        with self._gpu_lock:
            t0 = time.perf_counter()
            ctx = self._context(num_passes)
            prompt_ids = self._fit(self.encode_prompt(prompt_text, prepend_bos=prepend_bos), depth, ctx.n_ctx)
            root_seq, root_lp, cached_len, _ = ctx.prefill(prompt_ids)
            expansions = 0
            max_expansions = 36

            def select_children(lp: np.ndarray) -> tuple[float, list[dict[str, Any]]]:
                stats = _extract_token_stats(lp, int(np.argmax(lp)), max_children, self.decode_single_token)
                chosen = []
                cum = 0.0
                for opt in stats["top_k"]:
                    chosen.append(opt)
                    cum += opt["prob"]
                    if cum >= top_p:
                        break
                return stats["entropy"], chosen

            def build_level(lp: np.ndarray, seq: int, pos: int, cur_depth: int, parent_cum: float):
                nonlocal expansions
                ent, opts = select_children(lp)
                nodes = []
                for opt in opts:
                    cum_p = parent_cum * opt["prob"]
                    node = {
                        "tokenId": opt["id"],
                        "text": opt["text"],
                        "prob": opt["prob"],
                        "logprob": opt["logprob"],
                        "cumProb": round(cum_p, 6),
                        "entropy": None,
                        "children": [],
                    }
                    if cur_depth < depth and expansions < max_expansions and cum_p >= 0.01:
                        expansions += 1
                        child = ctx.fork(seq)
                        ctx.pinned.add(child)
                        try:
                            row = ctx.decode_tokens(child, pos, [opt["id"]], logits="last")[0]
                            child_ent, grandkids = build_level(_log_softmax(row), child, pos + 1, cur_depth + 1, cum_p)
                        finally:
                            ctx.free_seq(child)
                        node["entropy"] = child_ent
                        node["children"] = grandkids
                    nodes.append(node)
                return ent, nodes

            ctx.pinned.add(root_seq)
            try:
                root_ent, root_children = build_level(root_lp, root_seq, len(prompt_ids), 1, 1.0)
            finally:
                ctx.pinned.discard(root_seq)
            return {
                "promptTokens": len(prompt_ids),
                "cachedTokens": cached_len,
                "elapsedMs": round((time.perf_counter() - t0) * 1000.0, 1),
                "numPasses": ctx.passes,
                "entropy": root_ent,
                "expansions": expansions,
                "children": root_children,
            }

    # --- loop race ------------------------------------------------------------------

    def generate_loop_race_stream(
        self,
        prompt_text: str,
        params: SampleParams,
        cancel_event: threading.Event,
    ) -> Generator[dict[str, Any], None, None]:
        """Stream 4 simultaneous continuations at 1x, 2x, 3x and 4x loop passes."""
        self._require_ready()
        if self.loop is None:
            raise RuntimeError("Loop-pass comparisons are unavailable with this llama.cpp build")
        pass_levels = [p for p in (1, 2, 3, 4) if p <= self.max_num_passes]
        n = len(pass_levels)
        max_tokens = max(1, min(512, int(params.max_tokens)))

        with self._gpu_lock:
            self._seed(params.seed)
            t_pre = time.perf_counter()
            ctxs = [self._context(p) for p in pass_levels]
            prompt_ids = self._fit(
                self.encode_prompt(prompt_text, prepend_bos=params.prepend_bos),
                max_tokens,
                min(c.n_ctx for c in ctxs),
            )
            init_lps = []
            seqs = []
            for ctx in ctxs:
                parent, lp, _, _ = ctx.prefill(prompt_ids)
                init_lps.append(lp)
                ctx.pinned.add(parent)
                seqs.append(ctx.fork(parent))
                ctx.pinned.discard(parent)
                ctx.pinned.add(seqs[-1])

            yield {
                "type": "meta",
                "promptTokens": len(prompt_ids),
                "cachedTokens": 0,
                "prefillMs": round((time.perf_counter() - t_pre) * 1000.0, 1),
                "n": n,
                "passLevels": pass_levels,
            }

            eos_id = self.eos_token_id
            branch_detoks = [self._new_stream_detokenizer() for _ in range(n)]
            branch_done = [False] * n
            current_ids = [0] * n
            total_toks = 0
            t_start = time.perf_counter()
            try:
                for step in range(max_tokens):
                    if cancel_event.is_set() or all(branch_done):
                        break
                    step_items = []
                    for b, p in enumerate(pass_levels):
                        if branch_done[b]:
                            continue
                        if step == 0:
                            raw_lp = init_lps[b]
                        else:
                            row = ctxs[b].decode_step([seqs[b]], [len(prompt_ids) + step - 1], [current_ids[b]])[0]
                            raw_lp = _log_softmax(row)
                        tok_id = _sample_one(raw_lp, params.temperature, params.top_p, params.min_p, params.top_k, self._rng)
                        stats = _extract_token_stats(raw_lp, tok_id, params.top_logprobs, self.decode_single_token)
                        branch_detoks[b].add_token(tok_id)
                        seg = branch_detoks[b].last_segment
                        current_ids[b] = tok_id
                        total_toks += 1
                        finish_reason = None
                        if eos_id is not None and tok_id == eos_id:
                            branch_done[b], finish_reason = True, "eos"
                        elif step == max_tokens - 1:
                            branch_done[b], finish_reason = True, "length"
                        step_items.append(
                            {
                                "branchIndex": b,
                                "numPasses": p,
                                "tokenId": tok_id,
                                "text": seg,
                                "tokenStr": self.decode_single_token(tok_id),
                                "logprob": stats["logprob"],
                                "prob": stats["prob"],
                                "entropy": stats["entropy"],
                                "topK": stats["top_k"],
                                "finished": branch_done[b],
                                "finishReason": finish_reason,
                            }
                        )
                    if step_items:
                        yield {"type": "step", "step": step, "items": step_items}
            finally:
                for ctx, s in zip(ctxs, seqs):
                    ctx.free_seq(s)

            elapsed = max(1e-6, time.perf_counter() - t_start)
            yield {
                "type": "done",
                "totalTokens": total_toks,
                "tokensPerSec": round(total_toks / elapsed, 1),
                "elapsedSec": round(elapsed, 2),
                "batched": False,
                "cancelled": cancel_event.is_set(),
            }
