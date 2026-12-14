"""FastAPI server for Inky — local branching writing studio for base models."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import ipaddress
import json
import os
import platform
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from params import BackendCapabilities, NullPrefixCache, SampleParams
import store


class UnconfiguredEngine:
    """Graceful fallback when MLX is unavailable and INKY_API_BASE is not set."""

    backend_name = "unconfigured"
    capabilities = BackendCapabilities(
        logprobs=False,
        loopControl=False,
        forcedFirstToken=False,
        prefixCache=False,
    )

    def __init__(self, reason: str):
        self.model_id = ""
        self.status = "error"
        self.error = reason
        self.load_seconds = None
        self.default_num_passes = 1
        self.bos_token_id = None
        self.supports_batch = False
        self.prefix_cache = NullPrefixCache()

    def load_model(self) -> None:
        return None

    def get_status(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "modelId": self.model_id,
            "backend": self.backend_name,
            "capabilities": self.capabilities.to_dict(),
            "error": self.error,
            "loadSeconds": None,
            "defaultNumPasses": self.default_num_passes,
            "slidingWindowSize": None,
            "cacheEntries": 0,
            "cacheMB": 0.0,
            "supportsBatch": False,
        }


def create_engine() -> Any:
    """Select the configured inference engine without importing MLX on non-Apple hosts."""
    backend_pref = os.environ.get("INKY_BACKEND", "auto").strip().lower()
    api_base = os.environ.get("INKY_API_BASE", "").strip()
    api_key = os.environ.get("INKY_API_KEY", "").strip()
    model_override = (
        os.environ.get("INKY_MODEL_ID") or os.environ.get("INKLING_MODEL_ID") or ""
    ).strip()

    if api_base or backend_pref in ("openai", "http", "openai-http"):
        if not api_base:
            return UnconfiguredEngine(
                "INKY_BACKEND=openai requires INKY_API_BASE (e.g. http://127.0.0.1:8080/v1)."
            )
        from engine_openai import OpenAICompletionsEngine

        return OpenAICompletionsEngine(
            api_base=api_base,
            model_id=model_override,
            api_key=api_key,
        )

    is_apple_silicon = sys.platform == "darwin" and platform.machine() == "arm64"
    if backend_pref == "mlx" or (backend_pref == "auto" and is_apple_silicon):
        try:
            from engine import InklingLoomEngine, MODEL_ID

            return InklingLoomEngine(model_id=model_override or MODEL_ID)
        except Exception as exc:
            return UnconfiguredEngine(
                f"Failed to initialize MLX backend ({exc}). "
                "On non-Apple hardware, point INKY_API_BASE at llama-server, vLLM, or any OpenAI-compatible /v1/completions server."
            )

    return UnconfiguredEngine(
        "No inference backend configured. Set INKY_API_BASE (e.g. http://127.0.0.1:8080/v1) "
        "to connect to llama-server, vLLM, SGLang, LM Studio, or another OpenAI-compatible base-model server."
    )


engine: Any = create_engine()
# Pin all MLX Metal operations to a single persistent worker thread so
# thread-local GPU streams remain valid across cached KV arrays & requests.
gpu_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="inky-engine")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load model on the persistent worker thread on startup
    lazy = os.environ.get("INKY_LAZY_LOAD", os.environ.get("INKLING_LAZY_LOAD", "0"))
    if lazy != "1":
        gpu_executor.submit(_safe_load_model)
    yield
    gpu_executor.shutdown(wait=False)


def _safe_load_model() -> None:
    try:
        engine.load_model()
    except Exception as exc:
        print(f"[inky] Failed to load model: {exc}", flush=True)


class _SmartGZipMiddleware:
    """GZip large JSON & static responses (e.g. multi-MB looms over Wi-Fi) without buffering SSE."""

    def __init__(self, app_asgi: Any, minimum_size: int = 1024):
        self.app_asgi = app_asgi
        self.gzip = GZipMiddleware(app_asgi, minimum_size=minimum_size)

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") == "http" and scope.get("path") == "/api/generate":
            await self.app_asgi(scope, receive, send)
        else:
            await self.gzip(scope, receive, send)


def _hostname(value: str) -> str:
    """Hostname from a Host header value, without port/brackets, lowercased."""
    value = value.strip().lower().rstrip(".")
    if value.startswith("["):
        return value[1:].split("]", 1)[0]
    return value.rsplit(":", 1)[0] if value.count(":") == 1 else value


def _host_allowed(hostname: str) -> bool:
    """True for hosts Inky is meant to be reached by: loopback, LAN, Tailscale.

    A public hostname resolving to this server (DNS rebinding) is not in
    this set, so a third-party site cannot reach the unauthenticated API
    through the user's browser. Operators serving Inky under another name
    can allow it explicitly with INKY_ALLOWED_HOSTS (comma-separated,
    ``*.example.com`` matches subdomains).
    """
    if not hostname:
        return False
    for entry in os.environ.get("INKY_ALLOWED_HOSTS", "").split(","):
        entry = entry.strip().lower().rstrip(".")
        if entry and (
            hostname == entry
            or (entry.startswith("*.") and hostname.endswith(entry[1:]))
        ):
            return True
    if hostname == "localhost" or hostname.endswith((".localhost", ".local", ".ts.net")):
        return True
    try:
        ip = ipaddress.ip_address(hostname)
    except ValueError:
        return False
    # 100.64.0.0/10 is CGNAT space (Tailscale); ipaddress calls it neither
    # private nor global, so allow it explicitly.
    return bool(
        ip.is_loopback
        or ip.is_private
        or ip.is_link_local
        or (ip.version == 4 and ip in ipaddress.ip_network("100.64.0.0/10"))
    )


class _LocalAccessMiddleware:
    """Reject DNS-rebinding hosts and cross-origin state-changing requests.

    Inky has no authentication: it is a local app, optionally exposed to a
    LAN/Tailscale network with --network. Without these checks any website
    the user visits could POST to the local API (simple requests need no
    CORS preflight), and a rebinding hostname could read responses too.
    Same-origin browser requests and non-browser clients (no Origin) pass.
    """

    def __init__(self, app_asgi: Any):
        self.app_asgi = app_asgi

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") == "http":
            headers = {
                k.decode("latin1").lower(): v.decode("latin1")
                for k, v in scope.get("headers", [])
            }
            host = _hostname(headers.get("host", ""))
            origin = headers.get("origin", "")
            origin_host = _hostname(urlparse(origin).hostname or "") if origin else ""
            rejected = bool(host) and not _host_allowed(host)
            if not rejected and origin and scope.get("method") not in (
                "GET",
                "HEAD",
                "OPTIONS",
            ):
                # Compare hostnames only, so the Vite dev server on another
                # localhost port still counts as same-site.
                rejected = not origin_host or origin_host != host
            if rejected:
                body = b'{"detail":"Forbidden host or origin"}'
                await send(
                    {
                        "type": "http.response.start",
                        "status": 403,
                        "headers": [
                            (b"content-type", b"application/json"),
                            (b"content-length", str(len(body)).encode()),
                        ],
                    }
                )
                await send({"type": "http.response.body", "body": body})
                return
        await self.app_asgi(scope, receive, send)


app = FastAPI(title="Inky", lifespan=lifespan)
app.add_middleware(_SmartGZipMiddleware, minimum_size=1024)
app.add_middleware(_LocalAccessMiddleware)


async def _run_cancellable_gpu(request: Request, fn: Any, *args: Any) -> Any:
    """Run a GPU call on gpu_executor and set cancel_event immediately if client disconnects."""
    cancel_event = threading.Event()
    loop = asyncio.get_running_loop()
    fut = loop.run_in_executor(gpu_executor, fn, *args, cancel_event)

    async def watch_disconnect() -> None:
        while not fut.done():
            if await request.is_disconnected():
                cancel_event.set()
                return
            await asyncio.sleep(0.12)

    watcher = asyncio.create_task(watch_disconnect())
    try:
        return await fut
    finally:
        watcher.cancel()
        try:
            await watcher
        except asyncio.CancelledError:
            pass


class GenerateRequest(BaseModel):
    prompt: str = ""
    n: int = Field(default=4, ge=1, le=8)
    maxTokens: int = Field(default=80, ge=1, le=1024)
    temperature: float = Field(default=1.0, ge=0.0, le=3.0)
    topP: float = Field(default=1.0, ge=0.0, le=1.0)
    minP: float = Field(default=0.02, ge=0.0, le=1.0)
    topK: int = Field(default=0, ge=0, le=500)
    repetitionPenalty: float = Field(default=1.0, ge=0.5, le=2.0)
    topLogprobs: int = Field(default=10, ge=1, le=32)
    numPasses: int = Field(default=3, ge=1, le=6)
    loopAlpha: float = Field(default=0.0, ge=-1.5, le=2.0)
    mode: str = Field(default="normal")  # "normal" | "loop_race"
    stopMode: str = Field(default="natural")  # "natural" | "fork" | "exact"
    stopStrings: list[str] = Field(default_factory=list)
    seed: int | None = None
    forcedFirstTokenId: int | None = None
    forcedFirstTokenText: str | None = None
    prependBos: bool = True


class HorizonRequest(BaseModel):
    prompt: str = ""
    k: int = Field(default=4, ge=1, le=8)
    rolloutTokens: int = Field(default=9, ge=1, le=20)
    numPasses: int = Field(default=3, ge=1, le=6)
    includeLoopDelta: bool = True
    prependBos: bool = True


class LoopDiffRequest(BaseModel):
    prefix: str = ""
    tokenIds: list[int] = Field(default_factory=list)
    prependBos: bool = True


class ConeRequest(BaseModel):
    prompt: str = ""
    depth: int = Field(default=3, ge=1, le=4)
    maxChildren: int = Field(default=3, ge=1, le=5)
    topP: float = Field(default=0.85, ge=0.1, le=1.0)
    numPasses: int = Field(default=3, ge=1, le=6)
    prependBos: bool = True


class ProbeRequest(BaseModel):
    prompt: str = ""
    topK: int = Field(default=12, ge=1, le=32)
    loopLens: bool = False
    numPasses: int = Field(default=3, ge=1, le=6)
    prependBos: bool = True


class TokenizeRequest(BaseModel):
    text: str = ""
    prependBos: bool = False


class CreateTreeRequest(BaseModel):
    title: str = "Untitled Loom"
    rootText: str = ""


@app.get("/api/status")
async def api_status() -> dict[str, Any]:
    return engine.get_status()


@app.post("/api/model/load")
async def api_load_model() -> dict[str, Any]:
    if engine.status in ("idle", "error"):
        gpu_executor.submit(_safe_load_model)
    return engine.get_status()


@app.post("/api/cache/clear")
async def api_clear_cache() -> dict[str, Any]:
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(gpu_executor, engine.prefix_cache.clear)
    return engine.get_status()


@app.post("/api/tokenize")
async def api_tokenize(req: TokenizeRequest) -> dict[str, Any]:
    if engine.status != "ready":
        raise HTTPException(status_code=503, detail="Model is not loaded yet.")
    tokens = await asyncio.to_thread(engine.tokenize_text, req.text, req.prependBos)
    return {"tokens": tokens, "count": len(tokens)}


@app.post("/api/probe")
async def api_probe(req: ProbeRequest, request: Request) -> dict[str, Any]:
    if engine.status != "ready":
        raise HTTPException(status_code=503, detail="Model is not loaded yet.")
    try:
        return await _run_cancellable_gpu(
            request,
            engine.probe_next_tokens,
            req.prompt,
            req.topK,
            req.loopLens,
            req.numPasses,
            req.prependBos,
        )
    except InterruptedError:
        raise HTTPException(status_code=499, detail="Request cancelled")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/horizon")
async def api_horizon(req: HorizonRequest, request: Request) -> dict[str, Any]:
    if engine.status != "ready":
        raise HTTPException(status_code=503, detail="Model is not loaded yet.")
    try:
        return await _run_cancellable_gpu(
            request,
            engine.compute_horizon,
            req.prompt,
            req.k,
            req.rolloutTokens,
            req.numPasses,
            req.includeLoopDelta,
            req.prependBos,
        )
    except InterruptedError:
        raise HTTPException(status_code=499, detail="Request cancelled")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/loop-diff")
async def api_loop_diff(req: LoopDiffRequest) -> dict[str, Any]:
    if engine.status != "ready":
        raise HTTPException(status_code=503, detail="Model is not loaded yet.")
    if not getattr(engine.capabilities, "loopControl", False):
        raise HTTPException(
            status_code=400,
            detail="Current backend does not support per-pass loop inspection.",
        )
    try:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            gpu_executor,
            engine.compute_loop_diff,
            req.prefix,
            req.tokenIds,
            req.prependBos,
        )
    except NotImplementedError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/cone")
async def api_cone(req: ConeRequest, request: Request) -> dict[str, Any]:
    if engine.status != "ready":
        raise HTTPException(status_code=503, detail="Model is not loaded yet.")
    try:
        return await _run_cancellable_gpu(
            request,
            engine.compute_cone,
            req.prompt,
            req.depth,
            req.maxChildren,
            req.topP,
            req.numPasses,
            req.prependBos,
        )
    except InterruptedError:
        raise HTTPException(status_code=499, detail="Request cancelled")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/generate")
async def api_generate(req: GenerateRequest, request: Request):
    if engine.status != "ready":
        raise HTTPException(status_code=503, detail="Model is not loaded yet.")
    if req.mode == "loop_race" and not getattr(engine.capabilities, "loopControl", False):
        raise HTTPException(
            status_code=400,
            detail="Current backend does not support Compare Loop Passes.",
        )

    params = SampleParams(
        n=req.n,
        max_tokens=req.maxTokens,
        temperature=req.temperature,
        top_p=req.topP,
        min_p=req.minP,
        top_k=req.topK,
        repetition_penalty=req.repetitionPenalty,
        top_logprobs=req.topLogprobs,
        num_passes=req.numPasses,
        loop_alpha=req.loopAlpha,
        stop_strings=req.stopStrings,
        stop_mode=req.stopMode,
        seed=req.seed,
        forced_first_token_id=req.forcedFirstTokenId,
        forced_first_token_text=req.forcedFirstTokenText,
        prepend_bos=req.prependBos,
    )

    cancel_event = threading.Event()
    queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def worker() -> None:
        try:
            gen = (
                engine.generate_loop_race_stream(req.prompt, params, cancel_event)
                if req.mode == "loop_race"
                else engine.generate_branches_stream(req.prompt, params, cancel_event)
            )
            for event in gen:
                loop.call_soon_threadsafe(queue.put_nowait, event)
        except Exception as exc:
            loop.call_soon_threadsafe(
                queue.put_nowait, {"type": "error", "message": str(exc)}
            )
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)

    gpu_executor.submit(worker)

    async def event_stream():
        try:
            while True:
                if await request.is_disconnected():
                    cancel_event.set()
                    break
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=0.5)
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
                    continue
                if item is None:
                    break
                ev_type = item.get("type", "message")
                payload = json.dumps(item, ensure_ascii=False)
                yield f"event: {ev_type}\ndata: {payload}\n\n"
        finally:
            cancel_event.set()

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# --- Tree CRUD ---

@app.get("/api/trees")
async def api_list_trees() -> dict[str, Any]:
    trees = store.list_trees()
    if not trees:
        starter = store.create_default_tree(
            title="Inkling Base — First Loom",
            root_text=(
                "Field notes from the third recursion, dated December 11:\n\n"
                "When we opened the glass case beneath the observatory floor, the brass astrolabe was still warm, "
                "its innermost ring turning slowly against the direction of the stars. Beside it lay a single folded sheet "
                "written in a cramped hand:\n\n\""
            ),
        )
        trees = store.list_trees()
        return {"trees": trees, "initialTreeId": starter["id"]}
    return {"trees": trees}


@app.post("/api/trees")
async def api_create_tree(req: CreateTreeRequest) -> dict[str, Any]:
    return store.create_default_tree(title=req.title, root_text=req.rootText)


@app.get("/api/trees/{tree_id}")
async def api_get_tree(tree_id: str) -> dict[str, Any]:
    tree = store.get_tree(tree_id)
    if tree is None:
        raise HTTPException(status_code=404, detail="Tree not found")
    return tree


@app.put("/api/trees/{tree_id}")
async def api_save_tree(tree_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    payload["id"] = tree_id
    return store.save_tree(payload)


@app.delete("/api/trees/{tree_id}")
async def api_delete_tree(tree_id: str) -> dict[str, Any]:
    ok = store.delete_tree(tree_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Tree not found")
    return {"deleted": tree_id}


# --- Serve built frontend if present ---

FRONTEND_DIST = (Path(__file__).parent.parent / "frontend" / "dist").resolve()
if (FRONTEND_DIST / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIST / "assets")), name="assets")


@app.get("/{full_path:path}")
async def serve_spa(full_path: str):
    if full_path.startswith("api/"):
        raise HTTPException(status_code=404, detail="Not found")
    dist = FRONTEND_DIST.resolve()
    if not dist.exists():
        raise HTTPException(status_code=404, detail="Frontend not built")
    # Strip leading slashes so pathlib never treats full_path as absolute,
    # then verify strict containment inside FRONTEND_DIST after resolving.
    rel = full_path.lstrip("/")
    if rel:
        target = (dist / rel).resolve()
        if target.is_relative_to(dist) and target.is_file():
            return FileResponse(target)
    return FileResponse(dist / "index.html")
