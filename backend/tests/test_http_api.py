"""Boundary-level HTTP tests against FastAPI `server.app` with zero GPU/MLX required."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from urllib.parse import unquote

# Force non-MLX initialization before importing server so this suite runs anywhere (CI, sandbox, Linux, Windows).
os.environ.setdefault("INKY_LAZY_LOAD", "1")
os.environ.setdefault("INKY_BACKEND", "openai")
os.environ.setdefault("INKY_API_BASE", "http://127.0.0.1:1/v1")

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from params import (  # noqa: E402
    BackendCapabilities,
    NullPrefixCache,
    SampleParams,
    should_pause_before_fork,
    should_stop_pacing,
)
import server  # noqa: E402
import store  # noqa: E402


async def _asgi_request(
    app,
    method: str,
    raw_path: bytes,
    body: bytes = b"",
    headers: list[tuple[bytes, bytes]] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    """Raw ASGI request helper preserving raw_path bytes and handling disconnect cleanly."""
    req_headers = list(headers or [])
    if body and not any(k.lower() == b"content-type" for k, _ in req_headers):
        req_headers.append((b"content-type", b"application/json"))

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method.upper(),
        "scheme": "http",
        "path": unquote(raw_path.decode("latin1")),
        "raw_path": raw_path,
        "query_string": b"",
        "headers": req_headers,
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 8765),
    }

    status_code = 500
    resp_headers: dict[str, str] = {}
    chunks: list[bytes] = []
    sent_body = False
    disconnect = asyncio.Event()

    async def receive():
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": body, "more_body": False}
        await disconnect.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = message["status"]
            for k, v in message.get("headers", []):
                resp_headers[k.decode("latin1").lower()] = v.decode("latin1")
        elif message["type"] == "http.response.body":
            chunks.append(message.get("body", b""))
            if not message.get("more_body", False):
                disconnect.set()

    await app(scope, receive, send)
    return status_code, resp_headers, b"".join(chunks)


class _FakeEngine:
    """In-memory engine implementing Inky's backend contract for fast HTTP boundary tests."""

    def __init__(self, loop_control: bool = False):
        self.backend_name = "fake"
        self.model_id = "fake/test-base"
        self.status = "ready"
        self.error = None
        self.default_num_passes = 3 if loop_control else 1
        self.prefix_cache = NullPrefixCache()
        self.capabilities = BackendCapabilities(
            logprobs=True,
            loopControl=loop_control,
            forcedFirstToken=loop_control,
            prefixCache=loop_control,
        )
        self.last_params: SampleParams | None = None

    def get_status(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "modelId": self.model_id,
            "backend": self.backend_name,
            "capabilities": self.capabilities.to_dict(),
            "error": self.error,
            "loadSeconds": 0.01,
            "defaultNumPasses": self.default_num_passes,
            "activeMemoryGb": 0.0,
            "peakMemoryGb": 0.0,
            "prefixCacheEntries": 0,
            "prefixCacheMb": 0.0,
            "batchedDecode": True,
        }

    def compute_loop_diff(
        self,
        prefix: str,
        token_ids: list[int],
        prepend_bos: bool = True,
        cancel_event: Any = None,
    ):
        return {
            "elapsedMs": 1.0,
            "tokens": [
                {
                    "tokenId": tid,
                    "klBits": 0.5,
                    "p1Prob": 0.3,
                    "p3Prob": 0.5,
                    "probDelta": 0.2,
                    "top1Changed": False,
                    "p1Top1": "a",
                    "p3Top1": "a",
                }
                for tid in token_ids
            ],
        }

    def generate_branches_stream(self, prompt: str, params: SampleParams, cancel_event):
        self.last_params = params
        yield {
            "type": "meta",
            "promptTokens": 4,
            "cachedTokens": 0,
            "prefillMs": 1.0,
            "n": params.n,
            "numPasses": params.num_passes,
        }
        tok_text = params.forced_first_token_text or " world"
        yield {
            "type": "step",
            "step": 0,
            "items": [
                {
                    "branchIndex": i,
                    "tokenId": 42 + i,
                    "text": tok_text,
                    "tokenStr": tok_text,
                    "logprob": -0.2,
                    "prob": 0.8187,
                    "entropy": 0.6,
                    "topK": [{"id": 42 + i, "text": tok_text, "logprob": -0.2, "prob": 0.8187}],
                    "finished": True,
                    "finishReason": "length",
                }
                for i in range(params.n)
            ],
        }
        yield {
            "type": "done",
            "totalTokens": params.n,
            "tokensPerSec": 100.0,
            "elapsedSec": 0.01,
            "batched": True,
            "cancelled": False,
        }


class TestStaticSecurityAndCors(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._orig_dist = server.FRONTEND_DIST
        dist = Path(self._tmp.name)
        (dist / "index.html").write_text("<!doctype html><title>Inky</title>", encoding="utf-8")
        (dist / "manifest.webmanifest").write_text('{"name":"Inky"}', encoding="utf-8")
        server.FRONTEND_DIST = dist

    def tearDown(self):
        server.FRONTEND_DIST = self._orig_dist
        self._tmp.cleanup()

    def test_serve_spa_blocks_absolute_and_traversal_paths(self):
        index_bytes = (server.FRONTEND_DIST / "index.html").read_bytes()
        for raw_path in (
            b"//etc/hosts",
            b"///etc/hosts",
            b"/..%2f..%2fREADME.md",
            b"/../../README.md",
            b"/../package.json",
            b"/%2e%2e/%2e%2e/README.md",
        ):
            status, _, body = asyncio.run(_asgi_request(server.app, "GET", raw_path))
            self.assertEqual(status, 200, f"Unexpected status for {raw_path!r}")
            self.assertEqual(body, index_bytes, f"Traversal escaped dist/ for {raw_path!r}")

    def test_serve_spa_serves_valid_dist_file(self):
        manifest = server.FRONTEND_DIST / "manifest.webmanifest"
        status, _, body = asyncio.run(_asgi_request(server.app, "GET", b"/manifest.webmanifest"))
        self.assertEqual(status, 200)
        self.assertEqual(body, manifest.read_bytes())

    def test_unknown_api_route_returns_404_not_spa(self):
        status, _, _ = asyncio.run(_asgi_request(server.app, "GET", b"/api/does-not-exist"))
        self.assertEqual(status, 404)

    def test_no_wildcard_cors_headers(self):
        orig_engine = server.engine
        server.engine = _FakeEngine(loop_control=False)
        try:
            status, headers, _ = asyncio.run(
                _asgi_request(
                    server.app,
                    "GET",
                    b"/api/status",
                    headers=[(b"origin", b"https://evil.example")],
                )
            )
            self.assertEqual(status, 200)
            self.assertNotIn("access-control-allow-origin", headers)
            self.assertNotIn("access-control-allow-credentials", headers)
        finally:
            server.engine = orig_engine


class TestTreeCrudAndCapabilities(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._orig_data_dir = store.DATA_DIR
        self._orig_engine = server.engine
        store.DATA_DIR = Path(self._tmp.name)

    def tearDown(self):
        store.DATA_DIR = self._orig_data_dir
        server.engine = self._orig_engine
        self._tmp.cleanup()

    def test_tree_crud_lifecycle_and_safe_id_sanitization(self):
        # Create
        status, _, body = asyncio.run(
            _asgi_request(
                server.app,
                "POST",
                b"/api/trees",
                body=json.dumps({"title": "Test Story", "rootText": "Once upon a time"}).encode(),
            )
        )
        self.assertEqual(status, 200)
        created = json.loads(body)
        tid = created["id"]
        self.assertEqual(created["title"], "Test Story")

        # Read
        status, _, body = asyncio.run(_asgi_request(server.app, "GET", f"/api/trees/{tid}".encode()))
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["id"], tid)

        # Update
        created["title"] = "Renamed Story"
        status, _, body = asyncio.run(
            _asgi_request(
                server.app,
                "PUT",
                f"/api/trees/{tid}".encode(),
                body=json.dumps(created).encode(),
            )
        )
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["title"], "Renamed Story")

        # Incremental PATCH: add 1 child node + update parent + update title without full-tree PUT
        root_id = created["rootId"]
        root_copy = dict(created["nodes"][root_id])
        root_copy["children"] = ["node_child_1"]
        child_node = {
            "id": "node_child_1",
            "parentId": root_id,
            "children": [],
            "text": " and then the fog lifted.",
            "tokens": [],
            "source": "model",
            "createdAt": 1.0,
            "bookmarked": True,
            "collapsed": False,
        }
        status, _, body = asyncio.run(
            _asgi_request(
                server.app,
                "PATCH",
                f"/api/trees/{tid}".encode(),
                body=json.dumps(
                    {
                        "title": "Patched Story",
                        "activeNodeId": "node_child_1",
                        "upsertNodes": [root_copy, child_node],
                        "deleteNodeIds": [],
                    }
                ).encode(),
            )
        )
        self.assertEqual(status, 200)
        patch_res = json.loads(body)
        self.assertEqual(patch_res["nodeCount"], 2)
        self.assertEqual(patch_res["title"], "Patched Story")

        status, _, body = asyncio.run(_asgi_request(server.app, "GET", f"/api/trees/{tid}".encode()))
        self.assertEqual(status, 200)
        reloaded = json.loads(body)
        self.assertEqual(reloaded["activeNodeId"], "node_child_1")
        self.assertIn("node_child_1", reloaded["nodes"])
        self.assertEqual(reloaded["nodes"]["node_child_1"]["text"], " and then the fog lifted.")

        # Incremental PATCH delete node
        root_copy["children"] = []
        status, _, body = asyncio.run(
            _asgi_request(
                server.app,
                "PATCH",
                f"/api/trees/{tid}".encode(),
                body=json.dumps(
                    {
                        "activeNodeId": root_id,
                        "upsertNodes": [root_copy],
                        "deleteNodeIds": ["node_child_1"],
                    }
                ).encode(),
            )
        )
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["nodeCount"], 1)

        # Safe ID sanitization: traversal characters cannot escape DATA_DIR
        evil_payload = dict(created)
        evil_payload["id"] = "../../escaped"
        saved = store.save_tree(evil_payload)
        self.assertEqual(saved["id"], "../../escaped")
        for p in store.DATA_DIR.glob("*"):
            self.assertTrue(p.resolve().is_relative_to(store.DATA_DIR.resolve()))

        # Delete
        status, _, _ = asyncio.run(_asgi_request(server.app, "DELETE", f"/api/trees/{tid}".encode()))
        self.assertEqual(status, 200)
        status, _, _ = asyncio.run(_asgi_request(server.app, "GET", f"/api/trees/{tid}".encode()))
        self.assertEqual(status, 404)

    def test_legacy_json_imports_once_without_deleting_backup_or_resurrecting(self):
        legacy_file = store.DATA_DIR / "tree_legacy01.json"
        legacy_payload = {
            "id": "tree_legacy01",
            "title": "Legacy Loom",
            "createdAt": 100.0,
            "updatedAt": 200.0,
            "rootId": "n0",
            "activeNodeId": "n0",
            "nodes": {
                "n0": {
                    "id": "n0",
                    "parentId": None,
                    "children": [],
                    "text": "Preserved legacy prose.",
                    "tokens": [],
                    "source": "human",
                    "createdAt": 100.0,
                    "bookmarked": False,
                    "collapsed": False,
                }
            },
        }
        legacy_file.write_text(json.dumps(legacy_payload), encoding="utf-8")

        listed = store.list_trees()
        self.assertTrue(any(t["id"] == "tree_legacy01" and t["title"] == "Legacy Loom" for t in listed))
        loaded = store.get_tree("tree_legacy01")
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded["nodes"]["n0"]["text"], "Preserved legacy prose.")
        # Original backup file stays intact on disk
        self.assertTrue(legacy_file.exists())

        # Deleting from SQLite must NOT resurrect on subsequent list_trees()
        self.assertTrue(store.delete_tree("tree_legacy01"))
        self.assertTrue(legacy_file.exists())
        self.assertFalse(any(t["id"] == "tree_legacy01" for t in store.list_trees()))

    def test_capabilities_contract_and_loop_gating(self):
        # Backend WITHOUT loop control
        fake = _FakeEngine(loop_control=False)
        server.engine = fake

        status, _, body = asyncio.run(_asgi_request(server.app, "GET", b"/api/status"))
        self.assertEqual(status, 200)
        data = json.loads(body)
        self.assertEqual(data["backend"], "fake")
        self.assertFalse(data["capabilities"]["loopControl"])
        self.assertTrue(data["capabilities"]["logprobs"])

        # /api/loop-diff and loop_race must cleanly return HTTP 400
        status, _, _ = asyncio.run(
            _asgi_request(
                server.app,
                "POST",
                b"/api/loop-diff",
                body=json.dumps({"prefix": "hi", "tokenIds": [1, 2]}).encode(),
            )
        )
        self.assertEqual(status, 400)

        status, _, _ = asyncio.run(
            _asgi_request(
                server.app,
                "POST",
                b"/api/generate",
                body=json.dumps({"prompt": "hi", "mode": "loop_race"}).encode(),
            )
        )
        self.assertEqual(status, 400)

        # Normal SSE generation succeeds and forwards forcedFirstTokenText
        status, headers, body = asyncio.run(
            _asgi_request(
                server.app,
                "POST",
                b"/api/generate",
                body=json.dumps(
                    {"prompt": "Hello", "n": 2, "maxTokens": 4, "forcedFirstTokenText": " moon"}
                ).encode(),
            )
        )
        self.assertEqual(status, 200)
        self.assertIn("text/event-stream", headers.get("content-type", ""))
        sse_text = body.decode("utf-8")
        self.assertIn("event: meta", sse_text)
        self.assertIn("event: step", sse_text)
        self.assertIn("event: done", sse_text)
        self.assertIsNotNone(fake.last_params)
        self.assertEqual(fake.last_params.forced_first_token_text, " moon")

        # Backend WITH loop control allows /api/loop-diff
        server.engine = _FakeEngine(loop_control=True)
        status, _, body = asyncio.run(
            _asgi_request(
                server.app,
                "POST",
                b"/api/loop-diff",
                body=json.dumps({"prefix": "hi", "tokenIds": [1, 2]}).encode(),
            )
        )
        self.assertEqual(status, 200)
        self.assertEqual(len(json.loads(body)["tokens"]), 2)


class TestSemanticAndEntropixPacing(unittest.TestCase):
    def test_natural_mode_respects_abbreviations_and_stops_on_clean_sentence_or_paragraph(self):
        # Abbreviations and ellipses must NOT trigger false early stops
        self.assertIsNone(should_stop_pacing("The letter was handed to Dr.", 50, 72, "natural"))
        self.assertIsNone(should_stop_pacing("He waited in the fog...", 50, 72, "natural"))
        # Below minimum sentence floor: keep going
        self.assertIsNone(should_stop_pacing("Short sentence.", 10, 72, "natural"))
        # Clean sentence past floor (including closing quote!) triggers "natural"
        self.assertEqual(
            should_stop_pacing('The salt spelled out "1847–1895."', 46, 72, "natural"),
            "natural",
        )
        # Clean paragraph break past paragraph floor triggers "natural"
        self.assertEqual(
            should_stop_pacing("The bell rang once across the harbor.\n\n", 24, 72, "natural"),
            "natural",
        )

    def test_fork_mode_pauses_at_high_entropy_crossroads_only(self):
        # Locked-in token (low entropy / high top-1) keeps cruising
        self.assertIsNone(
            should_stop_pacing("The brigantine was", 25, 72, "fork", entropy_bits=0.4, top_probs=[0.95, 0.03])
        )
        # Below minimum floor: does not stop prematurely
        self.assertIsNone(
            should_stop_pacing("At", 4, 72, "fork", entropy_bits=4.8, top_probs=[0.22, 0.20, 0.18])
        )
        # Genuine creative crossroads (high entropy + strong competition) pauses cleanly!
        self.assertEqual(
            should_stop_pacing("Beneath the floorboards lay a", 26, 72, "fork", entropy_bits=4.4, top_probs=[0.24, 0.21, 0.16]),
            "fork",
        )
        # Exact mode never stops early
        self.assertIsNone(
            should_stop_pacing("Clean ending.\n\n", 50, 72, "exact", entropy_bits=5.0, top_probs=[0.2, 0.2])
        )

    def test_pre_commit_fork_stops_before_scale_invariant_crossroads_only(self):
        base_hist = [1.8, 2.2, 2.0, 2.4, 1.9, 2.1, 2.3, 1.7, 2.5, 2.0, 2.2, 1.8, 2.1, 2.0]
        # Ordinary moderate-entropy prose near running mean must NOT trigger early pile-ups
        self.assertIsNone(
            should_pause_before_fork(
                "He leaned back, arms folded, the",
                24,
                280,
                entropy_bits=2.4,
                top_candidates=[
                    {"text": " lantern", "prob": 0.24},
                    {"text": " brass", "prob": 0.16},
                    {"text": " candle", "prob": 0.11},
                ],
                entropy_history=base_hist,
            )
        )
        # Single dominant choice (even with long-tail entropy) must NOT trigger a fork stop
        self.assertIsNone(
            should_pause_before_fork(
                "He leaned back and watched",
                24,
                280,
                entropy_bits=5.5,
                top_candidates=[
                    {"text": " the", "prob": 0.72},
                    {"text": " his", "prob": 0.10},
                    {"text": " a", "prob": 0.05},
                ],
                entropy_history=base_hist,
            )
        )
        # Mid-word split must NOT stop
        self.assertIsNone(
            should_pause_before_fork(
                "The cellar door groaned like a creat",
                24,
                280,
                entropy_bits=5.5,
                top_candidates=[
                    {"text": "ure", "prob": 0.22},
                    {"text": "ion", "prob": 0.16},
                    {"text": "or", "prob": 0.12},
                ],
                entropy_history=base_hist,
            )
        )
        # Scale-invariance check (language-agnostic): 0.5x, 1.0x, and 1.5x scaled entropies fire identically
        for scale in (0.5, 1.0, 1.5):
            self.assertEqual(
                should_pause_before_fork(
                    "Everyone's eyes were on ",
                    24,
                    280,
                    entropy_bits=3.6 * scale,
                    top_candidates=[
                        {"text": "Captain", "prob": 0.28},
                        {"text": "Voss", "prob": 0.14},
                        {"text": "Elena", "prob": 0.09},
                    ],
                    entropy_history=[h * scale for h in base_hist],
                ),
                "fork",
            )

    def test_natural_mode_handles_code_and_quote_balance(self):
        # Unclosed quote waits for closing quote before stopping
        self.assertIsNone(
            should_stop_pacing(
                'He whispered, "They brought in a woman with a cough.',
                46,
                72,
                "natural",
                prompt_text="At dusk. ",
            )
        )
        # Closing quote resolves balance and stops cleanly
        self.assertEqual(
            should_stop_pacing(
                'He whispered, "They brought in a woman with a cough."',
                47,
                72,
                "natural",
                prompt_text="At dusk. ",
            ),
            "natural",
        )
        # Indented Python code stops cleanly after a completed return line
        self.assertEqual(
            should_stop_pacing(
                "    merged = []\n    for lo, hi in sorted(intervals):\n        merged.append((lo, hi))\n    return merged\n",
                28,
                72,
                "natural",
                prompt_text="def merge_intervals(intervals):\n",
            ),
            "natural",
        )


if __name__ == "__main__":
    unittest.main()
