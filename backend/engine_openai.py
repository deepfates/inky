"""Universal OpenAI-compatible `/v1/completions` HTTP/SSE engine for Inky.

Connects to any OpenAI-compatible base-model completions server with zero native
dependencies or binary hacks:
- `llama-server` (official llama.cpp CUDA/Vulkan/Metal builds on Windows/Linux/macOS)
- `vLLM`, `SGLang`, `LM Studio`, `Ollama`
- Hosted base-model APIs (Hyperbolic, Together, OpenRouter, RunPod, etc.)

Configure via environment variables:
  INKY_API_BASE=http://127.0.0.1:8080/v1
  INKY_API_KEY=...              (optional)
  INKLING_MODEL_ID=...          (optional; auto-discovered from GET /models when unset)
"""

from __future__ import annotations

import json
import math
import queue
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Generator

from params import (
    BackendCapabilities,
    NullPrefixCache,
    SampleParams,
    should_pause_before_fork,
    should_stop_pacing,
)


def _stable_token_id(token_text: str) -> int:
    """Deterministic positive int ID for text-only HTTP backends."""
    # FNV-1a 32-bit hash kept positive and non-zero
    h = 2166136261
    for b in token_text.encode("utf-8", errors="replace"):
        h ^= b
        h = (h * 16777619) & 0x7FFFFFFF
    return h or 1


def _estimate_entropy_bits(top_probs: list[float]) -> float:
    """Estimate Shannon entropy (bits) from top-K probabilities plus residual mass."""
    clipped = [max(0.0, min(1.0, p)) for p in top_probs if p > 1e-12]
    if not clipped:
        return 0.0
    total_p = sum(clipped)
    h = -sum(p * math.log2(p) for p in clipped)
    # Conservative residual contribution if top-K covers < 99.5% of mass
    rem = max(0.0, 1.0 - total_p)
    if rem > 0.005:
        h += -rem * math.log2(rem)
    return round(max(0.0, h), 4)


def _normalize_top_logprobs(
    raw_top: Any, chosen_text: str, chosen_lp: float, top_k: int
) -> list[dict[str, Any]]:
    """Parse OpenAI dict `{tok: lp}` or llama-server list `[{token, logprob}]`."""
    entries: list[tuple[str, float]] = []
    if isinstance(raw_top, dict):
        for tok, lp in raw_top.items():
            if lp is not None:
                entries.append((str(tok), float(lp)))
    elif isinstance(raw_top, list):
        for item in raw_top:
            if isinstance(item, dict):
                tok = item.get("token") if "token" in item else item.get("text")
                lp = item.get("logprob")
                if tok is not None and lp is not None:
                    entries.append((str(tok), float(lp)))

    if not entries and chosen_text:
        entries.append((chosen_text, chosen_lp))

    entries.sort(key=lambda kv: kv[1], reverse=True)
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for tok, lp in entries[: max(1, top_k)]:
        if tok in seen:
            continue
        seen.add(tok)
        out.append(
            {
                "id": _stable_token_id(tok),
                "text": tok,
                "logprob": round(lp, 5),
                "prob": round(math.exp(max(-40.0, lp)), 6),
            }
        )
    return out


class OpenAICompletionsEngine:
    """HTTP/SSE completions backend implementing Inky's engine contract."""

    backend_name = "openai-http"
    capabilities = BackendCapabilities(
        logprobs=True,
        loopControl=False,
        forcedFirstToken=False,
        prefixCache=False,
    )

    def __init__(
        self,
        api_base: str,
        model_id: str = "",
        api_key: str = "",
        timeout_sec: float = 120.0,
    ):
        self.api_base = api_base.rstrip("/")
        self.model_id = model_id.strip()
        self.api_key = api_key.strip()
        self.timeout_sec = timeout_sec
        self.status = "idle"  # idle | loading | ready | error
        self.error: str | None = None
        self.load_seconds: float | None = None
        self.default_num_passes = 1
        self.bos_token_id: int | None = None
        self.supports_batch = True
        self.prefix_cache = NullPrefixCache()

    def _headers(self) -> dict[str, str]:
        hdrs = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if self.api_key:
            hdrs["Authorization"] = f"Bearer {self.api_key}"
        return hdrs

    def _request_json(self, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        url = f"{self.api_base}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(
            url,
            data=data,
            headers=self._headers(),
            method="POST" if data is not None else "GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:400]
            raise RuntimeError(f"HTTP {exc.code} from {url}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Could not reach {url}: {exc.reason}") from exc

    def _stream_completion_sse(
        self, payload: dict[str, Any], cancel_event: threading.Event
    ) -> Generator[dict[str, Any], None, None]:
        url = f"{self.api_base}/completions"
        req = urllib.request.Request(
            url,
            data=json.dumps({**payload, "stream": True}).encode("utf-8"),
            headers=self._headers(),
            method="POST",
        )
        try:
            resp = urllib.request.urlopen(req, timeout=self.timeout_sec)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:400]
            raise RuntimeError(f"HTTP {exc.code} from {url}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Could not reach {url}: {exc.reason}") from exc

        try:
            for raw_line in resp:
                if cancel_event.is_set():
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                try:
                    yield json.loads(body)
                except json.JSONDecodeError:
                    continue
        finally:
            resp.close()

    def load_model(self) -> None:
        if self.status in ("loading", "ready"):
            return
        self.status = "loading"
        self.error = None
        t0 = time.perf_counter()
        try:
            # Auto-discover model ID from /models if not configured
            try:
                models = self._request_json("/models")
                data = models.get("data") or []
                if not self.model_id and data:
                    first = data[0]
                    self.model_id = str(first.get("id") or first.get("model") or "default")
            except Exception as exc:
                if not self.model_id:
                    raise RuntimeError(
                        f"Could not connect to {self.api_base}/models ({exc}). "
                        "Make sure your completions server (e.g. llama-server or vLLM) is running."
                    ) from exc
            if not self.model_id:
                self.model_id = "default"
            self.load_seconds = round(time.perf_counter() - t0, 2)
            self.status = "ready"
        except Exception as exc:
            self.error = str(exc)
            self.status = "error"
            raise

    def get_status(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "error": self.error,
            "modelId": self.model_id or self.api_base,
            "backend": self.backend_name,
            "apiBase": self.api_base,
            "loadSeconds": self.load_seconds,
            "defaultNumPasses": self.default_num_passes,
            "slidingWindowSize": None,
            "bosTokenId": None,
            "eosTokenId": None,
            "activeMemoryGb": 0.0,
            "peakMemoryGb": 0.0,
            "prefixCacheEntries": 0,
            "prefixCacheMb": 0.0,
            "batchedDecode": True,
            "capabilities": self.capabilities.to_dict(),
        }

    def tokenize_text(self, text: str, prepend_bos: bool = False) -> list[dict[str, Any]]:
        # Lightweight whitespace/character fallback when server doesn't expose tokenize
        return [{"id": _stable_token_id(text), "text": text}] if text else []

    def _completion_payload(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float,
        top_p: float = 1.0,
        top_logprobs: int = 10,
        stop_strings: list[str] | None = None,
        seed: int | None = None,
        min_p: float = 0.0,
        top_k: int = 0,
        repetition_penalty: float = 1.0,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model_id,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "logprobs": max(1, min(20, int(top_logprobs))),
        }
        if stop_strings:
            payload["stop"] = stop_strings[:4]
        if seed is not None:
            payload["seed"] = int(seed)
        if min_p > 0.0:
            payload["min_p"] = min_p
        if top_k > 0:
            payload["top_k"] = top_k
        if repetition_penalty != 1.0:
            payload["repeat_penalty"] = repetition_penalty
        return payload

    def _extract_choice_tokens(
        self, choice: dict[str, Any], top_k: int
    ) -> list[dict[str, Any]]:
        """Extract one or more token step dicts from an OpenAI completion choice."""
        text = choice.get("text") or ""
        finish = choice.get("finish_reason")
        lp_obj = choice.get("logprobs") or {}
        tokens = lp_obj.get("tokens") or []
        token_lps = lp_obj.get("token_logprobs") or []
        top_lps = lp_obj.get("top_logprobs") or []

        # Single-chunk fallback when server omits `logprobs`
        if not tokens:
            if not text and not finish:
                return []
            return [
                {
                    "tokenId": _stable_token_id(text),
                    "text": text,
                    "tokenStr": text,
                    "logprob": 0.0,
                    "prob": 1.0,
                    "entropy": 0.0,
                    "topK": [{"id": _stable_token_id(text), "text": text, "logprob": 0.0, "prob": 1.0}]
                    if text
                    else [],
                    "finished": bool(finish),
                    "finishReason": finish,
                }
            ]

        out: list[dict[str, Any]] = []
        for idx, tok in enumerate(tokens):
            tok_str = str(tok)
            lp = float(token_lps[idx]) if idx < len(token_lps) and token_lps[idx] is not None else 0.0
            raw_top = top_lps[idx] if idx < len(top_lps) else None
            top_list = _normalize_top_logprobs(raw_top, tok_str, lp, top_k)
            ent = _estimate_entropy_bits([x["prob"] for x in top_list])
            is_last = idx == len(tokens) - 1
            out.append(
                {
                    "tokenId": _stable_token_id(tok_str),
                    "text": tok_str,
                    "tokenStr": tok_str,
                    "logprob": round(lp, 5),
                    "prob": round(math.exp(max(-40.0, lp)), 6),
                    "entropy": ent,
                    "topK": top_list,
                    "finished": bool(finish) if is_last else False,
                    "finishReason": finish if is_last else None,
                }
            )
        return out

    def probe_next_tokens(
        self,
        prompt_text: str,
        top_k: int = 12,
        loop_lens: bool = False,
        num_passes: int = 1,
        prepend_bos: bool = True,
        cancel_event: Any = None,
    ) -> dict[str, Any]:
        if self.status != "ready":
            raise RuntimeError(f"Model not ready (status={self.status})")
        t0 = time.perf_counter()
        payload = self._completion_payload(
            prompt=prompt_text,
            max_tokens=1,
            temperature=0.0,
            top_logprobs=max(top_k, 10),
        )
        resp = self._request_json("/completions", payload)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        choice = (resp.get("choices") or [{}])[0]
        toks = self._extract_choice_tokens(choice, top_k)
        top_list = toks[0]["topK"] if toks else []
        ent = toks[0]["entropy"] if toks else 0.0
        tail_mass = round(max(0.0, 1.0 - sum(float(o["prob"]) for o in top_list)), 5)
        prompt_toks = int((resp.get("usage") or {}).get("prompt_tokens") or 0)

        if loop_lens:
            return {
                "promptTokens": prompt_toks,
                "totalMs": elapsed_ms,
                "passes": [
                    {
                        "numPasses": self.default_num_passes,
                        "prefillMs": elapsed_ms,
                        "entropy": ent,
                        "tailMass": tail_mass,
                        "topK": top_list,
                    }
                ],
            }

        return {
            "promptTokens": prompt_toks,
            "cachedTokens": 0,
            "prefillMs": elapsed_ms,
            "numPasses": self.default_num_passes,
            "entropy": ent,
            "tailMass": tail_mass,
            "topK": top_list,
        }

    def generate_branches_stream(
        self,
        prompt_text: str,
        params: SampleParams,
        cancel_event: threading.Event,
    ) -> Generator[dict[str, Any], None, None]:
        if self.status != "ready":
            raise RuntimeError(f"Model not ready (status={self.status})")

        n = max(1, min(8, int(params.n)))
        max_tokens = max(1, min(1024, int(params.max_tokens)))
        forced_text = params.forced_first_token_text
        effective_prompt = prompt_text + forced_text if forced_text else prompt_text
        effective_max = max(1, max_tokens - 1) if forced_text else max_tokens

        t_start = time.perf_counter()
        yield {
            "type": "meta",
            "promptTokens": 0,
            "cachedTokens": 0,
            "prefillMs": 0.0,
            "n": n,
            "numPasses": self.default_num_passes,
        }

        total_tokens = 0
        step_counter = 0

        # If text-first forking was requested, emit the chosen prefix token immediately as step 0!
        if forced_text:
            first_items = [
                {
                    "branchIndex": b,
                    "tokenId": _stable_token_id(forced_text),
                    "text": forced_text,
                    "tokenStr": forced_text,
                    "logprob": 0.0,
                    "prob": 1.0,
                    "entropy": 0.0,
                    "topK": [
                        {
                            "id": _stable_token_id(forced_text),
                            "text": forced_text,
                            "logprob": 0.0,
                            "prob": 1.0,
                        }
                    ],
                    "finished": max_tokens <= 1,
                    "finishReason": "length" if max_tokens <= 1 else None,
                }
                for b in range(n)
            ]
            total_tokens += n
            step_counter += 1
            yield {"type": "step", "step": 0, "items": first_items}
            if max_tokens <= 1:
                elapsed = max(1e-6, time.perf_counter() - t_start)
                yield {
                    "type": "done",
                    "totalTokens": total_tokens,
                    "tokensPerSec": round(total_tokens / elapsed, 1),
                    "elapsedSec": round(elapsed, 2),
                    "batched": True,
                    "cancelled": cancel_event.is_set(),
                }
                return

        ev_queue: queue.Queue[tuple[str, Any]] = queue.Queue()

        def run_branch(branch_idx: int) -> None:
            branch_seed = (params.seed + branch_idx) if params.seed is not None else None
            payload = self._completion_payload(
                prompt=effective_prompt,
                max_tokens=effective_max,
                temperature=params.temperature,
                top_p=params.top_p,
                top_logprobs=params.top_logprobs,
                stop_strings=params.stop_strings,
                seed=branch_seed,
                min_p=params.min_p,
                top_k=params.top_k,
                repetition_penalty=params.repetition_penalty,
            )
            try:
                branch_text = ""
                branch_tok_count = 0
                branch_entropies: list[float] = []
                branch_cancel = threading.Event()
                for chunk in self._stream_completion_sse(payload, cancel_event):
                    if branch_cancel.is_set():
                        break
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    for tok_item in self._extract_choice_tokens(choices[0], params.top_logprobs):
                        tok_item["branchIndex"] = branch_idx
                        if params.stop_mode == "fork" and not tok_item.get("finished"):
                            pre_fork = should_pause_before_fork(
                                branch_text,
                                branch_tok_count,
                                effective_max,
                                entropy_bits=tok_item.get("entropy"),
                                top_candidates=tok_item.get("topK"),
                                entropy_history=branch_entropies,
                            )
                            if pre_fork is not None:
                                ev_queue.put(
                                    (
                                        "item",
                                        {
                                            "branchIndex": branch_idx,
                                            "tokenId": -1,
                                            "text": "",
                                            "tokenStr": "",
                                            "logprob": 0.0,
                                            "prob": 1.0,
                                            "entropy": tok_item.get("entropy", 0.0),
                                            "topK": [],
                                            "finished": True,
                                            "finishReason": pre_fork,
                                        },
                                    )
                                )
                                branch_cancel.set()
                                break
                        branch_text += tok_item.get("text") or ""
                        branch_tok_count += 1
                        if tok_item.get("entropy") is not None:
                            branch_entropies.append(float(tok_item["entropy"]))
                        if not tok_item.get("finished") and params.stop_mode != "fork":
                            pacing_reason = should_stop_pacing(
                                branch_text,
                                branch_tok_count,
                                effective_max,
                                params.stop_mode,
                                entropy_bits=tok_item.get("entropy"),
                                top_probs=[o["prob"] for o in (tok_item.get("topK") or [])],
                                prompt_text=effective_prompt,
                            )
                            if pacing_reason is not None:
                                tok_item["finished"] = True
                                tok_item["finishReason"] = pacing_reason
                                branch_cancel.set()
                        ev_queue.put(("item", tok_item))
                        if branch_cancel.is_set():
                            break
            except Exception as exc:
                ev_queue.put(("error", str(exc)))
            finally:
                ev_queue.put(("branch_done", branch_idx))

        with ThreadPoolExecutor(max_workers=n, thread_name_prefix="inky-http") as pool:
            for bi in range(n):
                pool.submit(run_branch, bi)

            active = n
            first_error: str | None = None
            while active > 0:
                kind, data = ev_queue.get()
                if kind == "item":
                    total_tokens += 1
                    yield {"type": "step", "step": step_counter, "items": [data]}
                    step_counter += 1
                elif kind == "error" and first_error is None:
                    first_error = str(data)
                    cancel_event.set()
                elif kind == "branch_done":
                    active -= 1

            if first_error is not None:
                raise RuntimeError(first_error)

        elapsed = max(1e-6, time.perf_counter() - t_start)
        yield {
            "type": "done",
            "totalTokens": total_tokens,
            "tokensPerSec": round(total_tokens / elapsed, 1),
            "elapsedSec": round(elapsed, 2),
            "batched": n > 1,
            "cancelled": cancel_event.is_set(),
        }

    def compute_horizon(
        self,
        prompt_text: str,
        k: int = 4,
        rollout_tokens: int = 9,
        num_passes: int = 1,
        include_loop_delta: bool = False,
        prepend_bos: bool = True,
        cancel_event: Any = None,
    ) -> dict[str, Any]:
        if self.status != "ready":
            raise RuntimeError(f"Model not ready (status={self.status})")
        t0 = time.perf_counter()
        k = max(1, min(8, int(k)))
        rollout_tokens = max(1, min(20, int(rollout_tokens)))

        probe = self.probe_next_tokens(prompt_text, top_k=k, loop_lens=False)
        candidates = probe["topK"][:k]

        def rollout_one(cand: dict[str, Any]) -> dict[str, Any]:
            first_str = cand["text"]
            cont = ""
            if rollout_tokens > 1:
                payload = self._completion_payload(
                    prompt=prompt_text + first_str,
                    max_tokens=rollout_tokens - 1,
                    temperature=0.0,
                    top_logprobs=1,
                )
                try:
                    resp = self._request_json("/completions", payload)
                    cont = ((resp.get("choices") or [{}])[0]).get("text") or ""
                except Exception:
                    cont = ""
            return {
                "tokenId": cand["id"],
                "tokenStr": first_str,
                "prob": cand["prob"],
                "logprob": cand["logprob"],
                "p1Prob": None,
                "loopDelta": None,
                "preview": first_str + cont,
                "continuation": cont,
                "tokenIds": [cand["id"]],
            }

        with ThreadPoolExecutor(max_workers=max(1, len(candidates))) as pool:
            items = list(pool.map(rollout_one, candidates))

        return {
            "promptTokens": probe["promptTokens"],
            "cachedTokens": 0,
            "elapsedMs": round((time.perf_counter() - t0) * 1000.0, 1),
            "numPasses": self.default_num_passes,
            "entropy": probe["entropy"],
            "klBits": None,
            "items": items,
        }

    def compute_cone(
        self,
        prompt_text: str,
        depth: int = 3,
        max_children: int = 3,
        top_p: float = 0.85,
        num_passes: int = 1,
        prepend_bos: bool = True,
        cancel_event: Any = None,
    ) -> dict[str, Any]:
        if self.status != "ready":
            raise RuntimeError(f"Model not ready (status={self.status})")
        t0 = time.perf_counter()
        depth = max(1, min(3, int(depth)))
        max_children = max(1, min(4, int(max_children)))
        expansions = 0
        max_expansions = 16

        def build_level(cur_prompt: str, cur_depth: int, parent_cum: float):
            nonlocal expansions
            probe = self.probe_next_tokens(cur_prompt, top_k=max_children, loop_lens=False)
            chosen = []
            cum = 0.0
            for opt in probe["topK"]:
                chosen.append(opt)
                cum += opt["prob"]
                if cum >= top_p:
                    break
            nodes = []
            for opt in chosen:
                cum_p = parent_cum * opt["prob"]
                node: dict[str, Any] = {
                    "tokenId": opt["id"],
                    "text": opt["text"],
                    "prob": opt["prob"],
                    "logprob": opt["logprob"],
                    "cumProb": round(cum_p, 6),
                    "entropy": None,
                    "children": [],
                }
                if cur_depth < depth and expansions < max_expansions and cum_p >= 0.02:
                    expansions += 1
                    child_ent, grandkids = build_level(
                        cur_prompt + opt["text"], cur_depth + 1, cum_p
                    )
                    node["entropy"] = child_ent
                    node["children"] = grandkids
                nodes.append(node)
            return probe["entropy"], nodes

        root_ent, children = build_level(prompt_text, 1, 1.0)
        return {
            "promptTokens": 0,
            "cachedTokens": 0,
            "elapsedMs": round((time.perf_counter() - t0) * 1000.0, 1),
            "numPasses": self.default_num_passes,
            "entropy": root_ent,
            "expansions": expansions,
            "children": children,
        }

    def compute_loop_diff(self, *args, **kwargs) -> dict[str, Any]:
        raise NotImplementedError("Loop-pass comparison is not supported by HTTP completions backends.")

    def generate_loop_race_stream(self, *args, **kwargs):
        raise NotImplementedError("Loop-pass race is not supported by HTTP completions backends.")
