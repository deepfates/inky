"""Custom MLX inference engine for Inkling-2-Mini-Base Loom.

Features:
- Native MLX execution of thinkingmachines/Inkling-2-Mini-Base (inkling2_loop)
- Prefix-shared KV + Short-Conv cache LRU store (zero-copy container cloning)
- True GPU-batched parallel branch generation with automatic sequential fallback
- Exact per-token logprobs, top-K alternatives, and Shannon entropy
- Click-any-token forced first-token branching
- Loop-pass override (1-4 passes) and Loop-Lens next-token introspection (Pass 1 -> 2 -> 3)
"""

from __future__ import annotations

import copy
import math
import threading
import time
from collections import OrderedDict
from typing import Any, Generator, Iterable

import mlx.core as mx
from mlx_lm import load as mlx_load
from mlx_lm.models.cache import (
    ArraysCache,
    CacheList,
    KVCache,
    RotatingKVCache,
    make_prompt_cache,
)

from params import (
    BackendCapabilities,
    SampleParams,
    should_pause_before_fork,
    should_stop_pacing,
)

MODEL_ID = "thinkingmachines/Inkling-2-Mini-Base"


def _clone_single_cache(c: Any) -> Any:
    """Safely clone an MLX cache object without copying underlying immutable arrays."""
    if isinstance(c, CacheList):
        return CacheList(*(_clone_single_cache(sub) for sub in c.caches))
    if isinstance(c, KVCache):
        out = KVCache()
        out.keys = c.keys
        out.values = c.values
        out.offset = c.offset
        return out
    if isinstance(c, RotatingKVCache):
        out = RotatingKVCache(max_size=c.max_size, keep=c.keep)
        out.keys = c.keys
        out.values = c.values
        out.offset = c.offset
        out._idx = c._idx
        return out
    if isinstance(c, ArraysCache):
        out = ArraysCache(len(c.cache))
        out.cache = list(c.cache)
        out.left_padding = c.left_padding
        out.lengths = c.lengths
        return out
    # Generic fallback via state round-trip
    return type(c).from_state(copy.deepcopy(c.state))


def clone_prompt_cache(cache: list[Any]) -> list[Any]:
    return [_clone_single_cache(c) for c in cache]


class PrefixCacheStore:
    """LRU store of (num_passes, token_ids_tuple) -> prompt_cache with entry + byte budgets."""

    def __init__(self, max_entries: int = 24, max_bytes: int = 2 * 1024**3):
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self._store: OrderedDict[tuple[int, tuple[int, ...]], list[Any]] = OrderedDict()
        self._last_logprobs: dict[tuple[int, tuple[int, ...]], mx.array] = {}

    def clear(self) -> None:
        self._store.clear()
        self._last_logprobs.clear()
        mx.clear_cache()

    def __len__(self) -> int:
        return len(self._store)

    def total_bytes(self) -> int:
        total = 0
        for cache in self._store.values():
            for c in cache:
                try:
                    total += c.nbytes
                except Exception:
                    pass
        return total

    def get_longest_prefix(
        self, num_passes: int, token_ids: list[int]
    ) -> tuple[int, list[Any] | None]:
        """Find the longest cached exact prefix <= len(token_ids)."""
        n = len(token_ids)
        if n == 0:
            return 0, None

        # Fast exact check first
        exact_key = (num_passes, tuple(token_ids))
        if exact_key in self._store:
            self._store.move_to_end(exact_key)
            return n, clone_prompt_cache(self._store[exact_key])

        best_len = 0
        best_key = None
        for key in self._store.keys():
            kp, ktoks = key
            if kp != num_passes:
                continue
            klen = len(ktoks)
            if klen <= best_len or klen > n:
                continue
            if tuple(token_ids[:klen]) == ktoks:
                best_len = klen
                best_key = key

        if best_key is not None:
            self._store.move_to_end(best_key)
            return best_len, clone_prompt_cache(self._store[best_key])
        return 0, None

    def get_exact_with_logprobs(
        self, num_passes: int, token_ids: list[int]
    ) -> tuple[list[Any], mx.array] | None:
        """Return (cloned_cache, last_logprobs) if the exact prompt is already cached."""
        if not token_ids:
            return None
        key = (num_passes, tuple(token_ids))
        if key in self._store and key in self._last_logprobs:
            self._store.move_to_end(key)
            return clone_prompt_cache(self._store[key]), self._last_logprobs[key]
        return None

    def put(
        self,
        num_passes: int,
        token_ids: list[int],
        cache: list[Any],
        last_logprobs: mx.array | None = None,
    ) -> None:
        if not token_ids:
            return
        key = (num_passes, tuple(token_ids))
        self._store[key] = clone_prompt_cache(cache)
        if last_logprobs is not None:
            self._last_logprobs[key] = last_logprobs
        else:
            self._last_logprobs.pop(key, None)
        self._store.move_to_end(key)
        while len(self._store) > self.max_entries:
            evicted_key, _ = self._store.popitem(last=False)
            self._last_logprobs.pop(evicted_key, None)
        while len(self._store) > 1 and self.total_bytes() > self.max_bytes:
            evicted_key, _ = self._store.popitem(last=False)
            self._last_logprobs.pop(evicted_key, None)


def _apply_repetition_penalty(
    logits: mx.array, history_ids: list[int], penalty: float
) -> mx.array:
    if penalty == 1.0 or not history_ids:
        return logits
    # Apply to last 128 tokens for speed and locality
    recent = list(set(history_ids[-128:]))
    idx = mx.array(recent, dtype=mx.int32)
    selected = logits[idx]
    adjusted = mx.where(selected < 0, selected * penalty, selected / penalty)
    # Scatter update via mask or index assignment
    out = mx.array(logits)
    out[idx] = adjusted
    return out


def _sample_one(
    logprobs_1d: mx.array,
    temperature: float,
    top_p: float,
    min_p: float,
    top_k: int,
) -> int:
    """Sample a single token id from 1D logprobs vector."""
    if temperature <= 1e-5:
        return int(mx.argmax(logprobs_1d).item())

    scaled = logprobs_1d / temperature
    scaled = scaled - mx.logsumexp(scaled)
    probs = mx.exp(scaled)

    # Min-P filter
    if min_p > 0.0:
        max_p = mx.max(probs)
        threshold = max_p * min_p
        scaled = mx.where(probs >= threshold, scaled, mx.array(-1e9, dtype=scaled.dtype))

    # Top-K filter
    if top_k > 0 and top_k < scaled.shape[0]:
        top_vals = mx.topk(scaled, top_k)
        kth = mx.min(top_vals)
        scaled = mx.where(scaled >= kth, scaled, mx.array(-1e9, dtype=scaled.dtype))

    # Top-P (nucleus) filter
    if 0.0 < top_p < 1.0:
        sorted_indices = mx.argsort(-scaled)
        sorted_probs = mx.exp(scaled[sorted_indices] - mx.logsumexp(scaled))
        cum_probs = mx.cumsum(sorted_probs)
        # Keep tokens up to and including the first one crossing top_p
        keep_mask = (cum_probs - sorted_probs) < top_p
        # Always keep top-1
        keep_count = int(mx.sum(keep_mask).item())
        keep_count = max(1, keep_count)
        kept_indices = sorted_indices[:keep_count]
        kept_logits = scaled[kept_indices]
        picked_pos = int(mx.random.categorical(kept_logits).item())
        return int(kept_indices[picked_pos].item())

    return int(mx.random.categorical(scaled).item())


def _extract_token_stats(
    logprobs_1d: mx.array,
    chosen_id: int,
    top_k: int,
    decode_fn,
) -> dict[str, Any]:
    """Compute chosen token logprob/prob, Shannon entropy (bits), and top-K alternatives."""
    # Entropy in bits: H = -sum(p * log2(p))
    probs = mx.exp(logprobs_1d)
    # Clamp to avoid 0 * -inf
    entropy_nats = -mx.sum(mx.where(probs > 1e-12, probs * logprobs_1d, 0.0))
    entropy_bits = float(entropy_nats.item()) / math.log(2.0)

    chosen_lp = float(logprobs_1d[chosen_id].item())
    chosen_p = math.exp(chosen_lp)

    k = max(1, min(top_k, int(logprobs_1d.shape[0])))
    # argpartition for fast top-k on 200k vocab
    part_idx = mx.argpartition(-logprobs_1d, kth=k - 1)[:k]
    part_vals = logprobs_1d[part_idx]
    order = mx.argsort(-part_vals)
    top_ids = part_idx[order].tolist()
    top_lps = part_vals[order].tolist()

    top_list = []
    for tid, tlp in zip(top_ids, top_lps):
        top_list.append(
            {
                "id": int(tid),
                "text": decode_fn(int(tid)),
                "logprob": round(float(tlp), 5),
                "prob": round(math.exp(float(tlp)), 6),
            }
        )

    return {
        "logprob": round(chosen_lp, 5),
        "prob": round(chosen_p, 6),
        "entropy": round(entropy_bits, 4),
        "top_k": top_list,
    }


class RawStreamDetokenizer:
    """Lossless streaming detokenizer for base-model looming (never strips leading spaces)."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.tokens: list[int] = []
        self.emitted: str = ""
        self.last_segment: str = ""

    def add_token(self, token_id: int) -> None:
        self.tokens.append(token_id)
        decoded = self.tokenizer.decode(self.tokens)
        if decoded.endswith("\ufffd"):
            # Wait for remaining UTF-8 bytes of a multi-byte character
            self.last_segment = ""
            return
        if decoded.startswith(self.emitted):
            self.last_segment = decoded[len(self.emitted) :]
            self.emitted = decoded
        else:
            # Rare fallback if prefix changed
            self.last_segment = decoded[len(self.emitted) :]
            self.emitted = decoded


class InklingLoomEngine:
    backend_name = "mlx"

    def __init__(self, model_id: str = MODEL_ID):
        self.model_id = model_id
        self.model = None
        self.tokenizer = None
        self.bos_token_id: int | None = None
        self.status = "idle"  # idle | loading | ready | error
        self.error: str | None = None
        self.load_seconds: float | None = None
        self.default_num_passes: int = 3
        self.has_loop_control: bool = True
        self.sliding_window_size: int | None = None
        self.supports_batch: bool | None = None
        self.prefix_cache = PrefixCacheStore(max_entries=24)
        self._gpu_lock = threading.Lock()
        self._token_decode_cache: dict[int, str] = {}

    @property
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            logprobs=True,
            loopControl=self.has_loop_control,
            forcedFirstToken=True,
            prefixCache=True,
        )

    def load_model(self) -> None:
        if self.status in ("loading", "ready"):
            return
        self.status = "loading"
        self.error = None
        t0 = time.perf_counter()
        try:
            model, tokenizer = mlx_load(self.model_id)
            self.model = model
            self.tokenizer = tokenizer
            bos = getattr(tokenizer, "bos_token_id", None)
            if bos is None:
                try:
                    cand = tokenizer.convert_tokens_to_ids("<|begin_of_text|>")
                    if isinstance(cand, int) and cand >= 0:
                        bos = cand
                except Exception:
                    pass
            self.bos_token_id = int(bos) if bos is not None else None
            text_args = getattr(model.args, "text", model.args)
            loop_cfg = getattr(text_args, "loop_config", None)
            if loop_cfg and "num_passes" in loop_cfg:
                self.default_num_passes = int(loop_cfg["num_passes"])
                self.has_loop_control = True
            else:
                self.default_num_passes = 1
                self.has_loop_control = False
            sw = getattr(text_args, "sliding_window_size", None)
            if sw is None:
                sw = getattr(text_args, "sliding_window", None)
            try:
                self.sliding_window_size = int(sw) if sw is not None and int(sw) > 0 else None
            except (TypeError, ValueError):
                self.sliding_window_size = None
            self.load_seconds = round(time.perf_counter() - t0, 2)
            self.status = "ready"
        except Exception as exc:
            self.error = str(exc)
            self.status = "error"
            raise

    def get_status(self) -> dict[str, Any]:
        active_gb = 0.0
        peak_gb = 0.0
        try:
            active_gb = round(mx.get_active_memory() / (1024**3), 2)
            peak_gb = round(mx.get_peak_memory() / (1024**3), 2)
        except Exception:
            pass
        return {
            "status": self.status,
            "error": self.error,
            "modelId": self.model_id,
            "backend": self.backend_name,
            "loadSeconds": self.load_seconds,
            "defaultNumPasses": self.default_num_passes,
            "slidingWindowSize": self.sliding_window_size,
            "bosTokenId": self.bos_token_id,
            "eosTokenId": getattr(self.tokenizer, "eos_token_id", None) if self.tokenizer else None,
            "activeMemoryGb": active_gb,
            "peakMemoryGb": peak_gb,
            "prefixCacheEntries": len(self.prefix_cache),
            "prefixCacheMb": round(self.prefix_cache.total_bytes() / (1024**2), 1),
            "batchedDecode": self.supports_batch,
            "capabilities": self.capabilities.to_dict(),
        }

    def decode_single_token(self, token_id: int) -> str:
        cached = self._token_decode_cache.get(token_id)
        if cached is not None:
            return cached
        try:
            text = self.tokenizer.decode([token_id])
        except Exception:
            text = f"<{token_id}>"
        if len(self._token_decode_cache) < 65536:
            self._token_decode_cache[token_id] = text
        return text

    def _new_stream_detokenizer(self):
        return RawStreamDetokenizer(self.tokenizer)

    def encode_prompt(self, text: str, prepend_bos: bool = True) -> list[int]:
        assert self.tokenizer is not None
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        bos = self.bos_token_id
        if prepend_bos and bos is not None:
            if not ids or ids[0] != bos:
                ids = [int(bos)] + ids
        if not ids:
            if bos is not None:
                ids = [int(bos)]
            else:
                ids = self.tokenizer.encode("\n", add_special_tokens=False)
        return [int(x) for x in ids]

    def tokenize_text(self, text: str, prepend_bos: bool = False) -> list[dict[str, Any]]:
        ids = self.encode_prompt(text, prepend_bos=prepend_bos)
        return [{"id": tid, "text": self.decode_single_token(tid)} for tid in ids]

    def _set_num_passes(self, num_passes: int) -> int:
        text_args = getattr(self.model.args, "text", self.model.args)
        loop_cfg = getattr(text_args, "loop_config", None)
        if loop_cfg is None:
            return self.default_num_passes
        prev = int(loop_cfg["num_passes"])
        loop_cfg["num_passes"] = max(1, min(6, int(num_passes)))
        return prev

    def _prefill_to_cache(
        self,
        token_ids: list[int],
        num_passes: int,
        prefill_step_size: int = 1024,
        store_cache: bool = True,
        cancel_event: threading.Event | None = None,
    ) -> tuple[list[Any], int, float]:
        """Prefill `token_ids` into a cache (reusing longest cached prefix).

        Returns (cache_after_all_token_ids, cached_prefix_len, prefill_ms).
        """
        t0 = time.perf_counter()
        cached_len, cache = self.prefix_cache.get_longest_prefix(num_passes, token_ids)
        if cache is None:
            cache = make_prompt_cache(self.model)
            cached_len = 0

        remaining = token_ids[cached_len:]
        pos = 0
        while pos < len(remaining):
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Request cancelled during prefill")
            chunk = remaining[pos : pos + prefill_step_size]
            x = mx.array(chunk, dtype=mx.int32)[None]
            self.model(x, cache=cache)
            mx.eval([c.state for c in cache])
            pos += len(chunk)

        if remaining and store_cache:
            self.prefix_cache.put(num_passes, token_ids, cache)

        prefill_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return cache, cached_len, prefill_ms

    def _eval_last_token_logits(
        self,
        prompt_ids: list[int],
        num_passes: int,
        cancel_event: threading.Event | None = None,
    ) -> tuple[mx.array, list[Any], int, float]:
        """Prefill prompt_ids[:-1] (without double-caching), then evaluate prompt_ids[-1] & cache full prompt."""
        t0 = time.perf_counter()
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Request cancelled")

        exact = self.prefix_cache.get_exact_with_logprobs(num_passes, prompt_ids)
        if exact is not None:
            cache, logprobs = exact
            prefill_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            return logprobs, cache, len(prompt_ids), prefill_ms

        if len(prompt_ids) > 1:
            prefix = prompt_ids[:-1]
            cache, cached_len, _ = self._prefill_to_cache(
                prefix,
                num_passes,
                store_cache=False,
                cancel_event=cancel_event,
            )
        else:
            cache = make_prompt_cache(self.model)
            cached_len = 0

        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Request cancelled before final token")

        last_tok = mx.array([[prompt_ids[-1]]], dtype=mx.int32)
        logits = self.model(last_tok, cache=cache)[:, -1, :].squeeze(0)
        logprobs = logits - mx.logsumexp(logits)
        mx.eval(logprobs, [c.state for c in cache])
        self.prefix_cache.put(num_passes, prompt_ids, cache, last_logprobs=logprobs)
        prefill_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return logprobs, cache, cached_len, prefill_ms

    def probe_next_tokens(
        self,
        prompt_text: str,
        top_k: int = 12,
        loop_lens: bool = False,
        num_passes: int = 3,
        prepend_bos: bool = True,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Return exact next-token probability distribution (and optional Loop-Lens Pass 1/2/3 comparison)."""
        if self.status != "ready":
            raise RuntimeError(f"Model not ready (status={self.status})")

        with self._gpu_lock:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Request cancelled")
            prompt_ids = self.encode_prompt(prompt_text, prepend_bos=prepend_bos)
            prev_passes = self.default_num_passes
            try:
                if not loop_lens:
                    prev_passes = self._set_num_passes(num_passes)
                    logprobs, _, cached_len, prefill_ms = self._eval_last_token_logits(
                        prompt_ids, num_passes, cancel_event=cancel_event
                    )
                    top_id = int(mx.argmax(logprobs).item())
                    stats = _extract_token_stats(
                        logprobs, top_id, top_k, self.decode_single_token
                    )
                    tail_mass = round(
                        max(0.0, 1.0 - sum(float(o["prob"]) for o in stats["top_k"])), 5
                    )
                    return {
                        "promptTokens": len(prompt_ids),
                        "cachedTokens": cached_len,
                        "prefillMs": prefill_ms,
                        "numPasses": num_passes,
                        "entropy": stats["entropy"],
                        "tailMass": tail_mass,
                        "topK": stats["top_k"],
                    }

                # Loop-Lens: inspect Pass 1, Pass 2, Pass 3 and attach exact full-vocab
                # p1Logprob, p2Logprob, p3Logprob to every candidate across all 3 passes
                # so BOTH positive and negative Loop Strength EQ are exact with zero synthetic floors!
                passes_out = []
                lps_by_pass: dict[int, mx.array] = {}
                t_all = time.perf_counter()
                for p in (1, 2, 3):
                    if cancel_event is not None and cancel_event.is_set():
                        raise InterruptedError("Request cancelled")
                    self._set_num_passes(p)
                    logprobs, _, cached_len, prefill_ms = self._eval_last_token_logits(
                        prompt_ids, p, cancel_event=cancel_event
                    )
                    lps_by_pass[p] = logprobs
                    top_id = int(mx.argmax(logprobs).item())
                    stats = _extract_token_stats(
                        logprobs, top_id, top_k, self.decode_single_token
                    )
                    top_list = stats["top_k"]
                    tail_mass = round(
                        max(0.0, 1.0 - sum(float(o["prob"]) for o in top_list)), 5
                    )
                    passes_out.append(
                        {
                            "numPasses": p,
                            "prefillMs": prefill_ms,
                            "entropy": stats["entropy"],
                            "tailMass": tail_mass,
                            "topK": top_list,
                        }
                    )

                for pass_entry in passes_out:
                    top_list = pass_entry["topK"]
                    if not top_list:
                        continue
                    id_arr = mx.array([o["id"] for o in top_list], dtype=mx.int32)
                    p1_vals = lps_by_pass[1][id_arr].tolist()
                    p2_vals = lps_by_pass[2][id_arr].tolist()
                    p3_vals = lps_by_pass[3][id_arr].tolist()
                    for o, v1, v2, v3 in zip(top_list, p1_vals, p2_vals, p3_vals):
                        o["p1Logprob"] = round(float(v1), 5)
                        o["p2Logprob"] = round(float(v2), 5)
                        o["p3Logprob"] = round(float(v3), 5)

                return {
                    "promptTokens": len(prompt_ids),
                    "totalMs": round((time.perf_counter() - t_all) * 1000.0, 1),
                    "passes": passes_out,
                }
            finally:
                self._set_num_passes(prev_passes)

    def _try_merge_caches(self, caches: list[list[Any]]) -> list[Any] | None:
        if len(caches) == 1:
            return caches[0]
        try:
            merged = [
                type(caches[0][layer_i]).merge([c[layer_i] for c in caches])
                for layer_i in range(len(caches[0]))
            ]
            return merged
        except Exception:
            return None

    def generate_branches_stream(
        self,
        prompt_text: str,
        params: SampleParams,
        cancel_event: threading.Event,
    ) -> Generator[dict[str, Any], None, None]:
        """Stream N parallel sibling continuations from `prompt_text`.

        Yields dicts with keys:
        - {"type": "meta", ...}
        - {"type": "step", "items": [{branchIndex, tokenId, text, logprob, prob, entropy, topK, finished, finishReason}, ...]}
        - {"type": "done", ...}
        """
        if self.status != "ready":
            raise RuntimeError(f"Model not ready (status={self.status})")

        n = max(1, min(8, int(params.n)))
        max_tokens = max(1, min(1024, int(params.max_tokens)))
        num_passes = max(1, min(6, int(params.num_passes)))

        with self._gpu_lock:
            prev_passes = self._set_num_passes(num_passes)
            try:
                if params.seed is not None:
                    mx.random.seed(int(params.seed))

                prompt_ids = self.encode_prompt(prompt_text, prepend_bos=params.prepend_bos)
                # Evaluate prompt to get initial next-token logprobs & parent cache
                init_logprobs, parent_cache, cached_len, prefill_ms = (
                    self._eval_last_token_logits(prompt_ids, num_passes)
                )

                # Optional Loop-Contrastive Steering (alpha != 0): logits_p + alpha * (logits_p - logits_1)
                use_contrastive = abs(params.loop_alpha) > 1e-4 and num_passes != 1
                parent_cache_p1 = None
                if use_contrastive:
                    self._set_num_passes(1)
                    init_lp_p1, parent_cache_p1, _, _ = self._eval_last_token_logits(prompt_ids, 1)
                    self._set_num_passes(num_passes)
                    steered = init_logprobs + params.loop_alpha * (init_logprobs - init_lp_p1)
                    init_logprobs = steered - mx.logsumexp(steered)
                    mx.eval(init_logprobs)

                yield {
                    "type": "meta",
                    "promptTokens": len(prompt_ids),
                    "cachedTokens": cached_len,
                    "prefillMs": prefill_ms,
                    "n": n,
                    "numPasses": num_passes,
                }

                eos_id = getattr(self.tokenizer, "eos_token_id", None)
                stop_strings = [s for s in params.stop_strings if s]

                # Per-branch tracking
                branch_tokens: list[list[int]] = [[] for _ in range(n)]
                branch_texts: list[str] = ["" for _ in range(n)]
                branch_entropies: list[list[float]] = [[] for _ in range(n)]
                branch_detoks = [self._new_stream_detokenizer() for _ in range(n)]
                branch_done: list[bool] = [False] * n
                branch_finish_reason: list[str | None] = [None] * n

                t_gen_start = time.perf_counter()
                total_generated_tokens = 0

                # Step 0: Sample first token for each branch directly from init_logprobs!
                # (Or use forced_first_token_id when doing click-any-token surgery!)
                first_step_items = []
                current_ids: list[int] = []
                for b in range(n):
                    lp_b = init_logprobs
                    if params.repetition_penalty != 1.0:
                        lp_b = _apply_repetition_penalty(
                            lp_b, prompt_ids, params.repetition_penalty
                        )
                        lp_b = lp_b - mx.logsumexp(lp_b)

                    if params.forced_first_token_id is not None:
                        tok_id = int(params.forced_first_token_id)
                    else:
                        tok_id = _sample_one(
                            lp_b,
                            params.temperature,
                            params.top_p,
                            params.min_p,
                            params.top_k,
                        )

                    stats = _extract_token_stats(
                        init_logprobs, tok_id, params.top_logprobs, self.decode_single_token
                    )
                    branch_detoks[b].add_token(tok_id)
                    seg = branch_detoks[b].last_segment
                    branch_tokens[b].append(tok_id)
                    branch_texts[b] += seg
                    branch_entropies[b].append(float(stats["entropy"]))
                    current_ids.append(tok_id)
                    total_generated_tokens += 1

                    if eos_id is not None and tok_id == eos_id:
                        branch_done[b] = True
                        branch_finish_reason[b] = "eos"
                    elif stop_strings and any(s in branch_texts[b] for s in stop_strings):
                        branch_done[b] = True
                        branch_finish_reason[b] = "stop"

                    first_step_items.append(
                        {
                            "branchIndex": b,
                            "tokenId": tok_id,
                            "text": seg,
                            "tokenStr": self.decode_single_token(tok_id),
                            "logprob": stats["logprob"],
                            "prob": stats["prob"],
                            "entropy": stats["entropy"],
                            "topK": stats["top_k"],
                            "finished": branch_done[b],
                            "finishReason": branch_finish_reason[b],
                        }
                    )

                yield {"type": "step", "step": 0, "items": first_step_items}

                if max_tokens <= 1 or all(branch_done) or cancel_event.is_set():
                    elapsed = max(1e-6, time.perf_counter() - t_gen_start)
                    yield {
                        "type": "done",
                        "totalTokens": total_generated_tokens,
                        "tokensPerSec": round(total_generated_tokens / elapsed, 1),
                        "elapsedSec": round(elapsed, 2),
                        "batched": False,
                        "cancelled": cancel_event.is_set(),
                    }
                    return

                # Prepare caches for steps 1 .. max_tokens - 1
                branch_caches = [clone_prompt_cache(parent_cache) for _ in range(n)]
                branch_caches_p1 = (
                    [clone_prompt_cache(parent_cache_p1) for _ in range(n)]
                    if use_contrastive and parent_cache_p1 is not None
                    else None
                )
                batched_cache = None
                batched_cache_p1 = None
                use_batch = False
                # Snapshot any batched branch cache the exact step it finishes early,
                # before subsequent steps advance its slot with dummy tokens.
                finished_batch_caches: dict[int, tuple[list[int], list[Any]]] = {}
                last_batched_step = 0

                if n > 1 and self.supports_batch is not False:
                    batched_cache = self._try_merge_caches(branch_caches)
                    if batched_cache is not None:
                        use_batch = True
                        if branch_caches_p1 is not None:
                            batched_cache_p1 = self._try_merge_caches(branch_caches_p1)
                            if batched_cache_p1 is None:
                                use_batch = False
                                batched_cache = None

                # Helper to run one forward step across all N branches (batched or sequential fallback)
                def forward_all(tok_ids: list[int]) -> list[mx.array]:
                    nonlocal use_batch, batched_cache, batched_cache_p1, branch_caches, branch_caches_p1
                    if use_batch and batched_cache is not None:
                        try:
                            x = mx.array(tok_ids, dtype=mx.int32)[:, None]
                            self._set_num_passes(num_passes)
                            logits = self.model(x, cache=batched_cache)[:, -1, :]
                            lps = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
                            if use_contrastive and batched_cache_p1 is not None:
                                self._set_num_passes(1)
                                logits1 = self.model(x, cache=batched_cache_p1)[:, -1, :]
                                lps1 = logits1 - mx.logsumexp(logits1, axis=-1, keepdims=True)
                                self._set_num_passes(num_passes)
                                steered = lps + params.loop_alpha * (lps - lps1)
                                lps = steered - mx.logsumexp(steered, axis=-1, keepdims=True)
                            mx.eval(lps)
                            self.supports_batch = True
                            return [lps[i] for i in range(n)]
                        except Exception:
                            # Seamless fallback to sequential per-branch caches if custom kernel doesn't support B > 1
                            self.supports_batch = False
                            use_batch = False
                            batched_cache = None
                            batched_cache_p1 = None
                            branch_caches = [clone_prompt_cache(parent_cache) for _ in range(n)]
                            for bi in range(n):
                                # Replay only the tokens actually consumed before this step for branch bi
                                replay_ids = branch_tokens[bi][:-1]
                                if replay_ids:
                                    rx = mx.array(replay_ids, dtype=mx.int32)[None]
                                    self.model(rx, cache=branch_caches[bi])
                                    mx.eval([c.state for c in branch_caches[bi]])

                    out_lps: list[mx.array] = []
                    for bi in range(n):
                        if branch_done[bi]:
                            out_lps.append(mx.zeros((1,), dtype=mx.float32))
                            continue
                        x = mx.array([[tok_ids[bi]]], dtype=mx.int32)
                        self._set_num_passes(num_passes)
                        logits = self.model(x, cache=branch_caches[bi])[:, -1, :].squeeze(0)
                        lp = logits - mx.logsumexp(logits)
                        if use_contrastive and branch_caches_p1 is not None:
                            self._set_num_passes(1)
                            logits1 = self.model(x, cache=branch_caches_p1[bi])[:, -1, :].squeeze(0)
                            lp1 = logits1 - mx.logsumexp(logits1)
                            self._set_num_passes(num_passes)
                            steered = lp + params.loop_alpha * (lp - lp1)
                            lp = steered - mx.logsumexp(steered)
                        mx.eval(lp)
                        out_lps.append(lp)
                    return out_lps

                # Main decode loop
                for step in range(1, max_tokens):
                    if cancel_event.is_set() or all(branch_done):
                        break

                    step_lps = forward_all(current_ids)
                    if use_batch and batched_cache is not None:
                        last_batched_step = step
                    step_items = []
                    next_ids = list(current_ids)

                    for b in range(n):
                        if branch_done[b]:
                            continue

                        raw_lp = step_lps[b]
                        lp_b = raw_lp
                        if params.repetition_penalty != 1.0:
                            lp_b = _apply_repetition_penalty(
                                lp_b,
                                prompt_ids + branch_tokens[b],
                                params.repetition_penalty,
                            )
                            lp_b = lp_b - mx.logsumexp(lp_b)

                        tok_id = _sample_one(
                            lp_b,
                            params.temperature,
                            params.top_p,
                            params.min_p,
                            params.top_k,
                        )
                        stats = _extract_token_stats(
                            raw_lp, tok_id, params.top_logprobs, self.decode_single_token
                        )

                        # Pre-commit Fork check: stop BEFORE emitting the crossroads token
                        # so the cursor lands directly in front of the multi-way choice.
                        if params.stop_mode == "fork":
                            pre_fork = should_pause_before_fork(
                                branch_texts[b],
                                len(branch_tokens[b]),
                                max_tokens,
                                entropy_bits=stats["entropy"],
                                top_candidates=stats["top_k"],
                                entropy_history=branch_entropies[b],
                            )
                            if pre_fork is not None:
                                branch_done[b] = True
                                branch_finish_reason[b] = pre_fork
                                if (
                                    use_batch
                                    and batched_cache is not None
                                    and b not in finished_batch_caches
                                ):
                                    try:
                                        snap = [c.extract(b) for c in batched_cache]
                                        mx.eval([c.state for c in snap])
                                        finished_batch_caches[b] = (
                                            prompt_ids + list(branch_tokens[b]),
                                            snap,
                                        )
                                    except Exception:
                                        pass
                                step_items.append(
                                    {
                                        "branchIndex": b,
                                        "tokenId": -1,
                                        "text": "",
                                        "tokenStr": "",
                                        "logprob": 0.0,
                                        "prob": 1.0,
                                        "entropy": stats["entropy"],
                                        "topK": [],
                                        "finished": True,
                                        "finishReason": pre_fork,
                                    }
                                )
                                continue

                        branch_detoks[b].add_token(tok_id)
                        seg = branch_detoks[b].last_segment
                        branch_tokens[b].append(tok_id)
                        branch_texts[b] += seg
                        branch_entropies[b].append(float(stats["entropy"]))
                        next_ids[b] = tok_id
                        total_generated_tokens += 1

                        if eos_id is not None and tok_id == eos_id:
                            branch_done[b] = True
                            branch_finish_reason[b] = "eos"
                        elif stop_strings and any(s in branch_texts[b] for s in stop_strings):
                            branch_done[b] = True
                            branch_finish_reason[b] = "stop"
                        else:
                            pacing_reason = (
                                None
                                if params.stop_mode == "fork"
                                else should_stop_pacing(
                                    branch_texts[b],
                                    len(branch_tokens[b]),
                                    max_tokens,
                                    params.stop_mode,
                                    entropy_bits=stats["entropy"],
                                    top_probs=[o["prob"] for o in stats["top_k"]],
                                    prompt_text=prompt_text,
                                )
                            )
                            if pacing_reason is not None:
                                branch_done[b] = True
                                branch_finish_reason[b] = pacing_reason
                            elif step == max_tokens - 1:
                                branch_done[b] = True
                                branch_finish_reason[b] = "length"

                        # Snapshot this branch's exact batched cache right when it stops early,
                        # while batched_cache still covers exactly prompt_ids + branch_tokens[b][:-1].
                        if (
                            branch_done[b]
                            and use_batch
                            and batched_cache is not None
                            and step < max_tokens - 1
                            and not all(branch_done)
                        ):
                            try:
                                snap = [c.extract(b) for c in batched_cache]
                                mx.eval([c.state for c in snap])
                                finished_batch_caches[b] = (
                                    prompt_ids + branch_tokens[b][:-1],
                                    snap,
                                )
                            except Exception:
                                pass

                        step_items.append(
                            {
                                "branchIndex": b,
                                "tokenId": tok_id,
                                "text": seg,
                                "tokenStr": self.decode_single_token(tok_id),
                                "logprob": stats["logprob"],
                                "prob": stats["prob"],
                                "entropy": stats["entropy"],
                                "topK": stats["top_k"],
                                "finished": branch_done[b],
                                "finishReason": branch_finish_reason[b],
                            }
                        )

                    current_ids = next_ids
                    if step_items:
                        yield {"type": "step", "step": step, "items": step_items}

                    if step % 64 == 0:
                        mx.clear_cache()

                # Finalize detokenizers and persist branch prefix caches for instant next-hop sprouting!
                if not cancel_event.is_set():
                    try:
                        if use_batch and batched_cache is not None:
                            for b in range(n):
                                if b in finished_batch_caches:
                                    covered, snap = finished_batch_caches[b]
                                    self.prefix_cache.put(num_passes, covered, snap)
                                elif len(branch_tokens[b]) - 1 == last_batched_step:
                                    extracted = [c.extract(b) for c in batched_cache]
                                    mx.eval([c.state for c in extracted])
                                    covered = prompt_ids + branch_tokens[b][:-1]
                                    self.prefix_cache.put(num_passes, covered, extracted)
                                # Else: branch finished at step 0 (already cached as parent_cache)
                                # or its snapshot failed; never store a mismatched stepped slot.
                        else:
                            for b in range(n):
                                mx.eval([c.state for c in branch_caches[b]])
                                covered = prompt_ids + branch_tokens[b][:-1]
                                self.prefix_cache.put(num_passes, covered, branch_caches[b])
                    except Exception:
                        pass

                elapsed = max(1e-6, time.perf_counter() - t_gen_start)
                yield {
                    "type": "done",
                    "totalTokens": total_generated_tokens,
                    "tokensPerSec": round(total_generated_tokens / elapsed, 1),
                    "elapsedSec": round(elapsed, 2),
                    "batched": use_batch,
                    "cancelled": cancel_event.is_set(),
                }
            finally:
                self._set_num_passes(prev_passes)
                mx.clear_cache()

    def compute_horizon(
        self,
        prompt_text: str,
        k: int = 4,
        rollout_tokens: int = 9,
        num_passes: int = 3,
        include_loop_delta: bool = True,
        prepend_bos: bool = True,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Fast Multi-PV lookahead: take top-K next tokens and greedily roll each out in one GPU batch."""
        if self.status != "ready":
            raise RuntimeError(f"Model not ready (status={self.status})")

        k = max(1, min(8, int(k)))
        rollout_tokens = max(1, min(20, int(rollout_tokens)))
        num_passes = max(1, min(6, int(num_passes)))

        with self._gpu_lock:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Request cancelled")
            prev_passes = self._set_num_passes(num_passes)
            t0 = time.perf_counter()
            try:
                prompt_ids = self.encode_prompt(prompt_text, prepend_bos=prepend_bos)
                lp_main, parent_cache, cached_len, _ = self._eval_last_token_logits(
                    prompt_ids, num_passes, cancel_event=cancel_event
                )

                # Optional Pass-1 comparison for loop delta & KL divergence
                lp_p1 = None
                kl_bits = None
                if include_loop_delta and num_passes != 1:
                    if cancel_event is not None and cancel_event.is_set():
                        raise InterruptedError("Request cancelled")
                    self._set_num_passes(1)
                    lp_p1, _, _, _ = self._eval_last_token_logits(
                        prompt_ids, 1, cancel_event=cancel_event
                    )
                    probs_main = mx.exp(lp_main)
                    kl_nats = mx.sum(
                        mx.where(probs_main > 1e-12, probs_main * (lp_main - lp_p1), 0.0)
                    )
                    kl_bits = round(max(0.0, float(kl_nats.item()) / math.log(2.0)), 3)
                    self._set_num_passes(num_passes)

                # Extract top-K initial tokens + entropy
                top_id = int(mx.argmax(lp_main).item())
                stats = _extract_token_stats(lp_main, top_id, k, self.decode_single_token)
                candidates = stats["top_k"]

                # Batch-roll out each top-K candidate greedily
                detoks = [self._new_stream_detokenizer() for _ in candidates]
                cand_token_ids = [[c["id"]] for c in candidates]
                for i, c in enumerate(candidates):
                    detoks[i].add_token(c["id"])

                if rollout_tokens > 1 and len(candidates) > 0:
                    eos_id = getattr(self.tokenizer, "eos_token_id", None)
                    clones = [clone_prompt_cache(parent_cache) for _ in candidates]
                    batched = self._try_merge_caches(clones) if len(candidates) > 1 else clones[0]
                    cur_ids = [c["id"] for c in candidates]
                    done_flags = [eos_id is not None and cid == eos_id for cid in cur_ids]

                    for _ in range(rollout_tokens - 1):
                        if cancel_event is not None and cancel_event.is_set():
                            raise InterruptedError("Request cancelled")
                        if all(done_flags):
                            break
                        if batched is not None and len(candidates) > 1:
                            x = mx.array(cur_ids, dtype=mx.int32)[:, None]
                            logits = self.model(x, cache=batched)[:, -1, :]
                            next_toks = mx.argmax(logits, axis=-1).tolist()
                        else:
                            next_toks = []
                            for bi, cid in enumerate(cur_ids):
                                if done_flags[bi]:
                                    next_toks.append(cid)
                                    continue
                                x = mx.array([[cid]], dtype=mx.int32)
                                logits = self.model(x, cache=clones[bi])[:, -1, :].squeeze(0)
                                next_toks.append(int(mx.argmax(logits).item()))

                        for bi, ntid in enumerate(next_toks):
                            if done_flags[bi]:
                                continue
                            if eos_id is not None and ntid == eos_id:
                                done_flags[bi] = True
                                continue
                            cand_token_ids[bi].append(int(ntid))
                            detoks[bi].add_token(int(ntid))
                            cur_ids[bi] = int(ntid)

                items = []
                for i, c in enumerate(candidates):
                    loop_delta = None
                    p1_prob = None
                    if lp_p1 is not None:
                        p1_prob = round(math.exp(float(lp_p1[c["id"]].item())), 6)
                        loop_delta = round(c["prob"] - p1_prob, 5)
                    full_preview = detoks[i].emitted
                    first_str = c["text"]
                    rest = full_preview[len(first_str):] if full_preview.startswith(first_str) else full_preview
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

                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                return {
                    "promptTokens": len(prompt_ids),
                    "cachedTokens": cached_len,
                    "elapsedMs": elapsed_ms,
                    "numPasses": num_passes,
                    "entropy": stats["entropy"],
                    "klBits": kl_bits,
                    "items": items,
                }
            finally:
                self._set_num_passes(prev_passes)
                mx.clear_cache()

    def compute_loop_diff(
        self,
        prefix_text: str,
        target_token_ids: list[int],
        prepend_bos: bool = True,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Compute exact per-token D_KL(P3 || P1) and Pass-1 vs Pass-3 probabilities for a node."""
        if self.status != "ready":
            raise RuntimeError(f"Model not ready (status={self.status})")
        if not target_token_ids:
            return {"tokens": [], "elapsedMs": 0.0}

        with self._gpu_lock:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Request cancelled")
            prev_passes = self.default_num_passes
            t0 = time.perf_counter()
            try:
                prefix_ids = self.encode_prompt(prefix_text, prepend_bos=prepend_bos)
                rest_inputs = [int(x) for x in target_token_ids[:-1]]

                def run_pass_logprobs(num_p: int) -> tuple[mx.array, int]:
                    if cancel_event is not None and cancel_event.is_set():
                        raise InterruptedError("Request cancelled")
                    self._set_num_passes(num_p)
                    # Reuse (or populate) the canonical (num_p, prefix_ids) cache + last_logprobs
                    # so freshly generated turns and siblings hit Pass 3 in <1ms without
                    # polluting the cache with off-by-one prefix_ids[:-1] keys.
                    first_lp, cache, cached_len, _ = self._eval_last_token_logits(
                        prefix_ids, num_p, cancel_event=cancel_event
                    )
                    if not rest_inputs:
                        return first_lp[None], cached_len
                    if cancel_event is not None and cancel_event.is_set():
                        raise InterruptedError("Request cancelled")
                    x = mx.array(rest_inputs, dtype=mx.int32)[None]
                    logits = self.model(x, cache=cache)[0]  # (T-1, V)
                    rest_lps = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
                    lps = mx.concatenate([first_lp[None], rest_lps], axis=0)
                    mx.eval(lps)
                    return lps, cached_len

                lps_1, cached_p1 = run_pass_logprobs(1)
                lps_3, cached_p3 = run_pass_logprobs(3)

                p3 = mx.exp(lps_3)
                kl_nats = mx.sum(mx.where(p3 > 1e-12, p3 * (lps_3 - lps_1), 0.0), axis=-1)
                kl_bits_arr = (kl_nats / math.log(2.0)).tolist()

                t_idx = mx.arange(len(target_token_ids))
                tok_mx = mx.array(target_token_ids, dtype=mx.int32)
                p1_chosen = mx.exp(lps_1[t_idx, tok_mx]).tolist()
                p3_chosen = mx.exp(lps_3[t_idx, tok_mx]).tolist()
                top1_p1 = mx.argmax(lps_1, axis=-1).tolist()
                top1_p3 = mx.argmax(lps_3, axis=-1).tolist()

                out = []
                for i, tid in enumerate(target_token_ids):
                    out.append(
                        {
                            "tokenId": int(tid),
                            "klBits": round(max(0.0, float(kl_bits_arr[i])), 4),
                            "p1Prob": round(float(p1_chosen[i]), 6),
                            "p3Prob": round(float(p3_chosen[i]), 6),
                            "probDelta": round(float(p3_chosen[i] - p1_chosen[i]), 6),
                            "top1Changed": int(top1_p1[i]) != int(top1_p3[i]),
                            "p1Top1": self.decode_single_token(int(top1_p1[i])),
                            "p3Top1": self.decode_single_token(int(top1_p3[i])),
                        }
                    )

                return {
                    "elapsedMs": round((time.perf_counter() - t0) * 1000.0, 1),
                    "cachedTokensP1": cached_p1,
                    "cachedTokensP3": cached_p3,
                    "tokens": out,
                }
            finally:
                self._set_num_passes(prev_passes)
                mx.clear_cache()

    def compute_cone(
        self,
        prompt_text: str,
        depth: int = 3,
        max_children: int = 3,
        top_p: float = 0.85,
        num_passes: int = 3,
        prepend_bos: bool = True,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Local Logitloom: expand a bounded recursive token probability cone from the cursor."""
        if self.status != "ready":
            raise RuntimeError(f"Model not ready (status={self.status})")

        depth = max(1, min(4, int(depth)))
        max_children = max(1, min(5, int(max_children)))
        num_passes = max(1, min(6, int(num_passes)))

        with self._gpu_lock:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Request cancelled")
            prev_passes = self._set_num_passes(num_passes)
            t0 = time.perf_counter()
            expansions = 0
            max_expansions = 36
            try:
                prompt_ids = self.encode_prompt(prompt_text, prepend_bos=prepend_bos)
                root_lp, root_cache, cached_len, _ = self._eval_last_token_logits(
                    prompt_ids, num_passes, cancel_event=cancel_event
                )

                def select_children(lp: mx.array) -> tuple[float, list[dict[str, Any]]]:
                    top_id = int(mx.argmax(lp).item())
                    stats = _extract_token_stats(lp, top_id, max_children, self.decode_single_token)
                    chosen = []
                    cum = 0.0
                    for opt in stats["top_k"]:
                        chosen.append(opt)
                        cum += opt["prob"]
                        if cum >= top_p and len(chosen) >= 1:
                            break
                    return stats["entropy"], chosen

                def build_level(
                    lp: mx.array, cache: list[Any], cur_depth: int, parent_cum: float
                ) -> tuple[float, list[dict[str, Any]]]:
                    nonlocal expansions
                    if cancel_event is not None and cancel_event.is_set():
                        raise InterruptedError("Request cancelled")
                    ent, opts = select_children(lp)
                    nodes = []
                    for opt in opts:
                        if cancel_event is not None and cancel_event.is_set():
                            raise InterruptedError("Request cancelled")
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
                            child_cache = clone_prompt_cache(cache)
                            x = mx.array([[opt["id"]]], dtype=mx.int32)
                            logits = self.model(x, cache=child_cache)[:, -1, :].squeeze(0)
                            child_lp = logits - mx.logsumexp(logits)
                            mx.eval(child_lp, [c.state for c in child_cache])
                            child_ent, grandkids = build_level(
                                child_lp, child_cache, cur_depth + 1, cum_p
                            )
                            node["entropy"] = child_ent
                            node["children"] = grandkids
                        nodes.append(node)
                    return ent, nodes

                root_ent, root_children = build_level(root_lp, root_cache, 1, 1.0)
                return {
                    "promptTokens": len(prompt_ids),
                    "cachedTokens": cached_len,
                    "elapsedMs": round((time.perf_counter() - t0) * 1000.0, 1),
                    "numPasses": num_passes,
                    "entropy": root_ent,
                    "expansions": expansions,
                    "children": root_children,
                }
            finally:
                self._set_num_passes(prev_passes)
                mx.clear_cache()

    def generate_loop_race_stream(
        self,
        prompt_text: str,
        params: SampleParams,
        cancel_event: threading.Event,
    ) -> Generator[dict[str, Any], None, None]:
        """Stream 4 simultaneous continuations at 1x, 2x, 3x, and 4x loop passes."""
        if self.status != "ready":
            raise RuntimeError(f"Model not ready (status={self.status})")

        pass_levels = [1, 2, 3, 4]
        n = len(pass_levels)
        max_tokens = max(1, min(512, int(params.max_tokens)))

        with self._gpu_lock:
            prev_passes = self.default_num_passes
            try:
                if params.seed is not None:
                    mx.random.seed(int(params.seed))

                prompt_ids = self.encode_prompt(prompt_text, prepend_bos=params.prepend_bos)
                t_pre = time.perf_counter()
                init_lps = []
                caches = []
                for p in pass_levels:
                    self._set_num_passes(p)
                    lp, c, _, _ = self._eval_last_token_logits(prompt_ids, p)
                    init_lps.append(lp)
                    caches.append(clone_prompt_cache(c))

                yield {
                    "type": "meta",
                    "promptTokens": len(prompt_ids),
                    "cachedTokens": 0,
                    "prefillMs": round((time.perf_counter() - t_pre) * 1000.0, 1),
                    "n": n,
                    "passLevels": pass_levels,
                }

                eos_id = getattr(self.tokenizer, "eos_token_id", None)
                branch_tokens: list[list[int]] = [[] for _ in range(n)]
                branch_detoks = [self._new_stream_detokenizer() for _ in range(n)]
                branch_done = [False] * n
                current_ids = [0] * n
                total_toks = 0
                t_start = time.perf_counter()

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
                            self._set_num_passes(p)
                            x = mx.array([[current_ids[b]]], dtype=mx.int32)
                            logits = self.model(x, cache=caches[b])[:, -1, :].squeeze(0)
                            raw_lp = logits - mx.logsumexp(logits)
                            mx.eval(raw_lp)

                        tok_id = _sample_one(
                            raw_lp,
                            params.temperature,
                            params.top_p,
                            params.min_p,
                            params.top_k,
                        )
                        stats = _extract_token_stats(
                            raw_lp, tok_id, params.top_logprobs, self.decode_single_token
                        )
                        branch_detoks[b].add_token(tok_id)
                        seg = branch_detoks[b].last_segment
                        branch_tokens[b].append(tok_id)
                        current_ids[b] = tok_id
                        total_toks += 1

                        finish_reason = None
                        if eos_id is not None and tok_id == eos_id:
                            branch_done[b] = True
                            finish_reason = "eos"
                        elif step == max_tokens - 1:
                            branch_done[b] = True
                            finish_reason = "length"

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

                elapsed = max(1e-6, time.perf_counter() - t_start)
                yield {
                    "type": "done",
                    "totalTokens": total_toks,
                    "tokensPerSec": round(total_toks / elapsed, 1),
                    "elapsedSec": round(elapsed, 2),
                    "batched": False,
                    "cancelled": cancel_event.is_set(),
                }
            finally:
                self._set_num_passes(prev_passes)
                mx.clear_cache()
