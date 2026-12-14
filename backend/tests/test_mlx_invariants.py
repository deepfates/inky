"""Apple Silicon MLX backend invariants (skipped automatically on non-MLX platforms)."""

from __future__ import annotations

import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

try:
    import mlx.core as mx
    import engine as eng_mod

    # Probe whether Metal device is reachable (inside sandbox Metal is unavailable)
    mx.eval(mx.array([1.0]))
    HAS_MLX = True
except Exception:
    HAS_MLX = False


class _FakeSingleCache:
    """Tracks the exact sequence of tokens ingested by a single cache slot."""

    def __init__(self, tokens: list[int] | None = None):
        self.tokens = list(tokens or [])

    @property
    def state(self):
        return self.tokens

    @classmethod
    def from_state(cls, state):
        return cls(list(state))

    @classmethod
    def merge(cls, caches):
        return _FakeBatchCache([list(c.tokens) for c in caches])


class _FakeBatchCache:
    def __init__(self, slot_tokens: list[list[int]]):
        self.slot_tokens = slot_tokens

    def extract(self, idx: int) -> _FakeSingleCache:
        return _FakeSingleCache(list(self.slot_tokens[idx]))


@unittest.skipUnless(HAS_MLX, "MLX Metal runtime not available in this environment")
class TestMlxInvariants(unittest.TestCase):
    def test_early_finished_branch_cache_matches_exact_ingested_tokens(self):
        class FakeTokenizer:
            eos_token_id = 2

            def encode(self, text: str, add_special_tokens: bool = False):
                return [10, 11]

            def decode(self, ids: list[int]):
                return "".join(f"t{i}" for i in ids)

        class FakeModel:
            class args:
                class text:
                    loop_config = {"num_passes": 3}

            def __call__(self, x, cache):
                arr = x.tolist()
                batch_size = len(arr)
                if isinstance(cache[0], _FakeBatchCache):
                    for bi in range(batch_size):
                        cache[0].slot_tokens[bi].extend(arr[bi])
                else:
                    cache[0].tokens.extend(arr[0])

                vocab = 16
                rows = []
                for bi in range(batch_size):
                    row = [-10.0] * vocab
                    if bi == 0 and len(cache[0].slot_tokens[bi]) >= 3:
                        row[2] = 10.0  # Branch 0 hits EOS early
                    else:
                        row[5] = 10.0
                    rows.append(row)
                return mx.array(rows, dtype=mx.float32)[:, None, :]

        e = eng_mod.InklingLoomEngine()
        e.status = "ready"
        e.model = FakeModel()
        e.tokenizer = FakeTokenizer()
        e.bos_token_id = 1
        e.has_loop_control = True

        init_rows = [-10.0] * 16
        init_rows[4] = 10.0
        init_lp = mx.array(init_rows, dtype=mx.float32)
        init_lp = init_lp - mx.logsumexp(init_lp)
        parent_cache = [_FakeSingleCache([1, 10, 11])]

        with (
            mock.patch.object(
                e,
                "_eval_last_token_logits",
                return_value=(init_lp, parent_cache, 0, 1.0),
            ),
            mock.patch.object(eng_mod.mx, "eval", return_value=None),
            mock.patch.object(eng_mod.mx, "clear_cache", return_value=None),
        ):
            params = eng_mod.SampleParams(n=2, max_tokens=6, temperature=0.0)
            events = list(e.generate_branches_stream("hi", params, threading.Event()))

        self.assertTrue(any(ev.get("type") == "done" for ev in events))
        self.assertGreaterEqual(len(e.prefix_cache._store), 2)
        for (_, key_tokens), cached_list in e.prefix_cache._store.items():
            ingested = tuple(cached_list[0].tokens)
            self.assertEqual(
                ingested,
                key_tokens,
                f"Corrupted cache: stored under {key_tokens} but cache actually ingested {ingested}",
            )

    def test_raw_stream_detokenizer_preserves_leading_spaces_and_utf8(self):
        class FakeUtf8Tokenizer:
            _map = {
                1: " hello",
                2: " world",
                3: "\ufffd",  # incomplete byte piece
                4: "é",
            }

            def decode(self, ids: list[int]):
                if ids == [1]:
                    return " hello"
                if ids == [1, 2]:
                    return " hello world"
                if ids == [1, 2, 3]:
                    return " hello world\ufffd"
                if ids == [1, 2, 3, 4]:
                    return " hello worldé"
                return ""

        detok = eng_mod.RawStreamDetokenizer(FakeUtf8Tokenizer())
        detok.add_token(1)
        self.assertEqual(detok.last_segment, " hello")
        detok.add_token(2)
        self.assertEqual(detok.last_segment, " world")
        detok.add_token(3)
        self.assertEqual(detok.last_segment, "")  # Holds incomplete UTF-8 until resolved
        detok.add_token(4)
        self.assertEqual(detok.last_segment, "é")

    def test_probe_loop_lens_attaches_exact_p1_p2_p3_logprobs(self):
        class FakeTokenizer:
            def encode(self, text: str, add_special_tokens: bool = False):
                return [10, 11]

            def decode(self, ids: list[int]):
                return f"tok{ids[0]}"

        class FakeModel:
            class args:
                class text:
                    loop_config = {"num_passes": 3}

        e = eng_mod.InklingLoomEngine()
        e.status = "ready"
        e.model = FakeModel()
        e.tokenizer = FakeTokenizer()
        e.bos_token_id = 1
        e.has_loop_control = True

        # Pass 1 prefers token 0, Pass 2 prefers token 1, Pass 3 prefers token 2
        raw = {
            1: mx.array([4.0, 1.0, -2.0, -3.0, -4.0, -5.0], dtype=mx.float32),
            2: mx.array([1.0, 4.0, 0.5, -3.0, -4.0, -5.0], dtype=mx.float32),
            3: mx.array([-2.0, 0.5, 4.0, -3.0, -4.0, -5.0], dtype=mx.float32),
        }
        lps = {p: v - mx.logsumexp(v) for p, v in raw.items()}

        def fake_eval(_ids, num_passes, **_kwargs):
            return (lps[num_passes], [], 0, 1.0)

        with mock.patch.object(e, "_eval_last_token_logits", side_effect=fake_eval):
            res = e.probe_next_tokens("hi", top_k=2, loop_lens=True)

        self.assertEqual(len(res["passes"]), 3)
        # Pass 1's top token (id=0) is absent from Pass 3's top-2, yet MUST carry exact p3Logprob!
        p1_top0 = res["passes"][0]["topK"][0]
        self.assertEqual(p1_top0["id"], 0)
        self.assertAlmostEqual(p1_top0["p3Logprob"], float(lps[3][0].item()), places=4)
        # Pass 3's top token (id=2) is absent from Pass 1's top-2, yet MUST carry exact p1Logprob!
        p3_top0 = res["passes"][2]["topK"][0]
        self.assertEqual(p3_top0["id"], 2)
        self.assertAlmostEqual(p3_top0["p1Logprob"], float(lps[1][2].item()), places=4)
        self.assertGreaterEqual(res["passes"][2]["tailMass"], 0.0)

    def test_batched_fork_mode_pre_commit_succeeds_and_preserves_cache(self):
        """Regression test: batched pre-commit Fork early stop must not crash and must preserve exact cache keys."""
        class FakeTokenizer:
            eos_token_id = 2
            _words = {
                4: " lantern",
                5: " brass",
                6: " compass",
                7: " mirror",
                8: " ledger",
                9: " shadow",
            }

            def encode(self, text: str, add_special_tokens: bool = False):
                return [10, 11]

            def decode(self, ids: list[int]):
                return "".join(self._words.get(i, f" w{i}") for i in ids)

        class FakeModel:
            class args:
                class text:
                    loop_config = {"num_passes": 3}

            def __call__(self, x, cache):
                arr = x.tolist()
                batch_size = len(arr)
                if isinstance(cache[0], _FakeBatchCache):
                    for bi in range(batch_size):
                        cache[0].slot_tokens[bi].extend(arr[bi])
                else:
                    cache[0].tokens.extend(arr[0])

                vocab = 16
                rows = []
                for bi in range(batch_size):
                    n_tok = len(cache[0].slot_tokens[bi]) if isinstance(cache[0], _FakeBatchCache) else len(cache[0].tokens)
                    if bi == 0 and n_tok >= 13:
                        # High-entropy competing content crossroads on branch 0!
                        row = [-8.0] * vocab
                        for tid in (4, 5, 6, 7, 8, 9):
                            row[tid] = 0.0
                    else:
                        row = [-10.0] * vocab
                        row[5] = 10.0
                    rows.append(row)
                return mx.array(rows, dtype=mx.float32)[:, None, :]

        e = eng_mod.InklingLoomEngine()
        e.status = "ready"
        e.model = FakeModel()
        e.tokenizer = FakeTokenizer()
        e.bos_token_id = 1
        e.has_loop_control = True

        init_rows = [-10.0] * 16
        init_rows[4] = 10.0
        init_lp = mx.array(init_rows, dtype=mx.float32)
        init_lp = init_lp - mx.logsumexp(init_lp)
        parent_cache = [_FakeSingleCache([1, 10, 11])]

        with (
            mock.patch.object(e, "_eval_last_token_logits", return_value=(init_lp, parent_cache, 0, 1.0)),
            mock.patch.object(eng_mod.mx, "eval", return_value=None),
            mock.patch.object(eng_mod.mx, "clear_cache", return_value=None),
        ):
            params = eng_mod.SampleParams(n=2, max_tokens=20, temperature=0.0, stop_mode="fork")
            events = list(e.generate_branches_stream("hi", params, threading.Event()))

        errors = [ev for ev in events if ev.get("type") == "error"]
        self.assertEqual(errors, [], f"Unexpected error events in batched fork mode: {errors}")
        fork_items = [
            it
            for ev in events
            if ev.get("type") == "step"
            for it in ev.get("items", [])
            if it.get("finishReason") == "fork"
        ]
        self.assertGreaterEqual(len(fork_items), 1, "Expected branch 0 to finish with finishReason='fork'")
        for (_, key_tokens), cached_list in e.prefix_cache._store.items():
            self.assertEqual(tuple(cached_list[0].tokens), key_tokens)

    def test_prefix_cache_byte_budget_evicts_oldest_entries(self):
        """PrefixCacheStore must honor max_bytes while keeping at least the newest entry."""
        class _SizedCache:
            def __init__(self, nbytes: int):
                self.nbytes = nbytes
                self.state = [nbytes]

            @classmethod
            def from_state(cls, state):
                return cls(state[0])

        store = eng_mod.PrefixCacheStore(max_entries=10, max_bytes=1000)
        store.put(3, [1, 2], [_SizedCache(400)])
        store.put(3, [1, 2, 3], [_SizedCache(400)])
        self.assertEqual(len(store), 2)
        self.assertEqual(store.total_bytes(), 800)

        # Adding a 500-byte entry exceeds 1000 bytes -> oldest 400-byte entry must be evicted!
        store.put(3, [1, 2, 3, 4], [_SizedCache(500)])
        self.assertEqual(len(store), 2)
        self.assertEqual(store.total_bytes(), 900)
        self.assertNotIn((3, (1, 2)), store._store)

        # Single oversized entry is still retained so active prompt stays warm
        store.put(3, [9], [_SizedCache(2500)])
        self.assertEqual(len(store), 1)
        self.assertEqual(store.total_bytes(), 2500)

    def test_compute_loop_diff_reuses_canonical_prefix_cache_and_cancels(self):
        """compute_loop_diff must reuse exact (num_passes, prefix_ids) caches, match
        per-position logits exactly, never cache prefix_ids[:-1], and honor cancel_event."""
        e = eng_mod.InklingLoomEngine()
        e.status = "ready"
        e.bos_token_id = 1
        e.has_loop_control = True

        class FakeTokenizer:
            def encode(self, _text, add_special_tokens=False):
                return [10, 11, 12]

            def decode(self, ids, skip_special_tokens=False):
                return f"tok{ids[0]}"

        class FakeArgs:
            loop_config = {"num_passes": 3}

        class FakeModel:
            args = FakeArgs()
            prefill_calls: list[tuple[int, list[int]]] = []

            def __call__(self, x, cache=None):
                num_p = int(self.args.loop_config["num_passes"])
                ids = x[0].tolist()
                self.prefill_calls.append((num_p, list(ids)))
                c = cache[0]
                rows = []
                for tid in ids:
                    c.tokens.append(int(tid))
                    pos = len(c.tokens)
                    row = [-5.0] * 16
                    # Pass 1 favors token (pos + 2) % 16; Pass 3 favors (pos + 5) % 16
                    fav = (pos + (2 if num_p == 1 else 5)) % 16
                    row[fav] = 5.0
                    rows.append(row)
                return mx.array([rows], dtype=mx.float32)

        e.model = FakeModel()
        e.tokenizer = FakeTokenizer()

        with (
            mock.patch.object(eng_mod, "make_prompt_cache", side_effect=lambda _m: [_FakeSingleCache([])]),
            mock.patch.object(eng_mod.mx, "eval", return_value=None),
            mock.patch.object(eng_mod.mx, "clear_cache", return_value=None),
        ):
            # Cancel event already set -> immediate InterruptedError with zero model calls
            cancelled = threading.Event()
            cancelled.set()
            with self.assertRaises(InterruptedError):
                e.compute_loop_diff("hello", [4, 5, 6], cancel_event=cancelled)
            self.assertEqual(e.model.prefill_calls, [])

            # Warm canonical Pass-3 cache (simulating post-generation state)
            prefix_ids = e.encode_prompt("hello", prepend_bos=True)  # [1, 10, 11, 12]
            e._set_num_passes(3)
            e._eval_last_token_logits(prefix_ids, 3)
            e.model.prefill_calls.clear()

            target_ids = [7, 8, 9]
            res = e.compute_loop_diff("hello", target_ids, prepend_bos=True)

            # Pass 3 must hit exact prefix_ids cache (4/4 cached) and ONLY run rest_inputs=[7, 8]
            self.assertEqual(res["cachedTokensP3"], len(prefix_ids))
            p3_calls = [ids for (np, ids) in e.model.prefill_calls if np == 3]
            self.assertEqual(p3_calls, [[7, 8]])

            # Cache must ONLY hold canonical prefix_ids (length 4), NEVER prefix_ids[:-1] (length 3)
            cached_keys = set(e.prefix_cache._store.keys())
            self.assertEqual(cached_keys, {(1, tuple(prefix_ids)), (3, tuple(prefix_ids))})

            # Verify exact per-position top-1 predictions (positions 4, 5, 6)
            self.assertEqual(len(res["tokens"]), 3)
            for i, tok_out in enumerate(res["tokens"]):
                pos = len(prefix_ids) + i
                self.assertEqual(tok_out["p1Top1"], f"tok{(pos + 2) % 16}")
                self.assertEqual(tok_out["p3Top1"], f"tok{(pos + 5) % 16}")
                self.assertTrue(tok_out["top1Changed"])


if __name__ == "__main__":
    unittest.main()
