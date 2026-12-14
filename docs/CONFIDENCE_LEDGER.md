# Inky Confidence Ledger

This ledger tracks what is **verified by automated physics, real-model corpora, and cross-engine checks**, what has **known minor sharp edges**, and what remains **untested without physical hardware**. It exists so we never mistake passing a narrow checklist for shipping solid software.

---

## 1. Verified (Automated Invariants + Real-Model Corpora + Cross-Engine Audits)

### Backend Boundary & Engine Suite (`backend/tests/` — 22/22 passing, ~2.3s)
- **Static security & CORS (`test_http_api.py`)**: Path traversal (`//etc/hosts`, `/..%2f..%2fREADME.md`), unknown `/api/*` returning `404` instead of SPA fallback, and zero wildcard CORS headers.
- **Tree CRUD & capability contract (`test_http_api.py`)**: Safe tree ID sanitization, create/read/update/delete lifecycle, and MLX vs. HTTP capability gating.
- **Scale-invariant, language-agnostic pacing (`test_http_api.py`)**: `Natural` mode ignores abbreviations (`Dr.`, `Mr.`, `Mrs.`, `e.g.`, `i.e.`, `St.`, `Capt.`), skips ellipses (`...`), balances quotes across `prompt + branch`, and handles indented Python/code statement endings; **pre-commit `Fork` mode** (`should_pause_before_fork`) uses a pure dimensionless 48-token sliding-window entropy z-score (`z >= 1.65`) + competition ratio (`top1 <= 0.65`, `top2/top1 >= 0.30`) with zero English stopword lists, verified invariant across `0.5×`, `1.0×`, and `1.5×` entropy scales.
- **MLX Metal batched, cache & multi-pass invariants (`test_mlx_invariants.py`)**: Batched pre-commit `Fork` early stop slices caches cleanly with exact keys; early-finished branch prefix caches snapshot exact ingested tokens; `PrefixCacheStore` enforces both entry (`24`) and memory (`2 GiB`) budgets and `_eval_last_token_logits` avoids double-caching `prompt[:-1]` (cutting KV cache RAM by 5× on 10k-token `Inspect` runs: `2,371 MB → 474 MB`); raw stream detokenizer preserves leading spaces and UTF-8; `probe_next_tokens(..., loop_lens=True)` attaches exact full-vocab `p1Logprob`, `p2Logprob`, and `p3Logprob` across all 3 passes (zero synthetic floor in either `+` or `-` Loop Strength). Cold zero-cache vs. cached control experiment on an 8.8k-token multi-turn loom verified `max |diff| = 0.000000` on parent KV caches after cloning and batched stepping.
- **Storage, Incremental Saves, GZip & Cancellation**: SQLite WAL persistence (`backend/data/trees/inky.db`) with zero-loss one-time auto-import of legacy `.json` files (originals stay untouched on disk), incremental node `PATCH /api/trees/{id}` saves (`~2–10 KB` per edit/branch instead of full 20 MB rewrites) with automatic `PUT` fallback, `< 1ms` indexed `list_trees()`, non-SSE `GZipMiddleware` (`19.8 MB → 3.9 MB` wire transfer over Wi-Fi without buffering `/api/generate` SSE), and client-disconnect cancellation across 1,024-token prefill chunks, horizon rollouts, cone expansions, and `/api/loop-diff` (with exact `(num_passes, prefix_ids)` + `last_logprobs` cache reuse so freshly generated turns and siblings skip Pass-3 prefill entirely).
- **Simulators-calibrated sampling & attention horizon**: Defaults use calibrated ancestral sampling (`T=1.0`, `topP=1.0`, `minP=0.02`, `repetitionPenalty=1.0`), `Settings` exposes only orthogonal controls (`Min-P`, `Loop Strength`, `Seed`, `Stop text`) plus clean presets (`Pure (1.0)`, `Balanced`, `Focused`, `Deep Loop`), and `/api/status` exposes `slidingWindowSize` directly from model config so long documents quietly mark the local sliding-window boundary inline.
- **OpenAI `/v1/completions` engine (`test_openai_engine.py`)**: Model auto-detection, Bearer auth, OpenAI dict & `llama-server` list logprob normalization, parallel SSE streaming, forced first-token text, and explicit `NotImplementedError` on unsupported loop endpoints.

### Property-Based Adversarial Falsifiers (`frontend/e2e/property_falsify.mjs` & `backend/tests/property_falsify_live.py`)
- **Frontend Geometry & EQ Conservation (`npm run e2e:properties` — 0 counterexamples)**:
  - **Adaptive linear Map heights (`Lie Factor = 1.00`)**: Calibrates `pxPerToken` to the tree's non-root 75th-percentile branch length (`[20, 100, 300, 600]` renders `300/100 = 3.00×` and `600/300 = 2.00×` with zero clamping).
  - **Honest outlier folding**: Extreme pasted roots (e.g. `1,200`-token root above `20`-token branches) fold cleanly with an explicit zigzag break + `1.2k tok` tag so working branches stay large (`35–50px`) and the Map never silently lies.
  - **Zero label overlaps**: Verified `0` semantic-zoom label collisions across 41-node ultra-wide fanouts and 25-turn deep chains.
  - **Inspect EQ conservation & dimensionless readout**: 20-state randomized sweep across MLX + HTTP (`T ∈ [0.15, 1.8]`, `minP ∈ [0, 0.25]`, `loopAlpha ∈ [-1.0, 1.2]`) yields `0/20` sum violations (`maxSumErr = 0.20%`) and displays direct effective choices (`2^H`, e.g. `~34 choices`) instead of opaque labels.
- **Live-Model Cross-Genre & Cross-Model Pacing (`property_falsify_live.py`, 5 genres × 4 branches × 220 tokens on `Inkling-2-Mini-Base`)**:
  - **Cross-model invariance (`Fork@280`)**: `0.5×` sharp model (`med=71.0`, `caps=2/12`, `near_floor=1/12`), `1.0×` Inkling (`med=64.5`, `caps=2/12`, `near_floor=1/12`), `1.5×` flat model (`med=64.5`, `caps=2/12`, `near_floor=1/12`), `0/12` length-scale drift (`160` vs `280` vs `512`).
  - **Cross-genre `Fork` & `Natural`**: `Natural@220` passed **5/5 genres** (`0/20` caps, `0/20` unclosed quotes across fiction, dialogue, Python code, poetry, essay); `Fork@280` passed dialogue, Python code (`caps=0/4` despite `H p50 = 0.01b`!), and essay (`caps=0/4`), while some long low-spike fiction/poetry runs still occasionally cruise to the cap (honest stochastic variance, not a floor bug), and `Natural@72` on `python_code` naturally hits `72` when a complete function exceeds 72 tokens.
  - **Odds highlight data-ink ratio (`p < 0.25` soft, `p < 0.06` strong)**: Passed **5/5 genres** (`fiction 36.8%` lit / `12.5%` red, `dialogue 28.3%` / `4.5%`, `python_code 4.2%` / `1.2%`, `poetry 30.5%`, `essay 29.6%` — down from `65%` noise).

### Adversarial 8-Journey Playwright Video + Physics Suite (`frontend/e2e/falsify.mjs` — 26/26 passing; `--only <area>` ~3.8s fast loop)
Runs against a production `vite preview` build across **Desktop (`1280×800`, MLX Looped)**, **Tablet (`820×900`, HTTP Standard)**, and **Touch Phone (`390×780`, `hasTouch: true`)** on a **60-node stress tree**, recording `.webm` video and `ffmpeg` contact-sheet filmstrips (or `--only map|write|inspect|http|mobile` with optional `--snap` for ~3.8s targeted inner loops):

| Journey | Invariant Checked | Baseline (Before) | Verified (After) |
| --- | --- | --- | --- |
| **J2 Write** | Multiline `+ Add text` turn + `⌘Z` undo + parallel stream with `stopMode=natural` | Pass | Pass (`stopMode=natural`) |
| **J3 Fork** | Token alternatives popover stays strictly inside viewport (portaled to `document.body`), tight word hitboxes (zero nested spans / line-wrap bleed), `Loops` multi-subword click routing (`water.` → `␣break` + piece switcher), and truthful Pass 1 → 3 chosen-token + `#1` flip readout | Caught `683px` wrapped leading-space spans, dead passenger-subword clicks, and misleading `"Pass 3 switched to"` copy | **PASS** (`nested=0`, `whereW=47px`, `pieces=2`, `Pass 1 → 3` + `(sampled …)`) |
| **J4 Touch** | 1:1 finger-tracked sibling swipe with live incoming neighbor peek + diagonal scroll lock + short-swipe cancel | **FAIL** (`midTx=-44.8px`, `neighborPeek=false`) | **PASS** (`midTx=-160.0px`, `neighborPeek=true`, `1 of 3 → 2 of 3`) |
| **J5 Map** | Unified pan/zoom at *every* width (including `176px` sidebar — zero `250px` cliff), pointer-anchored pinch zoom (`0ms`), clean trackpad scroll vs. pinch (`scaleDrift=0.000`), drag-vs-click disambiguation on zoomed-in nodes (`3.0×`), zero camera jump on node select, clean zoomed bars with zero micro-text slivers | **FAIL** (`sidePan=0px`, `scaleDrift=0.090`, `dragOnNode=0px`, `microText=60`) | **PASS** (`sidePan=57.7px`, `scaleDrift=0.000`, `dragOnNode=103px`, `accidentalSelect=false`, `driftOnSelect=0.0px`, `microText=0`, `rAF_p95=16.7ms`) |
| **J6 Lookahead** | Hovering Lookahead candidates previews inline with zero branch-dock vertical shift | Pass | Pass (`dockDeltaY=0.0px`) |
| **J7 Inspect** | Smart Fork Tree collapses trivial `>=82%`/whitespace chains; live 60fps `Temperature`, `Min-P`, and `Loop Strength` EQ update with **0 extra network calls**; HTTP Standard hides loop race & keeps live sampler EQ | **FAIL** (uncollapsed chains, non-live dials, HTTP missing EQ) | **PASS** (`"␣captain's 84% → ␣cabin 44%"`, `extraProbe=0`, `changed=true`) |
| **J8 Scale & Mobile** | Clean `/` search on 60-node tree, zero horizontal overflow (`390/390`) on Map & Inspect, mobile touch targets (`>=34px`), zero console/page errors | **FAIL** (`tiny=[26x22, 32x26, 140x25]`) | **PASS** (`tiny=[]`, `390/390`, `errors=0`) |

### 150-Node Real-Prose Map & Real Safari WebKit (`webkit-2336`) Audits
- **370-Node Real Loom (`Loom 9`, 50 turns, ~10.6k active tokens) Live QA Audit**: Verified instant scroll-to-active-turn on open (`24,285 / 24,711px` on both desktop and mobile), `7×` fewer Write DOM token spans (`5,763 → 835`), `2×` faster `↑` turn stepping (`38.9ms → 18.4ms`), deterministic active-turn framing (`scale=0.9`) with crisp digit halos and locked **60fps** pan (`p95 = 16.7ms`) across 5,133 SVG elements, fast single-pass-first `Inspect` (`10.8s` cold / `473.8 MB` KV cache vs. `>35s` / `2,371 MB`), and `8.6ms` `/` search.
- **Real Safari WebKit Engine (`webkit-2336`, Desktop `1280×800` + Mobile `390×780`, `isMobile + hasTouch`)**: Verified zero console/page errors, `390/390` overflow across Write/Map/Inspect, `navBottom=780`, live 1:1 touch sibling swipe (`pager 2 of 2 → 1 of 2`, `hasPeek=true`, `midTx=-160px`), Desktop Popover viewport containment, and fixed a defensive `Array.isArray(cone?.children)` guard uncovered during the WebKit run.

### Visual Matrix Inspection (`/?gallery=1`)
- Verified `Inspect` and `Transport Bar` across all 6 themes (**Braun**, **Paper**, **HyperCard**, **Blueprint**, **Phosphor**, **NERV**) at 2× DPR.

---

## 2. Known Minor Sharp Edges

- **Cold Pass-1 prefill on distant 10k-token branches in `Loops` mode**: Pass 3 now reuses the exact canonical prefix cache (`< 1ms` prefix hit on newly generated turns and siblings) and `/api/loop-diff` cancels cleanly on navigation or `Branch`, but visiting a cold 10k-token branch for the first time in `Loops` mode still requires one ~4–6s Pass-1 prefill so the `D_KL(P3 || P1)` readout remains exact rather than approximated.
- **High-temperature (`>1.5`) long-tail truncation in live EQ**: Raising Inspect's probe to `topK=32` captures `80%` mean mass (`64–99.5%`) and surfaces the remaining tail honestly, though tokens ranked `#33+` still cannot appear as individual rows when scrubbing `T > 1.5` without re-probing.
- **Native mobile scrollbar chrome in `HyperCard`**: Horizontal branch carousels in the 1-bit `HyperCard` theme can render a visible scrollbar track during momentum scrolls on some WebViews.
- **Safari proprietary trackpad `gesturechange`**: Desktop wheel/trackpad pinch (`ctrlKey + wheel`) and 2-finger touch pinch are pointer-anchored and verified; macOS Safari's non-standard `gesturechange` event falls back to wheel zoom rather than binding proprietary Safari gesture listeners.

---

## 3. Untested Without Physical Hardware (Honest Unknowns)

- **Physical iOS device over Wi-Fi / Tailscale**: WebKit (`webkit-2336`) validates Safari's real layout, SVG, and touch-event engine, but physical capacitive touch jitter, iOS Safari dynamic address-bar collapse/expand during vertical+horizontal swipes, and Dynamic Island / home-indicator safe-area ergonomics still warrant a quick thumb check on an actual iPhone.
- **Live NVIDIA / CUDA / Windows `llama-server` & `vLLM` runs**: The OpenAI-compatible HTTP/SSE engine (`backend/engine_openai.py`) is verified end-to-end against a deterministic local mock server covering both OpenAI dict and `llama.cpp` list logprob shapes plus `Natural`/`Fork`/`Exact` pacing, but has not yet been smoke-tested on a live CUDA GPU with real `llama-server` / `vLLM` streaming latency and tokenizer quirks.
