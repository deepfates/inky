# Inky

**Write with a base model, not a chatbot.**

Inky is a fast, local branching writing app for base language models—built first for Thinking Machines Lab's [`Inkling-2-Mini-Base`](https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base) on Apple Silicon (MLX), and compatible with NVIDIA GPUs, Windows, Linux, and any base model via standard `/v1/completions` servers (`llama-server`, `vLLM`, `SGLang`, LM Studio, or hosted APIs).

Instead of chatting back and forth with an assistant, you write a few lines, generate several continuations at once, click any word to explore what the model almost said, and navigate your whole draft as a living tree. Everything runs locally on your machine by default—no API keys, no rate limits, and nothing leaves your computer.

![Inky in Braun theme showing the vertical tree map, continuous writing column, docked parallel branches, and lookahead preview](docs/screenshots/hero-braun.png)

---

## Why Inky?

- **Base models are a different creative instrument.** Chat models are trained to sound like polite assistants. Base models just continue whatever voice, genre, world, or structure you give them—making them sharper, stranger, and far more fun to write with when you have an interface built for branching instead of a chat box.
- **Built to let you see inside a looped model.** `Inkling-2-Mini-Base` runs its middle layers in a **3× loop** before picking each word—essentially refining its predictions internally before committing to text. Inky surfaces that loop directly: you can watch uncertainty drop across passes, highlight words where looping changed the model's mind, or compare 1, 2, 3, and 4 passes side-by-side on the exact same prompt.
- **Fast enough to stay in flow.** On Apple Silicon, Inky runs natively via [MLX](https://github.com/ml-explore/mlx), generating 4 parallel branches at once (~70–85 tokens/sec total on an M4 Max) while reusing cached prefixes as you explore and backtrack. On NVIDIA, Windows, or Linux, point Inky at `llama-server`, `vLLM`, or any OpenAI-compatible `/v1/completions` server and Inky adapts automatically to that backend's capabilities.

---

## What You Can Do

### Write, branch, and backtrack effortlessly
Press `⌘↵` anywhere to generate 4 parallel continuations. They appear side-by-side in the bottom **Branches** tray—mirroring the vertical **Map** on the left 1:1. Choose how each branch paces itself with **Stop**: **Natural** *(default — finishes cleanly on a sentence or paragraph boundary)*, **Fork** *(pauses early at genuine high-uncertainty crossroads)*, or **Exact** *(runs to your exact token budget)*. Use `←` / `→` to scan branches, `↓` to step into one, and `↑` to climb back up without ever losing an earlier path.

### Click any word to fork history
Curious where the story would have gone if the model had picked a different word? Click any generated word to see the top runners-up with their probabilities and split off a new branch from that exact spot. Turn on **Odds** or **Loops** highlighting (or hold `⌥ Option` to peek) to spot surprising words or moments where 3× looping shifted the choice.

### Preview what's coming with Lookahead
Open the **Lookahead** panel (`]`) to see the most likely next phrases before you generate. Hover any candidate to preview it directly inline in your draft—zero layout jumping—and click to branch from it.

### Peek inside the model (`Inspect`)
Switch to **Inspect** (`I`) for a live, zero-latency next-word workbench: scrub **Temperature**, **Min-P**, **Passes (`1× / 2× / 3×`)**, and **Loop Strength** at 60fps to watch candidate words re-rank and cross the Min-P cutoff in real time, explore a collapsed **Paths Ahead** fork tree that skips trivial whitespace/filler steps, or run a live 4-lane **Compare Passes (`1×–4×`)** race.

![Inky Inspect view showing live Next Word EQ dials, collapsed Paths Ahead fork tree, and Compare Passes 1x-4x](docs/screenshots/inspect-loops.png)

### Six distinct visual themes
Switch themes anytime from the top bar or `⌘K`: **Braun** *(industrial hardware)*, **Paper** *(warm letterpress)*, **HyperCard** *(1-bit Classic Mac)*, **Blueprint** *(architectural cyanotype)*, **Phosphor** *(green CRT terminal)*, and **NERV** *(tactical dark HUD)*.

| Paper *(Odds highlighting & Click-to-Fork)* | Blueprint *(Full-Screen `d3-flextree` Map)* |
| :---: | :---: |
| ![Inky in Paper theme with Odds word highlighting, surprise sparkline, and word alternatives popover](docs/screenshots/theme-paper.png) | ![Inky in Blueprint theme showing the unified full-screen d3-flextree Map](docs/screenshots/theme-blueprint.png) |

| HyperCard *(1-Bit Classic Mac & Settings)* | Mobile Thin Client *(iPhone 390×844)* |
| :---: | :---: |
| ![Inky in HyperCard 1-bit Classic Mac theme with clean Simulators sampling settings](docs/screenshots/theme-hypercard.png) | <img src="docs/screenshots/mobile-braun.png" width="320" alt="Inky mobile view on a 390x844 phone screen" /> |

### Write from your iPad or phone
Run the model on your Mac and open Inky from an iPad or iPhone over local Wi-Fi or Tailscale with `./start.sh --network`. On smaller screens, Inky adapts into a thumb-friendly layout with swipeable branch cards, tap-to-fork bottom sheets, a pinch-zoom vertical Map, and iOS "Add to Home Screen" support.

---

## Getting Started

### Option A: Apple Silicon Mac (Native MLX — Full Loop Controls)

- **Requirements:** Apple Silicon Mac (M1/M2/M3/M4), **32 GB+ unified memory** recommended for `Inkling-2-Mini-Base` (~18–19 GB), **Python 3.11+**, and **Node.js 20+**.

```bash
git clone https://github.com/deepfates/inky.git
cd inky

# 1. Set up the local backend (installs MLX automatically on Apple Silicon)
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# 2. Build the web interface
cd ../frontend
npm install
npm run build

# 3. Start Inky
cd ..
./start.sh
```

Then open **[http://127.0.0.1:8765](http://127.0.0.1:8765)** in your browser.

On first launch, Inky automatically downloads `thinkingmachines/Inkling-2-Mini-Base` (~19.6 GB) from Hugging Face to your local cache. You can also load any other MLX base model by setting `INKY_MODEL_ID`—Inky detects automatically whether the model supports loop-pass controls.

### Option B: NVIDIA / Windows / Linux / Any Base Model (`llama-server`, `vLLM`, etc.)

Inky speaks standard OpenAI-compatible `/v1/completions` with logprobs and SSE streaming, so you can run any local GGUF/CUDA/Vulkan/vLLM server without custom native builds:

1. **Start your model server**, for example with official `llama.cpp`:
   ```bash
   llama-server -m /path/to/your-base-model.gguf --port 8080 --parallel 4
   ```
   *(Or `vllm serve ...`, `sglang`, LM Studio, or a hosted base-model completions endpoint.)*

2. **Install Inky** (same `pip install -r backend/requirements.txt` and `npm install && npm run build` as above—on Windows/Linux, MLX is automatically skipped).

3. **Point Inky at your server and start:**
   - **Linux / macOS:**
     ```bash
     INKY_API_BASE=http://127.0.0.1:8080/v1 ./start.sh
     ```
   - **Windows (PowerShell):**
     ```powershell
     $env:INKY_API_BASE = "http://127.0.0.1:8080/v1"
     .\start.ps1
     ```

Inky auto-discovers the active model from `GET /v1/models` and hides loop-specific controls when connected to a standard non-looped backend—keeping parallel branching, word-level odds highlighting, click-to-fork, Lookahead, Probability Tree, and the vertical Map working seamlessly.

Your documents are saved locally in SQLite (`backend/data/trees/inky.db`, with automatic one-time import of any legacy `.json` files) using fast incremental node saves, and can be exported as Markdown (`.md`) or full-tree JSON anytime from the Documents drawer.

### Access from an iPad or iPhone (LAN / Tailscale)

```bash
./start.sh --network        # macOS / Linux
.\start.ps1 -Network        # Windows PowerShell
```

This binds to `0.0.0.0:8765` and prints your local network (and Tailscale) addresses so you can open Inky from another device.

### Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `INKY_API_BASE` | *(unset)* | OpenAI-compatible `/v1` base URL (e.g. `http://127.0.0.1:8080/v1`); enables the HTTP backend |
| `INKY_API_KEY` | *(unset)* | Optional Bearer token for hosted `/v1/completions` APIs |
| `INKY_MODEL_ID` | `thinkingmachines/Inkling-2-Mini-Base` | Model ID (Hugging Face / local path on MLX, or override on HTTP; `INKLING_MODEL_ID` also accepted) |
| `INKY_BACKEND` | `auto` | Force `mlx` or `openai` backend selection |
| `PORT` | `8765` | Server port |
| `HOST` | `127.0.0.1` | Bind address (`0.0.0.0` when using `--network`) |

---

## Keyboard Shortcuts

*(On Windows and Linux, use `Ctrl` in place of `⌘` and `Alt` in place of `⌥`.)*

| Shortcut | Action |
| --- | --- |
| `⌘↵` | Generate parallel branches at the cursor |
| `←` / `→` | Select between child branches (or step siblings at a leaf) |
| `↓` / `↑` | Enter selected branch / step back up to parent |
| `1`–`9` | Jump straight into branch `1`–`9` |
| `Shift + ←` / `→` | Switch between sibling branches of the current turn |
| `M` | Full-screen **Map** view |
| `I` | **Inspect** view (Probability Tree & Loop Passes) |
| `[` / `]` | Toggle **Map** sidebar / **Lookahead** panel |
| `⌥` *(hold)* | Temporarily peek at **Odds** or **Loops** highlights |
| `⌘Z` / `⇧⌘Z` | Undo / Redo edits, deletes, forks, and bookmarks |
| `K` / `H` | Bookmark current turn / Focus subtree in Map |
| `⌘K` / `/` | Command Palette — search passages, jump to bookmarks, switch themes |
| `Esc` | Stop generating, close popovers, or return to **Write** |

Right-click (or long-press on touchscreens) any branch card or Map bar for quick actions including copying the full story path, bookmarking, focusing a subtree, or deleting a branch.

---

## Under the Hood

For anyone curious about how it's built:

- **Backend (`backend/`)**: FastAPI + Server-Sent Events with a capability-driven engine seam (`params.py`, `server.py`), SQLite WAL persistence (`store.py`) with incremental node `PATCH` saves, non-SSE GZip compression, and client-disconnect cancellation across prefill chunks. On Apple Silicon, `engine.py` runs native MLX on a dedicated GPU thread with batched parallel sibling generation, a memory-bounded (`2 GiB`) LRU prefix-shared KV & convolutional state cache, lossless raw token streaming, calibrated Simulators defaults (`T = 1.0`, `Min-P = 0.02`), and per-token Pass 1 → Pass 3 KL divergence & contrastive loop steering. On any other platform or model server, `engine_openai.py` speaks stdlib HTTP/SSE `/v1/completions` with zero native build dependencies.
- **Frontend (`frontend/`)**: React 19 + TypeScript + Vite. Unified `d3-flextree` (Van der Ploeg variable-height tidy tree) SVG Map with consistent pan/zoom and drag-vs-click disambiguation at every width, capability-driven progressive disclosure, serialized incremental saves, 40-step Undo/Redo history, optional subtle Web Audio feedback, and 6 semantic CSS themes.
- **Testing & CI**: Fast boundary tests in `backend/tests/` (`python -m unittest discover -s backend/tests -v`, 21 tests in ~2s) verify static-file containment, SQLite CRUD & incremental `PATCH` / legacy JSON migration, capability gating, scale-invariant `Natural`/`Fork`/`Exact` pacing, SSE streaming, the OpenAI HTTP/SSE engine against a local mock server, and MLX batched prefix-cache & exact multi-pass logprob invariants. On the frontend, `cd frontend && npm run e2e` runs a 25-probe Playwright video & physics suite (`--only map` for ~4s targeted loops) and `npm run e2e:properties` runs adversarial tree-geometry & EQ conservation falsifiers; see [docs/CONFIDENCE_LEDGER.md](docs/CONFIDENCE_LEDGER.md) for what is verified vs. hardware-untested.

---

## License

[MIT](LICENSE)
