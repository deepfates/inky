# Inky

**Write with a base model, not a chatbot.**

Inky is a fast, local branching writing app for Apple Silicon Macs and NVIDIA-equipped Windows/Linux PCs, built for Thinking Machines Lab's [`Inkling-2-Mini-Base`](https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base).

Instead of chatting back and forth with an assistant, you write a few lines, generate several continuations at once, click any word to explore what the model almost said, and navigate your whole draft as a living tree. Everything runs locally on your machine—no API keys, no rate limits, and nothing leaves your computer.

![Inky in Braun theme showing the vertical tree map, continuous writing column, docked parallel branches, and lookahead preview](docs/screenshots/hero-braun.png)

---

## Why Inky?

- **Base models are a different creative instrument.** Chat models are trained to sound like polite assistants. Base models just continue whatever voice, genre, world, or structure you give them—making them sharper, stranger, and far more fun to write with when you have an interface built for branching instead of a chat box.
- **Built to let you see inside a looped model.** `Inkling-2-Mini-Base` runs its middle layers in a **3× loop** before picking each word—essentially refining its predictions internally before committing to text. Inky surfaces that loop directly: you can watch uncertainty drop across passes, highlight words where looping changed the model's mind, or compare 1, 2, 3, and 4 passes side-by-side on the exact same prompt.
- **Fast enough to stay in flow.** Runs natively on Apple Silicon via [MLX](https://github.com/ml-explore/mlx), generating 4 parallel branches at once (~70–85 tokens/sec total on an M4 Max) while reusing cached prefixes as you explore and backtrack. On Windows and Linux, the same features run on NVIDIA GPUs via [llama.cpp](https://github.com/ggml-org/llama.cpp) and a quantized GGUF build (~40 tokens/sec total for 4 branches on a 12 GB RTX 3060).

---

## What You Can Do

### Write, branch, and backtrack effortlessly
Press `⌘↵` (`Ctrl+Enter` on Windows/Linux) anywhere to generate 4 parallel continuations. They appear side-by-side in the bottom **Branches** tray—mirroring the vertical **Map** on the left 1:1. Use `←` / `→` to scan branches, `↓` to step into one, and `↑` to climb back up without ever losing an earlier path.

### Click any word to fork history
Curious where the story would have gone if the model had picked a different word? Click any generated word to see the top runners-up with their probabilities and split off a new branch from that exact spot. Turn on **Odds** or **Loops** highlighting (or hold `⌥ Option` to peek) to spot surprising words or moments where 3× looping shifted the choice.

### Preview what's coming with Lookahead
Open the **Lookahead** panel (`]`) to see the most likely next phrases before you generate. Hover any candidate to preview it directly inline in your draft—zero layout jumping—and click to branch from it.

### Peek inside the loop (`Inspect`)
Switch to **Inspect** (`I`) to explore a multi-step next-word **Probability Tree**, watch entropy drop across **Pass 1 → Pass 2 → Pass 3**, dial **Loop Strength** up or down, or run a live 4-lane **Compare Loop Passes** race (`1×` vs `2×` vs `3×` vs `4×`).

![Inky Inspect view comparing the Probability Tree, Loop Passes 1 to 3, and 4-lane Compare Loop Passes](docs/screenshots/inspect-loops.png)

### Six distinct visual themes
Switch themes anytime from the top bar or `⌘K`: **Braun** *(industrial hardware)*, **Paper** *(warm letterpress)*, **HyperCard** *(1-bit Classic Mac)*, **Blueprint** *(architectural cyanotype)*, **Phosphor** *(green CRT terminal)*, and **NERV** *(tactical dark HUD)*.

| Paper *(with Odds highlighting)* | Blueprint *(Architectural Cyanotype)* |
| :---: | :---: |
| ![Inky in Paper theme with Odds word highlighting and uncertainty sparkline](docs/screenshots/theme-paper.png) | ![Inky in Blueprint theme with inline lookahead preview](docs/screenshots/theme-blueprint.png) |

| HyperCard *(1-Bit Classic Mac)* | Mobile Thin Client *(iPhone 390×844)* |
| :---: | :---: |
| ![Inky in HyperCard 1-bit Classic Mac theme](docs/screenshots/theme-hypercard.png) | <img src="docs/screenshots/mobile-braun.png" width="320" alt="Inky mobile view on a 390x844 phone screen" /> |

### Write from your iPad or phone
Run the model on your computer and open Inky from an iPad or iPhone over local Wi-Fi or Tailscale with `./start.sh --network` (`.\start.ps1 --network` on Windows). On smaller screens, Inky adapts into a thumb-friendly layout with swipeable branch cards, tap-to-fork bottom sheets, a pinch-zoom vertical Map, and iOS "Add to Home Screen" support.

---

## Getting Started

### Requirements

**macOS (MLX)**
- **Apple Silicon Mac** (M1/M2/M3/M4)
- **32 GB+ unified memory recommended** (`Inkling-2-Mini-Base` uses ~18–19 GB in memory)

**Windows / Linux (llama.cpp)**
- **NVIDIA GPU with 12 GB+ VRAM** recommended (runs on CPU alone, slowly)
- **32 GB+ system RAM** (MoE expert layers that don't fit in VRAM stay in system RAM)
- An up-to-date NVIDIA driver (CUDA 12.4+)

**Everywhere:** **Python 3.11+** and **Node.js 20+**

### Install & Run (macOS)

```bash
git clone https://github.com/deepfates/inky.git
cd inky

# 1. Set up the local MLX backend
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

On first launch, Inky automatically downloads `thinkingmachines/Inkling-2-Mini-Base` (~19.6 GB) from Hugging Face to your local cache. Your documents are saved locally as plain JSON files in `backend/data/trees/` and can be exported or imported anytime from the Documents drawer.

### Install & Run (Windows + NVIDIA)

```powershell
git clone https://github.com/deepfates/inky.git
cd inky

# 1. Set up the local llama.cpp backend
cd backend
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -r requirements.txt
# Fetch the tested CUDA DLL build for the pinned Python bindings
.venv\Scripts\python scripts\setup_llama_cpp.py

# 2. Build the web interface
cd ..\frontend
npm install
npm run build

# 3. Start Inky
cd ..
.\start.ps1
```

On first launch, Inky downloads [`AtomicChat/Inkling-2-Mini-Base-GGUF`](https://huggingface.co/AtomicChat/Inkling-2-Mini-Base-GGUF)'s `Inkling-2-Mini-Base-AD-IQ2_XXS.gguf` (~10.5 GB). With more VRAM, pick a larger quant with `INKLING_GGUF_FILE` (for example `Inkling-2-Mini-Base-AD-Q4_K.gguf`), or point `INKLING_MODEL_ID` at a `.gguf` you already have. Inky measures free VRAM at startup and keeps as many MoE expert layers on the GPU as fit, leaving the rest in system RAM.

**Loop-pass controls:** Runtime pass switching relies on guarded introspection of llama.cpp's private model structure; this is not a supported llama.cpp API and may stop working or be unsafe if that library build changes. Windows enables it only for the pinned, hash-verified Python/DLL pair from the setup script and disables it if the checks fail. Set `INKY_DISABLE_LOOP_PASS_CONTROL=1` to opt out. On Linux, pass switching is off unless `INKY_ENABLE_UNVERIFIED_LOOP_PASS_CONTROL=1` is explicitly set for a build you have independently verified. Without it, Inky uses one fixed pass count and disables cross-pass comparisons.

### Install & Run (Linux + NVIDIA)

Follow the macOS steps, but install the bindings with CUDA enabled (requires the CUDA toolkit):

```bash
CMAKE_ARGS="-DGGML_CUDA=on" pip install -r requirements.txt
```

### Access from an iPad or iPhone (LAN / Tailscale)

```bash
./start.sh --network      # macOS / Linux
.\start.ps1 --network     # Windows
```

This binds to `0.0.0.0:8765` and prints your computer's local network and Tailscale addresses so you can open Inky from another device.

### Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `INKLING_MODEL_ID` | `thinkingmachines/Inkling-2-Mini-Base` (MLX) · `AtomicChat/Inkling-2-Mini-Base-GGUF` (llama.cpp) | Hugging Face model ID or local path (a snapshot for MLX; a `.gguf` file or folder for llama.cpp) |
| `PORT` | `8765` | Server port |
| `HOST` | `127.0.0.1` | Bind address (`0.0.0.0` when using `--network`) |
| `INKY_BACKEND` | `auto` | `mlx` or `llamacpp` (auto: MLX on Apple Silicon, llama.cpp elsewhere) |
| `INKLING_GGUF_FILE` | `Inkling-2-Mini-Base-AD-IQ2_XXS.gguf` | GGUF file to download from the llama.cpp model repo |
| `INKY_N_CPU_MOE` | `auto` | llama.cpp: number of leading layers whose MoE experts stay in system RAM |
| `INKY_N_CTX` | `8192` | llama.cpp: context window (longer documents keep their most recent tokens) |
| `INKY_KV_TYPE` | `q8_0` | llama.cpp: KV cache precision (`q8_0` or `f16`) |
| `INKY_MAX_LOOP_PASSES` | `4` | llama.cpp: highest loop-pass count available to the pass selector and Inspect |
| `INKY_DISABLE_LOOP_PASS_CONTROL` | unset | llama.cpp: disable private-structure loop-pass switching |
| `INKY_ENABLE_UNVERIFIED_LOOP_PASS_CONTROL` | unset | llama.cpp/Linux: explicitly allow private-structure pass switching on a non-Windows build without the verified DLL manifest |
| `LLAMA_CPP_LIB_PATH` | `backend/vendor/llama.cpp` | llama.cpp: folder containing the llama.cpp libraries to use |

---

## Keyboard Shortcuts

On Windows and Linux, use `Ctrl` for `⌘` and `Alt` for `⌥`.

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
| `⌘K` | Command Palette (themes, font, audio, navigation) |
| `Esc` | Stop generating, close popovers, or return to **Write** |

Right-click (or long-press on touchscreens) any branch card or Map bar for quick actions including copying the full story path, bookmarking, focusing a subtree, or deleting a branch.

---

## Under the Hood

For anyone curious about how it's built:

- **Backend (`backend/`)**: FastAPI + Server-Sent Events running on a dedicated single-thread GPU worker. `engine.py` (MLX) implements true batched parallel sibling generation, an LRU prefix-shared KV & convolutional state cache so backtracking and branching skip redundant prefill, lossless raw token streaming, batched multi-token lookahead, and per-token Pass 1 → Pass 3 KL divergence & contrastive loop steering.
- **llama.cpp engine (`backend/engine_llamacpp.py`)**: the same API on top of the llama.cpp C API (via `llama-cpp-python`) for CUDA and CPU. Branches decode as parallel llama.cpp sequences, and cached prefixes are shared between them with `seq_cp`. llama.cpp fixes the loop-pass count at load time, so the model is loaded once with the maximum pass count. Each pass count then gets its own context, sharing the same weights. That keeps Loop Lens, loop deltas, contrastive steering, and the 1×–4× race working on a single copy of the model.
- **Frontend (`frontend/`)**: React 19 + TypeScript + Vite. Resizable persistent splitters, `ResizeObserver`-driven adaptive SVG tree map, 40-step Undo/Redo history, optional subtle Web Audio tactile feedback, and semantic CSS theming across 6 design systems.

---

## License

[MIT](LICENSE)
