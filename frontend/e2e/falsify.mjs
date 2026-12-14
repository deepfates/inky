/**
 * Inky Exhaustive 8-Journey Adversarial Falsification Suite
 *
 * Tests real Chromium across Desktop (1280x800), Tablet (820x900), and Touch
 * Phone (390x780, hasTouch: true) under both MLX Looped and HTTP Standard
 * capability profiles, including a 60-node stress tree.
 *
 * Captures:
 *  - Quantitative physics, camera, layout-shift, touch-target, z-index, focus,
 *    rAF jank, and HTTP/SSE invariants across 8 end-to-end user journeys.
 *  - Real WebM gesture videos + ffmpeg contact-sheet filmstrips for visual
 *    inspection of intermediate motion frames.
 *
 * Usage:
 *   node e2e/falsify.mjs [--out /path/to/dir] [--allow-fail]
 */

import { chromium } from "playwright";
import { spawn, execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const FRONTEND_DIR = path.resolve(__dirname, "..");

const args = process.argv.slice(2);
const outIdx = args.indexOf("--out");
const OUT_DIR =
  outIdx >= 0 && args[outIdx + 1]
    ? path.resolve(args[outIdx + 1])
    : path.join(__dirname, "out");
const onlyIdx = args.indexOf("--only");
const ONLY = onlyIdx >= 0 && args[onlyIdx + 1] ? args[onlyIdx + 1].toLowerCase() : null;
const RECORD_VIDEO = args.includes("--video") || (!ONLY && !args.includes("--no-video"));
const SNAP = args.includes("--snap");
const ALLOW_FAIL = args.includes("--allow-fail");
const PORT = 4174;
const BASE_URL = `http://127.0.0.1:${PORT}`;
const shouldRun = (area) => !ONLY || ONLY.split(",").includes(area);

fs.mkdirSync(OUT_DIR, { recursive: true });

function findChromiumExecutable() {
  try {
    const def = chromium.executablePath();
    if (def && fs.existsSync(def)) return def;
  } catch {
    // fall through
  }
  const cacheDir = path.join(process.env.HOME || "", "Library/Caches/ms-playwright");
  if (fs.existsSync(cacheDir)) {
    const dirs = fs
      .readdirSync(cacheDir)
      .filter((d) => d.startsWith("chromium-"))
      .sort()
      .reverse();
    for (const d of dirs) {
      const candidates = [
        path.join(cacheDir, d, "chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing"),
        path.join(cacheDir, d, "chrome-mac/Chromium.app/Contents/MacOS/Chromium"),
        path.join(cacheDir, d, "chrome-linux/chrome"),
      ];
      for (const c of candidates) {
        if (fs.existsSync(c)) return c;
      }
    }
  }
  return undefined;
}

function tok(id, text, prob, entropy, extra = {}) {
  return {
    tokenId: id,
    text,
    tokenStr: text,
    logprob: Math.log(Math.max(1e-5, prob)),
    prob,
    entropy,
    topK: [
      { id, text, logprob: Math.log(Math.max(1e-5, prob)), prob },
      { id: id + 1000, text: " lantern", logprob: Math.log(0.22), prob: 0.22 },
      { id: id + 2000, text: " compass", logprob: Math.log(0.11), prob: 0.11 },
      { id: id + 3000, text: " bell", logprob: Math.log(0.06), prob: 0.06 },
    ],
    ...extra,
  };
}

function buildStressTree(nodeTarget = 60) {
  const rootTokens = [];
  const t1Tokens = [
    tok(10, " the", 0.78, 1.1, { klBits: 0.05, p1Prob: 0.74, top1Changed: false }),
    tok(11, " harbor", 0.41, 2.8, { klBits: 0.45, p1Prob: 0.29, top1Changed: false }),
    tok(12, " fog", 0.62, 1.9, { klBits: 0.15, p1Prob: 0.58, top1Changed: false }),
    tok(13, " swallowed", 0.14, 4.9, { klBits: 1.95, p1Prob: 0.04, top1Changed: true, p1Top1: " hid", p3Top1: " swallowed" }),
    tok(14, " every", 0.52, 2.3, { klBits: 0.2, p1Prob: 0.49, top1Changed: false }),
    tok(15, " bell", 0.19, 4.4, { klBits: 1.45, p1Prob: 0.07, top1Changed: true, p1Top1: " sound", p3Top1: " bell" }),
    tok(16, " along", 0.69, 1.5, { klBits: 0.12, p1Prob: 0.65, top1Changed: false }),
    tok(17, " the", 0.91, 0.4, { klBits: 0.02, p1Prob: 0.9, probDelta: 0.01, top1Changed: false }),
    tok(18, " break", 0.24, 3.9, { klBits: 2.1, p1Prob: 0.03, probDelta: 0.21, top1Changed: true, p1Top1: " sea", p3Top1: " wall" }),
    tok(19, "water.", 0.99, 0.05, { klBits: 0.02, p1Prob: 0.98, probDelta: 0.01, top1Changed: false }),
  ];

  const nodes = {
    n_root: {
      id: "n_root",
      parentId: null,
      children: ["n_t1_a", "n_t1_b", "n_t1_c"],
      text: "At half past four, before the first watch-bell could ring,",
      tokens: rootTokens,
      source: "human",
      createdAt: 1700000000,
    },
    n_t1_a: {
      id: "n_t1_a",
      parentId: "n_root",
      children: ["n_t2_1", "n_t2_2", "n_t2_3", "n_t2_4"],
      text: t1Tokens.map((t) => t.text).join(""),
      tokens: t1Tokens,
      source: "model",
      createdAt: 1700000100,
      bookmarked: true,
      meta: { modelId: "fixture/Inkling-2-Mini-Base", numPasses: 3, loopDiffComputed: true },
    },
    n_t1_b: {
      id: "n_t1_b",
      parentId: "n_root",
      children: ["n_voss_1"],
      text: " the salt-glass window rattled twice against its iron latch while Dr. Ellison listened.",
      tokens: [tok(30, " the", 0.8, 1.0), tok(31, " salt-glass", 0.15, 4.8), tok(32, " window", 0.6, 1.9)],
      source: "model",
      createdAt: 1700000101,
      meta: { modelId: "fixture/Inkling-2-Mini-Base", numPasses: 3 },
    },
    n_t1_c: {
      id: "n_t1_c",
      parentId: "n_root",
      children: [],
      text: " someone slid a folded linen chart beneath the boathouse door.",
      tokens: [tok(40, " someone", 0.21, 4.1), tok(41, " slid", 0.35, 3.1)],
      source: "fork",
      createdAt: 1700000102,
      meta: { forcedToken: " someone", numPasses: 3 },
    },
    n_voss_1: {
      id: "n_voss_1",
      parentId: "n_t1_b",
      children: [],
      text: " Captain Voss recorded the phantom anchorage in the harbor ledger dated 1847.",
      tokens: [tok(45, " Captain", 0.4, 2.5), tok(46, " Voss", 0.12, 5.1)],
      source: "model",
      createdAt: 1700000150,
      bookmarked: true,
    },
    n_t2_1: {
      id: "n_t2_1",
      parentId: "n_t1_a",
      children: ["n_t3_1"],
      text: " She pressed her ear to the cedar planks and counted seven slow ticks from the cistern.",
      tokens: [tok(50, " She", 0.6, 1.8), tok(51, " pressed", 0.32, 3.1), tok(52, " her", 0.88, 0.5)],
      source: "model",
      createdAt: 1700000200,
    },
    n_t2_2: {
      id: "n_t2_2",
      parentId: "n_t1_a",
      children: [],
      text: " Downstream, a ferry answered once and went dark.<|endoftext|>",
      tokens: [tok(60, " Downstream,", 0.18, 4.5), tok(61, " dark.", 0.55, 2.1), tok(62, "<|endoftext|>", 0.88, 0.6)],
      source: "model",
      createdAt: 1700000201,
    },
    n_t2_3: {
      id: "n_t2_3",
      parentId: "n_t1_a",
      children: [],
      text: " Inside the ledger, yesterday's ink was still wet.",
      tokens: [tok(70, " Inside", 0.37, 3.0), tok(71, " the", 0.9, 0.4)],
      source: "model",
      createdAt: 1700000202,
    },
    n_t2_4: {
      id: "n_t2_4",
      parentId: "n_t1_a",
      children: [],
      text: " I reached for the brass key hanging above the barometer.",
      tokens: [],
      source: "human",
      createdAt: 1700000203,
    },
    n_t3_1: {
      id: "n_t3_1",
      parentId: "n_t2_1",
      children: [],
      text: " Between the sixth and seventh tick, the floorboards warmed beneath the lantern.",
      tokens: [tok(90, " Between", 0.25, 3.9), tok(91, " the", 0.9, 0.4)],
      source: "model",
      createdAt: 1700000300,
    },
  };

  // Fill up to nodeTarget nodes for stress testing Map, search, and layout
  const frontier = ["n_t3_1", "n_t2_2", "n_t2_3", "n_voss_1"];
  let seq = 100;
  while (Object.keys(nodes).length < nodeTarget) {
    const pid = frontier.shift();
    if (!pid) break;
    const fan = 2;
    for (let k = 0; k < fan && Object.keys(nodes).length < nodeTarget; k++) {
      const id = `n_stress_${seq++}`;
      nodes[id] = {
        id,
        parentId: pid,
        children: [],
        text: ` Stress branch ${seq} traced the brass meridian past buoy ${k + 1}.`,
        tokens: [
          tok(seq * 10, ` Stress`, 0.45, 2.5),
          tok(seq * 10 + 1, ` branch`, 0.35, 3.0),
          tok(seq * 10 + 2, ` ${seq}.`, 0.18, 4.2),
        ],
        source: k === 1 && seq % 5 === 0 ? "human" : "model",
        createdAt: 1700000300 + seq,
        bookmarked: seq === 120,
      };
      if (nodes[id].source === "human") nodes[id].tokens = [];
      nodes[pid].children.push(id);
      frontier.push(id);
    }
  }

  return {
    id: "e2e_stress_tree",
    title: "The Brass Meridian",
    createdAt: 1700000000,
    updatedAt: 1700000500,
    rootId: "n_root",
    activeNodeId: "n_t1_a",
    nodes,
  };
}

const MOCK_CONE = {
  promptTokens: 34,
  cachedTokens: 34,
  elapsedMs: 42,
  numPasses: 3,
  entropy: 0.2,
  expansions: 8,
  children: [
    {
      tokenId: 500,
      text: " ",
      prob: 0.97,
      logprob: Math.log(0.97),
      cumProb: 0.97,
      entropy: 0.2,
      children: [
        {
          tokenId: 501,
          text: "captain",
          prob: 0.94,
          logprob: Math.log(0.94),
          cumProb: 0.91,
          entropy: 0.4,
          children: [
            {
              tokenId: 502,
              text: "'s",
              prob: 0.92,
              logprob: Math.log(0.92),
              cumProb: 0.84,
              entropy: 2.6,
              children: [
                { tokenId: 510, text: " cabin", prob: 0.44, logprob: Math.log(0.44), cumProb: 0.37, entropy: 2.1, children: [] },
                { tokenId: 511, text: " logbook", prob: 0.31, logprob: Math.log(0.31), cumProb: 0.26, entropy: 2.3, children: [] },
                { tokenId: 512, text: " compass", prob: 0.16, logprob: Math.log(0.16), cumProb: 0.13, entropy: 2.8, children: [] },
              ],
            },
          ],
        },
      ],
    },
  ],
};

const MOCK_PROBE_LOOPED = {
  promptTokens: 34,
  totalMs: 65,
  passes: [
    {
      numPasses: 1,
      prefillMs: 20,
      entropy: 3.1,
      topK: [
        { id: 601, text: " The", prob: 0.34, logprob: Math.log(0.34) },
        { id: 602, text: " She", prob: 0.22, logprob: Math.log(0.22) },
        { id: 603, text: " Somewhere", prob: 0.14, logprob: Math.log(0.14) },
        { id: 604, text: " Beneath", prob: 0.08, logprob: Math.log(0.08) },
        { id: 605, text: " A", prob: 0.07, logprob: Math.log(0.07) },
        { id: 606, text: " Downstairs", prob: 0.04, logprob: Math.log(0.04) },
      ],
    },
    {
      numPasses: 2,
      prefillMs: 22,
      entropy: 2.4,
      topK: [
        { id: 602, text: " She", prob: 0.32, logprob: Math.log(0.32) },
        { id: 601, text: " The", prob: 0.24, logprob: Math.log(0.24) },
        { id: 603, text: " Somewhere", prob: 0.19, logprob: Math.log(0.19) },
        { id: 604, text: " Beneath", prob: 0.12, logprob: Math.log(0.12) },
        { id: 606, text: " Downstairs", prob: 0.06, logprob: Math.log(0.06) },
        { id: 605, text: " A", prob: 0.04, logprob: Math.log(0.04) },
      ],
    },
    {
      numPasses: 3,
      prefillMs: 23,
      entropy: 1.9,
      topK: [
        { id: 602, text: " She", prob: 0.41, logprob: Math.log(0.41) },
        { id: 604, text: " Beneath", prob: 0.23, logprob: Math.log(0.23) },
        { id: 603, text: " Somewhere", prob: 0.18, logprob: Math.log(0.18) },
        { id: 601, text: " The", prob: 0.09, logprob: Math.log(0.09) },
        { id: 606, text: " Downstairs", prob: 0.06, logprob: Math.log(0.06) },
        { id: 605, text: " A", prob: 0.02, logprob: Math.log(0.02) },
      ],
    },
  ],
};

const MOCK_PROBE_HTTP = {
  promptTokens: 34,
  prefillMs: 28,
  numPasses: 1,
  entropy: 2.4,
  topK: MOCK_PROBE_LOOPED.passes[2].topK,
};

async function attachMockApi(page, options = {}) {
  const loopControl = options.loopControl ?? true;
  const statusOverride = options.statusOverride ?? null;
  const treesMap = new Map();
  const primary = buildStressTree(options.nodeCount ?? 60);
  treesMap.set(primary.id, primary);
  const badApiCalls = [];
  const generatePayloads = [];

  await page.route("**/api/**", async (route) => {
    const req = route.request();
    const url = new URL(req.url());
    const p = url.pathname;

    if (p === "/api/status") {
      return route.fulfill({
        json: statusOverride ?? {
          status: "ready",
          error: null,
          modelId: loopControl ? "fixture/Inkling-2-Mini-Base" : "llama-3.1-8b-base",
          backend: loopControl ? "mlx" : "openai-http",
          apiBase: loopControl ? undefined : "http://127.0.0.1:8080/v1",
          capabilities: {
            logprobs: true,
            loopControl,
            forcedFirstToken: loopControl,
            prefixCache: loopControl,
          },
          loadSeconds: 0.8,
          defaultNumPasses: loopControl ? 3 : 1,
          activeMemoryGb: loopControl ? 18.4 : 0,
          peakMemoryGb: loopControl ? 19.1 : 0,
          prefixCacheEntries: loopControl ? 4 : 0,
          prefixCacheMb: loopControl ? 42.0 : 0,
          batchedDecode: true,
        },
      });
    }
    if (p === "/api/trees" && req.method() === "GET") {
      const summaries = Array.from(treesMap.values()).map((t) => ({
        id: t.id,
        title: t.title,
        nodeCount: Object.keys(t.nodes).length,
        preview: t.nodes[t.rootId]?.text || "",
        createdAt: t.createdAt,
        updatedAt: t.updatedAt,
      }));
      return route.fulfill({ json: { trees: summaries, initialTreeId: primary.id } });
    }
    if (p === "/api/trees" && req.method() === "POST") {
      const body = JSON.parse(req.postData() || "{}");
      const id = `tree_${Math.random().toString(36).slice(2, 8)}`;
      const rootId = `node_root_${id}`;
      const created = {
        id,
        title: body.title || "Untitled",
        createdAt: Date.now() / 1000,
        updatedAt: Date.now() / 1000,
        rootId,
        activeNodeId: rootId,
        nodes: {
          [rootId]: {
            id: rootId,
            parentId: null,
            children: [],
            text: body.rootText || "",
            tokens: [],
            source: "human",
            createdAt: Date.now() / 1000,
          },
        },
      };
      treesMap.set(id, created);
      return route.fulfill({ json: created });
    }
    if (p.startsWith("/api/trees/")) {
      const id = p.split("/").pop();
      if (req.method() === "GET") {
        const t = treesMap.get(id);
        return t ? route.fulfill({ json: t }) : route.fulfill({ status: 404, json: { detail: "Not found" } });
      }
      if (req.method() === "PUT") {
        const body = JSON.parse(req.postData() || "{}");
        treesMap.set(id, body);
        return route.fulfill({ json: body });
      }
      if (req.method() === "PATCH") {
        const body = JSON.parse(req.postData() || "{}");
        const cur = treesMap.get(id);
        if (!cur) return route.fulfill({ status: 404, json: { detail: "Not found" } });
        if (body.title !== undefined) cur.title = body.title;
        if (body.activeNodeId !== undefined) cur.activeNodeId = body.activeNodeId;
        for (const nid of body.deleteNodeIds || []) delete cur.nodes[nid];
        for (const nd of body.upsertNodes || []) if (nd?.id) cur.nodes[nd.id] = nd;
        cur.updatedAt = Date.now() / 1000;
        return route.fulfill({
          json: {
            id: cur.id,
            title: cur.title,
            activeNodeId: cur.activeNodeId,
            nodeCount: Object.keys(cur.nodes).length,
            updatedAt: cur.updatedAt,
          },
        });
      }
      if (req.method() === "DELETE") {
        treesMap.delete(id);
        return route.fulfill({ json: { deleted: id } });
      }
    }
    if (p === "/api/cone") {
      return route.fulfill({ json: MOCK_CONE });
    }
    if (p === "/api/probe") {
      return route.fulfill({ json: loopControl ? MOCK_PROBE_LOOPED : MOCK_PROBE_HTTP });
    }
    if (p === "/api/loop-diff") {
      if (!loopControl) {
        badApiCalls.push("POST /api/loop-diff called when loopControl=false");
        return route.fulfill({ status: 400, json: { detail: "Not supported" } });
      }
      const body = JSON.parse(req.postData() || "{}");
      return route.fulfill({
        json: {
          elapsedMs: 18,
          tokens: (body.tokenIds || []).map((tid, idx) => ({
            tokenId: tid,
            klBits: idx % 3 === 0 ? 1.6 : 0.1,
            p1Prob: 0.2,
            p3Prob: 0.5,
            probDelta: 0.3,
            top1Changed: idx % 3 === 0,
            p1Top1: " old",
            p3Top1: " new",
          })),
        },
      });
    }
    if (p === "/api/horizon") {
      return route.fulfill({
        json: {
          promptTokens: 34,
          cachedTokens: 34,
          elapsedMs: 32,
          numPasses: loopControl ? 3 : 1,
          entropy: 2.1,
          klBits: loopControl ? 0.5 : null,
          items: [
            {
              tokenId: 602,
              tokenStr: " She",
              prob: 0.41,
              logprob: Math.log(0.41),
              p1Prob: loopControl ? 0.22 : null,
              loopDelta: loopControl ? 0.19 : null,
              preview: " She knelt beside the trapdoor and listened.",
              continuation: " knelt beside the trapdoor and listened.",
              tokenIds: [602],
            },
            {
              tokenId: 604,
              tokenStr: " Beneath",
              prob: 0.23,
              logprob: Math.log(0.23),
              p1Prob: loopControl ? 0.08 : null,
              loopDelta: loopControl ? 0.15 : null,
              preview: " Beneath the floorboards, a brass bell chimed.",
              continuation: " the floorboards, a brass bell chimed.",
              tokenIds: [604],
            },
          ],
        },
      });
    }
    if (p === "/api/generate") {
      const body = JSON.parse(req.postData() || "{}");
      generatePayloads.push(body);
      if (body.mode === "loop_race" && !loopControl) {
        badApiCalls.push("POST /api/generate loop_race called when loopControl=false");
        return route.fulfill({ status: 400, json: { detail: "Not supported" } });
      }
      const n = body.n || 2;
      const firstText = body.forcedFirstTokenText || " Slowly,";
      const sse = [
        `event: meta\ndata: ${JSON.stringify({ promptTokens: 34, cachedTokens: 30, prefillMs: 12, n, numPasses: body.numPasses || 3 })}\n\n`,
        `event: step\ndata: ${JSON.stringify({
          step: 0,
          items: Array.from({ length: n }, (_, bi) => ({
            branchIndex: bi,
            tokenId: 700 + bi,
            text: firstText,
            tokenStr: firstText,
            logprob: -0.5,
            prob: 0.6,
            entropy: 1.5,
            topK: [{ id: 700 + bi, text: firstText, logprob: -0.5, prob: 0.6 }],
            finished: false,
            finishReason: null,
          })),
        })}\n\n`,
        `event: step\ndata: ${JSON.stringify({
          step: 1,
          items: Array.from({ length: n }, (_, bi) => ({
            branchIndex: bi,
            tokenId: 800 + bi,
            text: " the tide turned.",
            tokenStr: " the tide turned.",
            logprob: -0.3,
            prob: 0.74,
            entropy: 1.1,
            topK: [{ id: 800 + bi, text: " the tide turned.", logprob: -0.3, prob: 0.74 }],
            finished: true,
            finishReason: body.stopMode === "fork" ? "fork" : body.stopMode === "natural" ? "natural" : "length",
          })),
        })}\n\n`,
        `event: done\ndata: ${JSON.stringify({ totalTokens: n * 2, tokensPerSec: 82.0, elapsedSec: 0.08, batched: true, cancelled: false })}\n\n`,
      ].join("");
      return route.fulfill({
        status: 200,
        headers: { "Content-Type": "text/event-stream" },
        body: sse,
      });
    }
    return route.fulfill({ status: 404, json: { detail: "mock 404" } });
  });

  return { badApiCalls, generatePayloads };
}

function makeFilmstrip(videoPath, outPng) {
  try {
    execFileSync(
      "ffmpeg",
      ["-y", "-i", videoPath, "-vf", "fps=3,scale=360:-1,tile=5x2", "-frames:v", "1", outPng],
      { stdio: "ignore" }
    );
    return fs.existsSync(outPng);
  } catch {
    return false;
  }
}

function parseTransform(matrixOrStr) {
  const m = /matrix\(([^)]+)\)/.exec(matrixOrStr || "");
  if (!m) return null;
  const parts = m[1].split(",").map((s) => Number(s.trim()));
  if (parts.length !== 6 || parts.some(Number.isNaN)) return null;
  return { scale: parts[0], tx: parts[4], ty: parts[5] };
}

async function waitForServer(url, timeoutMs = 8000) {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    try {
      const r = await fetch(url);
      if (r.ok) return;
    } catch {
      // retry
    }
    await new Promise((r) => setTimeout(r, 150));
  }
  throw new Error(`Preview server did not start at ${url}`);
}

async function main() {
  const preview = spawn("npx", ["vite", "preview", "--host", "127.0.0.1", "--port", String(PORT), "--strictPort"], {
    cwd: FRONTEND_DIR,
    stdio: "ignore",
  });

  const results = [];
  const record = (journey, name, pass, detail) => {
    results.push({ journey, name, pass, detail });
    console.log(`${pass ? "PASS" : "FAIL"}  [${journey}] ${name} — ${detail}`);
  };

  let browser;
  try {
    await waitForServer(BASE_URL);
    const executablePath = findChromiumExecutable();
    browser = await chromium.launch({ executablePath, headless: true });

    // =========================================================================
    // DESKTOP 1280x800 (MLX Looped, 60-node stress tree) — Journeys 1,2,3,5,6,7,8
    // =========================================================================
    const runDesktop = shouldRun("write") || shouldRun("map") || shouldRun("inspect") || shouldRun("scale");
    if (runDesktop) {
    const deskCtx = await browser.newContext({
      viewport: { width: 1280, height: 800 },
      ...(RECORD_VIDEO ? { recordVideo: { dir: OUT_DIR, size: { width: 1280, height: 800 } } } : {}),
    });
    const deskPage = await deskCtx.newPage();
    const deskErrors = [];
    deskPage.on("pageerror", (e) => deskErrors.push(e.message));
    deskPage.on("console", (msg) => {
      if (msg.type() === "error") deskErrors.push(msg.text());
    });
    const deskApi = await attachMockApi(deskPage, { loopControl: true, nodeCount: 60 });
    await deskPage.goto(BASE_URL, { waitUntil: "networkidle" });
    await deskPage.waitForSelector(".loom-spine");

    if (shouldRun("write")) {
    // --- Journey 2: Core Writing, Multiline Add, Stream, Undo/Redo ---
    await deskPage.locator("button", { hasText: "Add text" }).click();
    const appendArea = deskPage.locator(".inline-textarea");
    await appendArea.fill("Line one.\nLine two steering.");
    await deskPage.locator("button", { hasText: "Add turn" }).click();
    await deskPage.waitForTimeout(120);
    const turnLabelAfterAdd = await deskPage.locator(".whisper-turn-label").innerText();
    await deskPage.keyboard.press("Meta+z");
    await deskPage.waitForTimeout(120);
    const turnLabelAfterUndo = await deskPage.locator(".whisper-turn-label").innerText();
    record(
      "J2-Write",
      "multiline-add-turn-and-undo",
      turnLabelAfterAdd === "Turn 2" && turnLabelAfterUndo === "Turn 1",
      `afterAdd=${turnLabelAfterAdd}, afterUndo=${turnLabelAfterUndo}`
    );

    // Trigger Branch generation and inspect payload
    await deskPage.locator(".sampler-compact .btn-primary").click();
    await deskPage.waitForTimeout(260);
    const genCalled = deskApi.generatePayloads.length > 0;
    record(
      "J2-Write",
      "parallel-branch-stream-and-save",
      genCalled,
      `generateCalls=${deskApi.generatePayloads.length}, stopMode=${deskApi.generatePayloads[0]?.stopMode ?? "none"}`
    );

    // --- Journey 3: Mid-sentence Word Forking & Popover Edge Clamping ---
    const wordSpan = deskPage.locator(".spine-turn.is-active .tok-span").nth(3);
    await wordSpan.click();
    await deskPage.waitForSelector(".token-surgery-popover");
    const popBox = await deskPage.locator(".token-surgery-popover").boundingBox();
    const popInViewport =
      Boolean(popBox) &&
      popBox.x >= 0 &&
      popBox.y >= 0 &&
      popBox.x + popBox.width <= 1280 &&
      popBox.y + popBox.height <= 800;
    record(
      "J3-Fork",
      "alternatives-popover-stays-in-viewport",
      popInViewport,
      popBox ? `rect=(${Math.round(popBox.x)},${Math.round(popBox.y)},${Math.round(popBox.width)}x${Math.round(popBox.height)})` : "missing"
    );
    await deskPage.keyboard.press("Escape");

    // --- Journey 3b: Loops Lens Multi-Subword Click Routing & Honest Pass 1->3 Readout ---
    await deskPage.locator("button", { hasText: /^Loops$/ }).first().click();
    await deskPage.waitForTimeout(120);
    const nestedTokSpans = await deskPage.locator(".spine-turn.is-active .tok-span .tok-span").count();
    const passengerSubword = deskPage.locator(".spine-turn.is-active .tok-span", { hasText: /^water\.$/ }).first();
    await passengerSubword.click();
    await deskPage.waitForSelector(".token-surgery-popover");
    const loopPopCheck = await deskPage.evaluate(() => {
      const p = document.querySelector(".token-surgery-popover");
      const selTok = p?.querySelector(".surgery-selected-tok")?.textContent?.trim() || "";
      const flipText = p?.querySelector(".surgery-loop-flip")?.textContent?.trim() || "";
      const pieces = Array.from(p?.querySelectorAll(".surgery-subword-pill") || []).map((el) => el.textContent?.trim());
      return { selTok, flipText, pieces };
    });
    const routesToDrivingSubword =
      nestedTokSpans === 0 &&
      loopPopCheck.selTok === "␣break" &&
      loopPopCheck.flipText.includes("Pass 1 → 3 on") &&
      loopPopCheck.flipText.includes("sampled ␣break") &&
      loopPopCheck.pieces.length === 2;
    record(
      "J3-Fork",
      "loops-subword-click-routing-and-readout",
      routesToDrivingSubword,
      `nested=${nestedTokSpans}, sel=${loopPopCheck.selTok}, pieces=${loopPopCheck.pieces.length}, flip=${JSON.stringify(loopPopCheck.flipText)}`
    );
    await deskPage.keyboard.press("Escape");
    await deskPage.locator("button", { hasText: /^Off$/ }).first().click();
    await deskPage.waitForTimeout(80);

    // --- Journey 6: Lookahead Hover 0px Layout Shift ---
    await deskPage.keyboard.press("]");
    await deskPage.waitForSelector(".horizon-card");
    const dockBefore = await deskPage.locator(".takes-dock").boundingBox();
    await deskPage.locator(".horizon-card").first().hover();
    await deskPage.waitForTimeout(100);
    const dockDuring = await deskPage.locator(".takes-dock").boundingBox();
    const ghostVisible = await deskPage.locator(".ghost-horizon-inline").isVisible();
    const dockDelta = dockBefore && dockDuring ? Math.abs(dockDuring.y - dockBefore.y) : 999;
    record(
      "J6-Lookahead",
      "lookahead-hover-zero-layout-shift",
      ghostVisible && dockDelta < 1,
      `ghostVisible=${ghostVisible}, dockDeltaY=${dockDelta.toFixed(1)}px`
    );
    await deskPage.keyboard.press("]");
    } // end shouldRun("write")

    if (shouldRun("map")) {
    // --- Journey 5a: Sidebar Map (176px) must be pannable & zoomable with ZERO 250px cliff! ---
    const sideVp = await deskPage.locator(".vmap-shell.is-compact .vmap-viewport").boundingBox();
    const sideBefore = parseTransform(
      await deskPage.locator(".vmap-shell.is-compact .vmap-world").evaluate((el) => getComputedStyle(el).transform)
    );
    if (SNAP && sideVp) {
      await deskPage.screenshot({ path: path.join(OUT_DIR, "map-sidebar-176.png") });
    }
    let sidePanMoved = 0;
    let sideZoomRatio = 1;
    if (sideVp && sideBefore) {
      await deskPage.mouse.move(sideVp.x + sideVp.width * 0.5, sideVp.y + sideVp.height * 0.5);
      await deskPage.mouse.down();
      await deskPage.mouse.move(sideVp.x + sideVp.width * 0.5 + 32, sideVp.y + sideVp.height * 0.5 + 48, { steps: 6 });
      await deskPage.mouse.up();
      const sideAfterPan = parseTransform(
        await deskPage.locator(".vmap-shell.is-compact .vmap-world").evaluate((el) => getComputedStyle(el).transform)
      );
      sidePanMoved = sideAfterPan ? Math.hypot(sideAfterPan.tx - sideBefore.tx, sideAfterPan.ty - sideBefore.ty) : 0;

      await deskPage.evaluate(({ cx, cy }) => {
        const vp = document.querySelector(".vmap-shell.is-compact .vmap-viewport");
        vp?.dispatchEvent(
          new WheelEvent("wheel", { bubbles: true, cancelable: true, clientX: cx, clientY: cy, deltaY: -100, ctrlKey: true })
        );
      }, { cx: sideVp.x + sideVp.width * 0.5, cy: sideVp.y + sideVp.height * 0.5 });
      await deskPage.waitForTimeout(30);
      const sideAfterZoom = parseTransform(
        await deskPage.locator(".vmap-shell.is-compact .vmap-world").evaluate((el) => getComputedStyle(el).transform)
      );
      sideZoomRatio = sideAfterZoom && sideAfterPan ? sideAfterZoom.scale / sideAfterPan.scale : 1;
    }
    record(
      "J5-Map",
      "sidebar-map-always-pannable-and-zoomable",
      sidePanMoved > 25 && sideZoomRatio > 1.05,
      `sideW=${Math.round(sideVp?.width ?? 0)}px, panMoved=${sidePanMoved.toFixed(1)}px, zoomRatio=${sideZoomRatio.toFixed(2)}x`
    );

    // --- Journey 5b: Full Map Camera Stability, Trackpad Pan vs Pinch-Zoom & Drag-on-Node ---
    await deskPage.keyboard.press("m");
    await deskPage.waitForSelector(".vmap-shell.is-full .vmap-world");
    await deskPage.waitForTimeout(300);

    const vpBox = await deskPage.locator(".vmap-viewport").boundingBox();
    const mx = vpBox.x + vpBox.width * 0.55;
    const my = vpBox.y + vpBox.height * 0.42;
    const localMx = mx - vpBox.x;
    const localMy = my - vpBox.y;

    const beforeZoom = await deskPage.locator(".vmap-world").evaluate((el) => {
      const cs = getComputedStyle(el);
      return { transform: cs.transform, dur: cs.transitionDuration };
    });
    const t0 = parseTransform(beforeZoom.transform);
    const worldBefore = {
      wx: (localMx - t0.tx) / t0.scale,
      wy: (localMy - t0.ty) / t0.scale,
    };

    // Ctrl+wheel (trackpad pinch gesture on macOS/Windows) should zoom instantly around pointer!
    await deskPage.mouse.move(mx, my);
    await deskPage.evaluate(({ cx, cy }) => {
      const vp = document.querySelector(".vmap-viewport");
      vp?.dispatchEvent(
        new WheelEvent("wheel", {
          bubbles: true,
          cancelable: true,
          clientX: cx,
          clientY: cy,
          deltaY: -120,
          ctrlKey: true,
        })
      );
    }, { cx: mx, cy: my });
    await deskPage.waitForTimeout(30);
    const duringZoom = await deskPage.locator(".vmap-world").evaluate((el) => {
      const cs = getComputedStyle(el);
      return { transform: cs.transform, dur: cs.transitionDuration };
    });
    const tZoom = parseTransform(duringZoom.transform);
    const worldAfter = {
      wx: (localMx - tZoom.tx) / tZoom.scale,
      wy: (localMy - tZoom.ty) / tZoom.scale,
    };
    const anchorErr = Math.hypot(
      (worldAfter.wx - worldBefore.wx) * tZoom.scale,
      (worldAfter.wy - worldBefore.wy) * tZoom.scale
    );
    const noWheelLag = duringZoom.dur === "0s" || Number.parseFloat(duringZoom.dur) === 0;
    record(
      "J5-Map",
      "pinch-wheel-zoom-instant-and-pointer-anchored",
      noWheelLag && anchorErr < 4 && tZoom.scale > t0.scale * 1.03,
      `dur=${duringZoom.dur}, scale=${t0.scale.toFixed(2)}->${tZoom.scale.toFixed(2)}, anchorErr=${anchorErr.toFixed(1)}px`
    );

    // Drag pan Map by (+140, -70) + measure rAF frame jank during pan
    const rafPromise = deskPage.evaluate(
      () =>
        new Promise((resolve) => {
          const deltas = [];
          let last = performance.now();
          const start = last;
          function step(now) {
            deltas.push(now - last);
            last = now;
            if (now - start < 320) requestAnimationFrame(step);
            else {
              deltas.sort((a, b) => a - b);
              const p95 = deltas[Math.floor(deltas.length * 0.95)] || 0;
              resolve({ count: deltas.length, p95 });
            }
          }
          requestAnimationFrame(step);
        })
    );
    await deskPage.mouse.move(vpBox.x + 120, vpBox.y + 120);
    await deskPage.mouse.down();
    await deskPage.mouse.move(vpBox.x + 260, vpBox.y + 50, { steps: 10 });
    await deskPage.mouse.up();
    const rafStats = await rafPromise;

    const afterPan = parseTransform(
      await deskPage.locator(".vmap-world").evaluate((el) => getComputedStyle(el).transform)
    );
    const panMoved = Math.hypot(afterPan.tx - tZoom.tx, afterPan.ty - tZoom.ty);

    // Click another visible bar node inside the viewport and assert camera stays put!
    const visibleBarIdx = await deskPage.evaluate((vp) => {
      const nodes = Array.from(document.querySelectorAll("[data-bar-node='true']"));
      for (let i = 0; i < nodes.length; i++) {
        const r = nodes[i].getBoundingClientRect();
        if (
          r.width > 0 &&
          r.height > 0 &&
          r.left >= vp.x + 12 &&
          r.right <= vp.x + vp.width - 12 &&
          r.top >= vp.y + 12 &&
          r.bottom <= vp.y + vp.height - 12 &&
          !nodes[i].classList.contains("is-active")
        ) {
          return i;
        }
      }
      return -1;
    }, vpBox);
    const bars = deskPage.locator("[data-bar-node='true']");
    if (visibleBarIdx >= 0) {
      await bars.nth(visibleBarIdx).click();
    } else {
      await bars.first().click({ force: true });
    }
    await deskPage.waitForTimeout(260);
    const afterClick = parseTransform(
      await deskPage.locator(".vmap-world").evaluate((el) => getComputedStyle(el).transform)
    );
    const cameraDrift = Math.hypot(afterClick.tx - afterPan.tx, afterClick.ty - afterPan.ty);
    record(
      "J5-Map",
      "pan-and-no-camera-jump-on-select",
      panMoved > 80 && cameraDrift < 2,
      `panMoved=${panMoved.toFixed(1)}px, driftOnSelect=${cameraDrift.toFixed(1)}px, rAF_p95=${rafStats.p95.toFixed(1)}ms`
    );

    // Check generous hit-pad rect exists on Map nodes
    const hasHitPad = (await deskPage.locator("[data-bar-node='true'] .vmap-hit-pad").count()) > 0;
    record("J5-Map", "generous-invisible-hit-pads-on-map-bars", hasHitPad, `hitPads=${await deskPage.locator(".vmap-hit-pad").count()}`);

    // Verify floating Map toolbar buttons (+ / Fit) respond to real clicks (not stolen by viewport pointer capture!)
    const beforeBtnZoom = parseTransform(
      await deskPage.locator(".vmap-world").evaluate((el) => getComputedStyle(el).transform)
    );
    await deskPage.locator(".tree-controls button").first().click();
    await deskPage.waitForTimeout(260);
    const afterBtnZoom = parseTransform(
      await deskPage.locator(".vmap-world").evaluate((el) => getComputedStyle(el).transform)
    );
    await deskPage.locator(".tree-controls button").last().click();
    await deskPage.waitForTimeout(260);
    const afterBtnFit = parseTransform(
      await deskPage.locator(".vmap-world").evaluate((el) => getComputedStyle(el).transform)
    );
    record(
      "J5-Map",
      "floating-zoom-and-fit-buttons-clickable",
      afterBtnZoom.scale > beforeBtnZoom.scale * 1.1 && afterBtnFit.scale < afterBtnZoom.scale * 0.9,
      `zoomBtn=${beforeBtnZoom.scale.toFixed(2)}->${afterBtnZoom.scale.toFixed(2)}, fitBtn=${afterBtnFit.scale.toFixed(2)}`
    );

    // Fast smooth trackpad vertical scroll (deltaMode=0, deltaY=64) must PAN cleanly, NOT flip into zoom!
    const beforeTrackpad = parseTransform(
      await deskPage.locator(".vmap-world").evaluate((el) => getComputedStyle(el).transform)
    );
    await deskPage.evaluate(({ cx, cy }) => {
      const vp = document.querySelector(".vmap-viewport");
      vp?.dispatchEvent(
        new WheelEvent("wheel", {
          bubbles: true,
          cancelable: true,
          clientX: cx,
          clientY: cy,
          deltaX: 0,
          deltaY: 64,
          deltaMode: 0,
          ctrlKey: false,
          metaKey: false,
        })
      );
    }, { cx: mx, cy: my });
    await deskPage.waitForTimeout(30);
    const afterTrackpad = parseTransform(
      await deskPage.locator(".vmap-world").evaluate((el) => getComputedStyle(el).transform)
    );
    const trackpadScaleDrift = Math.abs(afterTrackpad.scale - beforeTrackpad.scale);
    const trackpadPanY = Math.abs(afterTrackpad.ty - beforeTrackpad.ty);
    record(
      "J5-Map",
      "fast-trackpad-vertical-scroll-pans-not-zooms",
      trackpadScaleDrift < 0.001 && trackpadPanY > 40,
      `scaleDrift=${trackpadScaleDrift.toFixed(3)}, panY=${trackpadPanY.toFixed(1)}px`
    );

    // Zoom in deep (> 1.6x), drag directly ON TOP OF a node bar, and verify:
    // 1) Canvas pans cleanly without selecting/switching the node
    // 2) No unreadable micro-text slivers (< 7px) cluttering zoomed-in bars
    for (let z = 0; z < 3; z++) {
      await deskPage.evaluate(({ cx, cy }) => {
        const vp = document.querySelector(".vmap-viewport");
        vp?.dispatchEvent(
          new WheelEvent("wheel", { bubbles: true, cancelable: true, clientX: cx, clientY: cy, deltaY: -80, ctrlKey: true })
        );
      }, { cx: mx, cy: my });
    }
    await deskPage.waitForTimeout(40);
    if (SNAP) {
      await deskPage.screenshot({ path: path.join(OUT_DIR, "map-zoomed.png") });
    }
    const zoomedNodeProbe = await deskPage.evaluate((vp) => {
      const world = document.querySelector(".vmap-world");
      const m = getComputedStyle(world).transform.match(/matrix\(([^)]+)\)/);
      const scale = m ? Number(m[1].split(",")[0]) : 1;
      const microTexts = Array.from(document.querySelectorAll(".vmap-zoom-label text")).length;
      const activeBefore = document.querySelector("[data-bar-node='true'][data-active='true']")?.getAttribute("data-node-id") ?? "";
      const nodes = Array.from(document.querySelectorAll("[data-bar-node='true']"));
      // Prefer a NON-active visible node so any accidental click would definitely flip data-active!
      for (const n of nodes) {
        if (n.getAttribute("data-active") === "true") continue;
        const bar = n.querySelector("rect:not(.vmap-hit-pad):not([fill='none'])");
        if (!bar) continue;
        const r = bar.getBoundingClientRect();
        if (r.width >= 20 && r.height >= 20 && r.left > vp.x + 20 && r.right < vp.x + vp.width - 20 && r.top > vp.y + 20 && r.bottom < vp.y + vp.height - 20) {
          return { scale, microTexts, activeBefore, cx: r.left + r.width / 2, cy: r.top + r.height / 2 };
        }
      }
      return { scale, microTexts, activeBefore, cx: null, cy: null };
    }, vpBox);

    let dragOnNodeMoved = 0;
    let dragOnNodeSwitched = false;
    if (zoomedNodeProbe.cx !== null) {
      const beforeNodeDrag = parseTransform(
        await deskPage.locator(".vmap-world").evaluate((el) => getComputedStyle(el).transform)
      );
      await deskPage.mouse.move(zoomedNodeProbe.cx, zoomedNodeProbe.cy);
      await deskPage.mouse.down();
      await deskPage.mouse.move(zoomedNodeProbe.cx + 90, zoomedNodeProbe.cy - 50, { steps: 8 });
      await deskPage.mouse.up();
      await deskPage.waitForTimeout(40);
      const afterNodeDrag = parseTransform(
        await deskPage.locator(".vmap-world").evaluate((el) => getComputedStyle(el).transform)
      );
      const activeAfter = await deskPage.evaluate(
        () => document.querySelector("[data-bar-node='true'][data-active='true']")?.getAttribute("data-node-id") ?? ""
      );
      dragOnNodeMoved = Math.hypot(afterNodeDrag.tx - beforeNodeDrag.tx, afterNodeDrag.ty - beforeNodeDrag.ty);
      dragOnNodeSwitched = activeAfter !== zoomedNodeProbe.activeBefore;
    }
    record(
      "J5-Map",
      "zoomed-in-drag-on-node-pans-without-selecting",
      zoomedNodeProbe.cx !== null && dragOnNodeMoved > 60 && !dragOnNodeSwitched,
      `scale=${zoomedNodeProbe.scale.toFixed(2)}, panMoved=${dragOnNodeMoved.toFixed(1)}px, accidentalSelect=${dragOnNodeSwitched}`
    );
    record(
      "J5-Map",
      "zoomed-in-bars-clean-no-micro-text-clutter",
      zoomedNodeProbe.microTexts === 0,
      `scale=${zoomedNodeProbe.scale.toFixed(2)}, microTextLabels=${zoomedNodeProbe.microTexts}`
    );
    } // end shouldRun("map")

    if (shouldRun("scale")) {
    // --- Journey 8: Stress Tree Search (`/` without stray slash) ---
    await deskPage.keyboard.press("/");
    await deskPage.waitForSelector(".palette-input");
    const initialSearchVal = await deskPage.locator(".palette-input").inputValue();
    await deskPage.locator(".palette-input").fill("Voss");
    await deskPage.waitForTimeout(80);
    const vossHits = await deskPage.locator(".palette-item").count();
    await deskPage.keyboard.press("Escape");
    record(
      "J8-Scale",
      "slash-search-clean-on-60-node-tree",
      initialSearchVal === "" && vossHits >= 1,
      `initialVal=${JSON.stringify(initialSearchVal)}, vossHits=${vossHits}`
    );
    } // end shouldRun("scale")

    if (shouldRun("inspect")) {
    // --- Journey 7: Inspect Live 60fps EQ + Smart Fork Tree ---
    await deskPage.keyboard.press("i");
    await deskPage.waitForSelector(".scope-shell");
    await deskPage.waitForTimeout(300);

    const coneText = await deskPage.locator(".cone-canvas").innerText();
    const collapsedPhrase = coneText.includes("captain's") && coneText.includes("cabin");
    record(
      "J7-Inspect",
      "smart-fork-tree-collapses-trivial-chain",
      collapsedPhrase,
      `coneText=${JSON.stringify(coneText.replace(/\s+/g, " ").slice(0, 90))}`
    );

    let extraProbeCalls = 0;
    deskPage.on("request", (req) => {
      if (req.url().includes("/api/probe")) extraProbeCalls++;
    });

    const steerSlider = deskPage.locator(".steer-box input[type='range'], .eq-controls input[data-dial='loopAlpha']");
    let liveLoopEq = false;
    let beforeRows = "";
    let afterRows = "";
    if ((await steerSlider.count()) > 0) {
      const readRows = async () =>
        deskPage
          .locator(".eq-row, .wf-row")
          .evaluateAll((els) => els.slice(0, 4).map((e) => e.textContent?.replace(/\s+/g, " ").trim()));
      beforeRows = JSON.stringify(await readRows());
      await steerSlider.first().evaluate((el) => {
        const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value").set;
        setter.call(el, "1.4");
        el.dispatchEvent(new Event("input", { bubbles: true }));
        el.dispatchEvent(new Event("change", { bubbles: true }));
      });
      await deskPage.waitForTimeout(80);
      afterRows = JSON.stringify(await readRows());
      liveLoopEq = beforeRows !== afterRows && extraProbeCalls === 0;
    }
    record(
      "J7-Inspect",
      "live-60fps-loop-strength-eq-zero-network",
      liveLoopEq,
      `extraProbe=${extraProbeCalls}, changed=${beforeRows !== afterRows}`
    );

    // Check Temperature live 60fps EQ dial too!
    const tempSlider = deskPage.locator("input[data-dial='temperature']");
    let liveTempEq = false;
    if ((await tempSlider.count()) > 0) {
      const r1 = JSON.stringify(
        await deskPage.locator(".eq-row").evaluateAll((els) => els.slice(0, 3).map((e) => e.textContent))
      );
      await tempSlider.first().evaluate((el) => {
        const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value").set;
        setter.call(el, "0.25");
        el.dispatchEvent(new Event("input", { bubbles: true }));
        el.dispatchEvent(new Event("change", { bubbles: true }));
      });
      await deskPage.waitForTimeout(60);
      const r2 = JSON.stringify(
        await deskPage.locator(".eq-row").evaluateAll((els) => els.slice(0, 3).map((e) => e.textContent))
      );
      liveTempEq = r1 !== r2 && extraProbeCalls === 0;
    }
    record("J7-Inspect", "live-60fps-temperature-eq-zero-network", liveTempEq, `extraProbe=${extraProbeCalls}`);
    } // end shouldRun("inspect")
    record("J8-Scale", "desktop-zero-console-or-page-errors", deskErrors.length === 0, `errors=${deskErrors.length}`);

    const deskVideo = RECORD_VIDEO ? await deskPage.video()?.path() : null;
    await deskCtx.close();
    if (deskVideo && fs.existsSync(deskVideo)) {
      const dst = path.join(OUT_DIR, "desktop-journeys.webm");
      fs.renameSync(deskVideo, dst);
      makeFilmstrip(dst, path.join(OUT_DIR, "desktop-journeys-filmstrip.png"));
    }
    } // end runDesktop

    // =========================================================================
    // HTTP STANDARD (loopControl=false) + TABLET 820x900 — Journey 1 & 7
    // =========================================================================
    if (shouldRun("http")) {
    const httpCtx = await browser.newContext({ viewport: { width: 820, height: 900 } });
    const httpPage = await httpCtx.newPage();
    const httpErrors = [];
    httpPage.on("pageerror", (e) => httpErrors.push(e.message));
    const httpApi = await attachMockApi(httpPage, { loopControl: false, nodeCount: 14 });
    await httpPage.goto(BASE_URL, { waitUntil: "networkidle" });
    await httpPage.waitForSelector(".loom-spine");
    await httpPage.keyboard.press("i");
    await httpPage.waitForSelector(".scope-shell");
    await httpPage.waitForTimeout(250);

    const hasLoopRaceBtn = (await httpPage.locator("button", { hasText: "Generate 1–4 Passes" }).count()) > 0;
    const hasTempDialHttp = (await httpPage.locator("input[data-dial='temperature']").count()) > 0;
    record(
      "J7-HTTP",
      "http-standard-hides-loops-and-shows-live-sampler-eq",
      !hasLoopRaceBtn && httpApi.badApiCalls.length === 0 && hasTempDialHttp,
      `hasLoopRace=${hasLoopRaceBtn}, badApi=${httpApi.badApiCalls.length}, hasTempDial=${hasTempDialHttp}`
    );
    await httpCtx.close();
    } // end shouldRun("http")

    // =========================================================================
    // TOUCH PHONE 390x780 — Journeys 4, 5, 6, 7, 8 (1:1 Swipe, Mobile Map, Inspect Tabs)
    // =========================================================================
    if (shouldRun("mobile")) {
    const mobCtx = await browser.newContext({
      viewport: { width: 390, height: 780 },
      hasTouch: true,
      isMobile: true,
      ...(RECORD_VIDEO ? { recordVideo: { dir: OUT_DIR, size: { width: 390, height: 780 } } } : {}),
    });
    const mobPage = await mobCtx.newPage();
    const mobErrors = [];
    mobPage.on("pageerror", (e) => mobErrors.push(e.message));
    mobPage.on("console", (msg) => {
      if (msg.type() === "error") mobErrors.push(msg.text());
    });
    await attachMockApi(mobPage, { loopControl: true, nodeCount: 25 });
    await mobPage.goto(BASE_URL, { waitUntil: "networkidle" });
    await mobPage.waitForSelector(".loom-spine");
    await mobPage.waitForTimeout(250);

    async function touchSwipeProse(points, holdMid = false) {
      return mobPage.evaluate(
        async ({ pts, checkMid }) => {
          const target = document.querySelector(".loom-scroll");
          if (!target) return { error: "no .loom-scroll" };
          const makeTouch = (x, y) =>
            new Touch({ identifier: 1, target, clientX: x, clientY: y, pageX: x, pageY: y });
          const fire = (type, x, y) => {
            const t = makeTouch(x, y);
            const ev = new TouchEvent(type, {
              bubbles: true,
              cancelable: true,
              touches: type === "touchend" ? [] : [t],
              targetTouches: type === "touchend" ? [] : [t],
              changedTouches: [t],
            });
            target.dispatchEvent(ev);
          };
          fire("touchstart", pts[0][0], pts[0][1]);
          let midTx = 0;
          let hasPeek = false;
          const midIdx = Math.floor(pts.length * 0.7);
          for (let i = 1; i < pts.length; i++) {
            await new Promise((r) => setTimeout(r, 24));
            fire("touchmove", pts[i][0], pts[i][1]);
            if (checkMid && i === midIdx) {
              await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
              const deck = document.querySelector(".loom-swipe-track, .loom-spine");
              if (deck) {
                const m = /matrix\([^,]+,[^,]+,[^,]+,[^,]+,\s*([^,]+),/.exec(getComputedStyle(deck).transform);
                midTx = m ? Number(m[1]) : 0;
              }
              const peek = document.querySelector(".swipe-neighbor-peek");
              hasPeek = Boolean(peek && peek.getBoundingClientRect().width > 80);
            }
          }
          await new Promise((r) => setTimeout(r, 24));
          const last = pts[pts.length - 1];
          fire("touchend", last[0], last[1]);
          return { midTx, hasPeek };
        },
        { pts: points, checkMid: holdMid }
      );
    }

    const pagerBefore = await mobPage.locator(".pager-label").innerText();

    // Diagonal scroll must NOT flip sibling
    await touchSwipeProse([
      [200, 320],
      [194, 290],
      [188, 255],
      [182, 220],
      [176, 185],
    ]);
    await mobPage.waitForTimeout(180);
    const pagerAfterDiag = await mobPage.locator(".pager-label").innerText();
    record(
      "J4-Touch",
      "diagonal-scroll-does-not-flip-sibling",
      pagerBefore === pagerAfterDiag,
      `before=${pagerBefore}, afterDiag=${pagerAfterDiag}`
    );

    // Short canceled swipe (dx = -30px) must snap back without changing sibling
    await touchSwipeProse([
      [250, 260],
      [235, 260],
      [220, 261],
    ]);
    await mobPage.waitForTimeout(220);
    const pagerAfterShort = await mobPage.locator(".pager-label").innerText();
    record(
      "J4-Touch",
      "short-swipe-cancels-cleanly",
      pagerAfterShort === pagerBefore,
      `pager=${pagerAfterShort}`
    );

    // Real 1:1 left swipe (dx = -220px): check live tracking (>100px) + visible incoming neighbor!
    const swipeProbe = await touchSwipeProse(
      [
        [330, 260],
        [305, 261],
        [275, 262],
        [240, 260],
        [205, 259],
        [170, 260],
        [140, 261],
        [110, 260],
      ],
      true
    );
    await mobPage.waitForTimeout(320);
    const pagerAfterSwipe = await mobPage.locator(".pager-label").innerText();
    record(
      "J4-Touch",
      "prose-1to1-finger-swipe-with-live-neighbor-peek",
      Math.abs(swipeProbe.midTx) > 100 && swipeProbe.hasPeek && pagerAfterSwipe === "2 of 3",
      `midTx=${swipeProbe.midTx.toFixed(1)}px, neighborPeek=${swipeProbe.hasPeek}, pager=${pagerBefore}->${pagerAfterSwipe}`
    );

    // Mobile Map + Inspect + Touch Target & Overflow Audit
    await mobPage.locator(".mobile-nav-btn", { hasText: "Map" }).click();
    await mobPage.waitForSelector(".vmap-shell.is-full");
    await mobPage.waitForTimeout(260);
    const mapOverflow = await mobPage.evaluate(() => ({
      scrollW: document.documentElement.scrollWidth,
      clientW: document.documentElement.clientWidth,
    }));
    record(
      "J8-Mobile",
      "mobile-map-zero-horizontal-overflow",
      mapOverflow.scrollW <= mapOverflow.clientW + 1,
      `scrollW=${mapOverflow.scrollW}, clientW=${mapOverflow.clientW}`
    );

    await mobPage.locator(".mobile-nav-btn", { hasText: "Inspect" }).click();
    await mobPage.waitForSelector(".scope-shell");
    await mobPage.waitForTimeout(260);
    const inspectOverflow = await mobPage.evaluate(() => ({
      scrollW: document.documentElement.scrollWidth,
      clientW: document.documentElement.clientWidth,
    }));
    record(
      "J8-Mobile",
      "mobile-inspect-zero-horizontal-overflow",
      inspectOverflow.scrollW <= inspectOverflow.clientW + 1,
      `scrollW=${inspectOverflow.scrollW}, clientW=${inspectOverflow.clientW}`
    );

    // Audit minimum tap target size on mobile bottom nav & topbar buttons
    const tinyTargets = await mobPage.evaluate(() => {
      const sels = [".mobile-nav-btn", ".topbar button", ".sampler-bar .btn-primary"];
      const bad = [];
      for (const s of sels) {
        for (const el of document.querySelectorAll(s)) {
          const r = el.getBoundingClientRect();
          if (r.width === 0 || r.height === 0) continue;
          if (r.height < 28 || r.width < 28) {
            bad.push(`${s}:${Math.round(r.width)}x${Math.round(r.height)}`);
          }
        }
      }
      return bad;
    });
    record("J8-Mobile", "mobile-touch-targets-adequate", tinyTargets.length === 0, `tiny=${JSON.stringify(tinyTargets)}`);
    record("J8-Mobile", "mobile-zero-console-or-page-errors", mobErrors.length === 0, `errors=${mobErrors.length}`);

    const mobVideo = RECORD_VIDEO ? await mobPage.video()?.path() : null;
    await mobCtx.close();
    if (mobVideo && fs.existsSync(mobVideo)) {
      const dst = path.join(OUT_DIR, "mobile-journeys.webm");
      fs.renameSync(mobVideo, dst);
      makeFilmstrip(dst, path.join(OUT_DIR, "mobile-journeys-filmstrip.png"));
    }
    } // end shouldRun("mobile")

    const summary = {
      timestamp: new Date().toISOString(),
      passed: results.filter((r) => r.pass).length,
      total: results.length,
      results,
    };
    fs.writeFileSync(path.join(OUT_DIR, "report.json"), JSON.stringify(summary, null, 2));
    console.log(`\nSummary: ${summary.passed}/${summary.total} passed. Evidence in ${OUT_DIR}`);

    if (!ALLOW_FAIL && summary.passed < summary.total) {
      process.exitCode = 1;
    }
  } finally {
    await browser?.close();
    preview.kill("SIGTERM");
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
