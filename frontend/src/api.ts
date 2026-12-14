import type {
  ConeResponse,
  HorizonResponse,
  LoopDiffResponse,
  LoomNode,
  LoomTree,
  ModelStatus,
  ProbeResponse,
  SamplerConfig,
  StreamStepItem,
  TreeSummary,
} from "./types";

const BASE = "";

export async function fetchStatus(): Promise<ModelStatus> {
  const res = await fetch(`${BASE}/api/status`);
  if (!res.ok) throw new Error(`Status error: ${res.status}`);
  return res.json();
}

export async function triggerModelLoad(): Promise<ModelStatus> {
  const res = await fetch(`${BASE}/api/model/load`, { method: "POST" });
  return res.json();
}

export async function clearPrefixCache(): Promise<ModelStatus> {
  const res = await fetch(`${BASE}/api/cache/clear`, { method: "POST" });
  return res.json();
}

export async function listTrees(): Promise<{
  trees: TreeSummary[];
  initialTreeId?: string;
}> {
  const res = await fetch(`${BASE}/api/trees`);
  if (!res.ok) throw new Error(`Failed to list trees: ${res.status}`);
  return res.json();
}

export async function createTree(
  title: string,
  rootText: string
): Promise<LoomTree> {
  const res = await fetch(`${BASE}/api/trees`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ title, rootText }),
  });
  if (!res.ok) throw new Error(`Failed to create tree: ${res.status}`);
  return res.json();
}

export async function getTree(treeId: string): Promise<LoomTree> {
  const res = await fetch(`${BASE}/api/trees/${encodeURIComponent(treeId)}`);
  if (!res.ok) throw new Error(`Failed to fetch tree: ${res.status}`);
  return res.json();
}

export async function saveTree(tree: LoomTree): Promise<LoomTree> {
  const res = await fetch(`${BASE}/api/trees/${encodeURIComponent(tree.id)}`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(tree),
  });
  if (!res.ok) throw new Error(`Failed to save tree: ${res.status}`);
  return res.json();
}

export async function patchTree(
  treeId: string,
  patch: {
    title?: string;
    activeNodeId?: string;
    upsertNodes?: LoomNode[];
    deleteNodeIds?: string[];
  }
): Promise<{ id: string; title: string; activeNodeId: string; nodeCount: number; updatedAt: number }> {
  const res = await fetch(`${BASE}/api/trees/${encodeURIComponent(treeId)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      title: patch.title,
      activeNodeId: patch.activeNodeId,
      upsertNodes: patch.upsertNodes ?? [],
      deleteNodeIds: patch.deleteNodeIds ?? [],
    }),
  });
  if (!res.ok) throw new Error(`Failed to patch tree: ${res.status}`);
  return res.json();
}

export async function deleteTree(treeId: string): Promise<void> {
  const res = await fetch(`${BASE}/api/trees/${encodeURIComponent(treeId)}`, {
    method: "DELETE",
  });
  if (!res.ok) throw new Error(`Failed to delete tree: ${res.status}`);
}

export async function probeNextTokens(params: {
  prompt: string;
  topK?: number;
  loopLens?: boolean;
  numPasses?: number;
  prependBos?: boolean;
  signal?: AbortSignal;
}): Promise<ProbeResponse> {
  const res = await fetch(`${BASE}/api/probe`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      prompt: params.prompt,
      topK: params.topK ?? 12,
      loopLens: params.loopLens ?? false,
      numPasses: params.numPasses ?? 3,
      prependBos: params.prependBos ?? true,
    }),
    signal: params.signal,
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || `Probe failed (${res.status})`);
  }
  return res.json();
}

export async function fetchHorizon(params: {
  prompt: string;
  k?: number;
  rolloutTokens?: number;
  numPasses?: number;
  includeLoopDelta?: boolean;
  prependBos?: boolean;
  signal?: AbortSignal;
}): Promise<HorizonResponse> {
  const res = await fetch(`${BASE}/api/horizon`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      prompt: params.prompt,
      k: params.k ?? 4,
      rolloutTokens: params.rolloutTokens ?? 9,
      numPasses: params.numPasses ?? 3,
      includeLoopDelta: params.includeLoopDelta ?? true,
      prependBos: params.prependBos ?? true,
    }),
    signal: params.signal,
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || `Horizon failed (${res.status})`);
  }
  return res.json();
}

export async function fetchLoopDiff(params: {
  prefix: string;
  tokenIds: number[];
  prependBos?: boolean;
  signal?: AbortSignal;
}): Promise<LoopDiffResponse> {
  const res = await fetch(`${BASE}/api/loop-diff`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      prefix: params.prefix,
      tokenIds: params.tokenIds,
      prependBos: params.prependBos ?? true,
    }),
    signal: params.signal,
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || `Loop diff failed (${res.status})`);
  }
  return res.json();
}

export async function fetchCone(params: {
  prompt: string;
  depth?: number;
  maxChildren?: number;
  topP?: number;
  numPasses?: number;
  prependBos?: boolean;
  signal?: AbortSignal;
}): Promise<ConeResponse> {
  const res = await fetch(`${BASE}/api/cone`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      prompt: params.prompt,
      depth: params.depth ?? 3,
      maxChildren: params.maxChildren ?? 3,
      topP: params.topP ?? 0.85,
      numPasses: params.numPasses ?? 3,
      prependBos: params.prependBos ?? true,
    }),
    signal: params.signal,
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || `Cone failed (${res.status})`);
  }
  return res.json();
}

export interface StreamGenerateCallbacks {
  onMeta?: (meta: {
    promptTokens: number;
    cachedTokens: number;
    prefillMs: number;
    n: number;
    numPasses?: number;
    passLevels?: number[];
  }) => void;
  onStep: (step: number, items: StreamStepItem[]) => void;
  onDone?: (done: {
    totalTokens: number;
    tokensPerSec: number;
    elapsedSec: number;
    batched: boolean;
    cancelled: boolean;
  }) => void;
  onError?: (message: string) => void;
}

export async function streamGenerate(
  prompt: string,
  sampler: SamplerConfig,
  callbacks: StreamGenerateCallbacks,
  options?: {
    forcedFirstTokenId?: number;
    forcedFirstTokenText?: string;
    overrideN?: number;
    mode?: "normal" | "loop_race";
    signal?: AbortSignal;
  }
): Promise<void> {
  const body = {
    prompt,
    n: options?.overrideN ?? sampler.n,
    maxTokens: sampler.maxTokens,
    stopMode: sampler.stopMode ?? "natural",
    temperature: sampler.temperature,
    topP: sampler.topP,
    minP: sampler.minP,
    topK: sampler.topK,
    repetitionPenalty: sampler.repetitionPenalty,
    topLogprobs: sampler.topLogprobs,
    numPasses: sampler.numPasses,
    loopAlpha: sampler.loopAlpha,
    mode: options?.mode ?? "normal",
    stopStrings: sampler.stopStrings,
    seed: sampler.seed,
    prependBos: sampler.prependBos,
    forcedFirstTokenId: options?.forcedFirstTokenId ?? null,
    forcedFirstTokenText: options?.forcedFirstTokenText ?? null,
  };

  const res = await fetch(`${BASE}/api/generate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal: options?.signal,
  });

  if (!res.ok || !res.body) {
    const errText = await res.text().catch(() => "");
    throw new Error(errText || `Generation failed (${res.status})`);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    let sepIdx: number;
    while ((sepIdx = buffer.indexOf("\n\n")) !== -1) {
      const rawBlock = buffer.slice(0, sepIdx);
      buffer = buffer.slice(sepIdx + 2);

      let eventType = "message";
      const dataLines: string[] = [];
      for (const line of rawBlock.split("\n")) {
        if (line.startsWith(":")) continue;
        if (line.startsWith("event:")) {
          eventType = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          dataLines.push(line.slice(5).trim());
        }
      }
      if (!dataLines.length) continue;

      try {
        const parsed = JSON.parse(dataLines.join("\n"));
        if (eventType === "meta") {
          callbacks.onMeta?.(parsed);
        } else if (eventType === "step") {
          callbacks.onStep(parsed.step, parsed.items);
        } else if (eventType === "done") {
          callbacks.onDone?.(parsed);
        } else if (eventType === "error") {
          callbacks.onError?.(parsed.message || "Unknown generation error");
        }
      } catch {
        // Ignore malformed SSE chunk
      }
    }
  }
}
