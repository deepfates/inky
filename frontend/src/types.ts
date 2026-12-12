export interface TopKOption {
  id: number;
  text: string;
  logprob: number;
  prob: number;
}

export interface TokenSpan {
  tokenId: number;
  text: string;
  tokenStr: string;
  logprob: number;
  prob: number;
  entropy: number;
  topK: TopKOption[];
  // Optional real Pass 1 -> Pass 3 loop-diff telemetry
  klBits?: number;
  p1Prob?: number;
  probDelta?: number;
  top1Changed?: boolean;
  p1Top1?: string;
  p3Top1?: string;
}

export interface SamplerConfig {
  n: number;
  maxTokens: number;
  temperature: number;
  topP: number;
  minP: number;
  topK: number;
  repetitionPenalty: number;
  topLogprobs: number;
  numPasses: number;
  loopAlpha: number;
  stopStrings: string[];
  seed: number | null;
  prependBos: boolean;
}

export interface LoomNode {
  id: string;
  parentId: string | null;
  children: string[];
  text: string;
  tokens: TokenSpan[];
  source: "human" | "model" | "fork";
  createdAt: number;
  bookmarked?: boolean;
  collapsed?: boolean;
  sampler?: Partial<SamplerConfig> | null;
  meta?: {
    finishReason?: string | null;
    numPasses?: number;
    loopAlpha?: number;
    forcedToken?: string;
    avgEntropy?: number;
    streaming?: boolean;
    loopDiffComputed?: boolean;
  };
}

export interface LoomTree {
  id: string;
  title: string;
  createdAt: number;
  updatedAt: number;
  rootId: string;
  activeNodeId: string;
  nodes: Record<string, LoomNode>;
}

export interface TreeSummary {
  id: string;
  title: string;
  nodeCount: number;
  preview: string;
  createdAt: number;
  updatedAt: number;
}

export interface ModelStatus {
  status: "idle" | "loading" | "ready" | "error";
  error: string | null;
  modelId: string;
  loadSeconds: number | null;
  defaultNumPasses: number;
  bosTokenId: number | null;
  eosTokenId: number | null;
  activeMemoryGb: number;
  peakMemoryGb: number;
  prefixCacheEntries: number;
  prefixCacheMb: number;
  batchedDecode: boolean | null;
  loopPassControl?: boolean;
  maxNumPasses?: number;
}

export interface ProbePass {
  numPasses: number;
  prefillMs: number;
  entropy: number;
  topK: TopKOption[];
}

export interface ProbeResponse {
  promptTokens: number;
  cachedTokens?: number;
  prefillMs?: number;
  totalMs?: number;
  numPasses?: number;
  entropy?: number;
  topK?: TopKOption[];
  passes?: ProbePass[];
}

export interface HorizonItem {
  tokenId: number;
  tokenStr: string;
  prob: number;
  logprob: number;
  p1Prob: number | null;
  loopDelta: number | null;
  preview: string;
  continuation: string;
  tokenIds: number[];
}

export interface HorizonResponse {
  promptTokens: number;
  cachedTokens: number;
  elapsedMs: number;
  numPasses: number;
  entropy: number;
  klBits: number | null;
  items: HorizonItem[];
}

export interface LoopDiffToken {
  tokenId: number;
  klBits: number;
  p1Prob: number;
  p3Prob: number;
  probDelta: number;
  top1Changed: boolean;
  p1Top1: string;
  p3Top1: string;
}

export interface LoopDiffResponse {
  elapsedMs: number;
  tokens: LoopDiffToken[];
}

export interface ConeNode {
  tokenId: number;
  text: string;
  prob: number;
  logprob: number;
  cumProb: number;
  entropy: number | null;
  children: ConeNode[];
}

export interface ConeResponse {
  promptTokens: number;
  cachedTokens: number;
  elapsedMs: number;
  numPasses: number;
  entropy: number;
  expansions: number;
  children: ConeNode[];
}

export interface StreamStepItem {
  branchIndex: number;
  numPasses?: number;
  tokenId: number;
  text: string;
  tokenStr: string;
  logprob: number;
  prob: number;
  entropy: number;
  topK: TopKOption[];
  finished: boolean;
  finishReason: string | null;
}

export type ProjectionMode = "loom" | "map" | "scope";
export type LensMode = "clean" | "surprise" | "loop";
export type ThemeId =
  | "braun"
  | "paper"
  | "hypercard"
  | "blueprint"
  | "phosphor"
  | "nerv";

export interface ThemeMeta {
  id: ThemeId;
  name: string;
  subtitle: string;
  kind: "light" | "dark";
  swatchBg: string;
  swatchAccent: string;
}

export const THEMES: ThemeMeta[] = [
  { id: "braun", name: "Braun", subtitle: "Hardware", kind: "light", swatchBg: "#d9d8d2", swatchAccent: "#e84a0c" },
  { id: "paper", name: "Paper", subtitle: "Letterpress", kind: "light", swatchBg: "#f8f4ec", swatchAccent: "#a8281c" },
  { id: "hypercard", name: "HyperCard", subtitle: "1-Bit Mac", kind: "light", swatchBg: "#ffffff", swatchAccent: "#000000" },
  { id: "blueprint", name: "Blueprint", subtitle: "Cyanotype", kind: "dark", swatchBg: "#081d38", swatchAccent: "#38d9ff" },
  { id: "phosphor", name: "Phosphor", subtitle: "Green CRT", kind: "dark", swatchBg: "#030604", swatchAccent: "#4dff94" },
  { id: "nerv", name: "NERV", subtitle: "MAGI HUD", kind: "dark", swatchBg: "#0a0c12", swatchAccent: "#ff3b30" },
];

export const DEFAULT_SAMPLER: SamplerConfig = {
  n: 4,
  maxTokens: 72,
  temperature: 0.85,
  topP: 0.95,
  minP: 0.03,
  topK: 0,
  repetitionPenalty: 1.0,
  topLogprobs: 10,
  numPasses: 3,
  loopAlpha: 0.0,
  stopStrings: [],
  seed: null,
  prependBos: true,
};
