import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  Command,
  Compass,
  Download,
  FileText,
  FolderOpen,
  Layers,
  Map as MapIcon,
  PanelLeft,
  PanelRight,
  Pencil,
  Plus,
  RefreshCw,
  Search,
  Trash2,
  Upload,
  X,
} from "lucide-react";
import {
  clearPrefixCache,
  createTree,
  deleteTree,
  fetchHorizon,
  fetchLoopDiff,
  fetchStatus,
  getTree,
  listTrees,
  patchTree,
  saveTree,
  streamGenerate,
  triggerModelLoad,
} from "./api";
import {
  CommandPalette,
  type PaletteCommand,
  type SearchableNode,
} from "./components/CommandPalette";
import { ContextMenu, type ContextMenuItem } from "./components/ContextMenu";
import { HorizonRail } from "./components/HorizonRail";
import { LoomColumn } from "./components/LoomColumn";
import { SamplerBar } from "./components/SamplerBar";
import { ScopeView } from "./components/ScopeView";
import { VerticalMap } from "./components/VerticalMap";
import {
  DEFAULT_SAMPLER,
  THEMES,
  type HorizonItem,
  type HorizonResponse,
  type LensMode,
  type LoomNode,
  type LoomTree,
  type ModelStatus,
  type ProjectionMode,
  type SamplerConfig,
  type ThemeId,
  type TokenSpan,
  type TopKOption,
  type TreeSummary,
} from "./types";
import { ALT_KEY, IS_APPLE, modKey, shiftModKey } from "./utils/platform";
import { synthAudio } from "./utils/synthAudio";
import {
  buildNodeDepthMap,
  collectSubtreeIds,
  getLineage,
  getLineageText,
  makeNodeId,
} from "./utils/tree";

export default function App() {
  const [status, setStatus] = useState<ModelStatus | null>(null);
  const [trees, setTrees] = useState<TreeSummary[]>([]);
  const [tree, setTree] = useState<LoomTree | null>(null);
  const [sampler, setSampler] = useState<SamplerConfig>(DEFAULT_SAMPLER);

  // Calm progressive-disclosure defaults: clean reading + vertical minimap;
  // Lookahead & highlighting open on demand (], Odds/Loops, or hold Option).
  const [mode, setMode] = useState<ProjectionMode>("loom");
  const [showMinimap, setShowMinimap] = useState(true);
  const [showHorizon, setShowHorizon] = useState(false);
  const [mapWidth, setMapWidth] = useState<number>(() => {
    const saved = Number(localStorage.getItem("inkling_map_width"));
    return saved >= 120 && saved <= 620 ? saved : 176;
  });
  const [horizonWidth, setHorizonWidth] = useState<number>(() => {
    const saved = Number(localStorage.getItem("inkling_horizon_width"));
    return saved >= 230 && saved <= 480 ? saved : 296;
  });
  const [theme, setTheme] = useState<ThemeId>(() => {
    const saved = localStorage.getItem("inkling_theme") as ThemeId | null;
    return saved && THEMES.some((t) => t.id === saved) ? saved : "braun";
  });
  const [themeMenuOpen, setThemeMenuOpen] = useState(false);
  const [viewportW, setViewportW] = useState<number>(() => window.innerWidth);
  const [contextMenu, setContextMenu] = useState<{
    nodeId: string;
    x: number;
    y: number;
  } | null>(null);
  const [lens, setLens] = useState<LensMode>("clean");
  const [altPeek, setAltPeek] = useState(false);
  const [serifFont, setSerifFont] = useState(true);
  const [audioOn, setAudioOn] = useState(false);
  const [hoistRootId, setHoistRootId] = useState<string | null>(null);
  const [showTreeDrawer, setShowTreeDrawer] = useState(false);
  const [newLoomTitle, setNewLoomTitle] = useState("");
  const [renamingTreeId, setRenamingTreeId] = useState<string | null>(null);
  const [renameDraft, setRenameDraft] = useState("");
  const [confirmDeleteTreeId, setConfirmDeleteTreeId] = useState<string | null>(null);
  const [serverOffline, setServerOffline] = useState(false);
  const [paletteOpen, setPaletteOpen] = useState(false);

  // Generation & live telemetry state
  const [isGenerating, setIsGenerating] = useState(false);
  const [streamingNodeIds, setStreamingNodeIds] = useState<Set<string>>(new Set());
  const [lastGenStats, setLastGenStats] = useState<{
    parentId?: string;
    childIds?: string[];
    tokensPerSec?: number;
    cachedTokens?: number;
    promptTokens?: number;
    prefillMs?: number;
    batched?: boolean;
  } | null>(null);
  const [toast, setToast] = useState<string | null>(null);

  // Right-margin Live Horizon & inline Ghost Preview state
  const [horizon, setHorizon] = useState<HorizonResponse | null>(null);
  const [hoveredHorizon, setHoveredHorizon] = useState<HorizonItem | null>(null);
  const [hoveredNodeId, setHoveredNodeId] = useState<string | null>(null);
  const [lastChildByParent, setLastChildByParent] = useState<Record<string, string>>({});
  const [horizonLoading, setHorizonLoading] = useState(false);
  const [loopDiffLoading, setLoopDiffLoading] = useState(false);

  const abortRef = useRef<AbortController | null>(null);
  const horizonAbortRef = useRef<AbortController | null>(null);
  const loopDiffAbortRef = useRef<AbortController | null>(null);
  const saveTimerRef = useRef<number | null>(null);
  const saveInFlightRef = useRef(false);
  const pendingSaveTreeRef = useRef<LoomTree | null>(null);
  const lastSavedTreeRef = useRef<LoomTree | null>(null);
  const undoStackRef = useRef<{ tree: LoomTree; label: string }[]>([]);
  const redoStackRef = useRef<{ tree: LoomTree; label: string }[]>([]);
  const treeRef = useRef<LoomTree | null>(null);
  treeRef.current = tree;

  useEffect(() => {
    const onResize = () => setViewportW(window.innerWidth);
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, []);

  const isMobile = viewportW < 720;
  const isCompactLayout = viewportW < 960;

  // Apply semantic theme to document root, sync browser status-bar theme-color, & persist
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem("inkling_theme", theme);
    const metaTheme = THEMES.find((t) => t.id === theme);
    const metaEl = document.querySelector<HTMLMetaElement>('meta[name="theme-color"]');
    if (metaTheme && metaEl) {
      metaEl.content = metaTheme.swatchBg;
    }
  }, [theme]);

  // Keep browser tab title clean like native document software: "<Doc> — Inky"
  useEffect(() => {
    document.title = tree?.title ? `${tree.title} — Inky` : "Inky";
  }, [tree?.title]);

  useEffect(() => {
    localStorage.setItem("inkling_map_width", String(Math.round(mapWidth)));
  }, [mapWidth]);

  useEffect(() => {
    localStorage.setItem("inkling_horizon_width", String(Math.round(horizonWidth)));
  }, [horizonWidth]);

  // Close theme menu on outside click
  useEffect(() => {
    if (!themeMenuOpen) return;
    const onDown = (e: MouseEvent) => {
      if (!(e.target as HTMLElement).closest(".theme-switcher")) {
        setThemeMenuOpen(false);
      }
    };
    window.addEventListener("mousedown", onDown);
    return () => window.removeEventListener("mousedown", onDown);
  }, [themeMenuOpen]);

  const canLoopControl = status?.capabilities?.loopControl ?? true;
  const canForcedFirstToken = status?.capabilities?.forcedFirstToken ?? true;
  const canPrefixCache = status?.capabilities?.prefixCache ?? true;
  const defaultNumPasses = status?.defaultNumPasses ?? 3;

  useEffect(() => {
    if (status?.status === "ready" && !canLoopControl && lens === "loop") {
      setLens("clean");
    }
  }, [status?.status, canLoopControl, lens]);

  const effectiveLens: LensMode = (() => {
    const baseLens: LensMode = !canLoopControl && lens === "loop" ? "clean" : lens;
    if (!altPeek) return baseLens;
    if (baseLens === "clean") return "surprise";
    if (baseLens === "surprise") return canLoopControl ? "loop" : "clean";
    return "clean";
  })();

  const toggleAudio = () => {
    setAudioOn((prev) => {
      const next = !prev;
      synthAudio.enabled = next;
      if (next) synthAudio.playModeSwitch();
      return next;
    });
  };

  const switchMode = useCallback((next: ProjectionMode) => {
    setMode((cur) => {
      if (cur !== next) synthAudio.playModeSwitch();
      return next;
    });
  }, []);

  const showToast = useCallback((msg: string) => {
    setToast(msg);
    window.setTimeout(() => {
      setToast((cur) => (cur === msg ? null : cur));
    }, 4500);
  }, []);

  // Poll model status & track thin-client connection health
  useEffect(() => {
    let alive = true;
    const poll = async () => {
      try {
        const s = await fetchStatus();
        if (alive) {
          setStatus(s);
          setServerOffline(false);
        }
      } catch {
        if (alive) setServerOffline(true);
      }
    };
    poll();
    const id = window.setInterval(poll, status?.status === "ready" ? 8000 : 1800);
    return () => {
      alive = false;
      window.clearInterval(id);
    };
  }, [status?.status]);

  // Remember last opened document across reloads / PWA resumes
  useEffect(() => {
    if (tree?.id) {
      localStorage.setItem("inky_last_tree_id", tree.id);
    }
  }, [tree?.id]);

  // Initial tree load (prefer last-opened document)
  useEffect(() => {
    (async () => {
      try {
        const res = await listTrees();
        setTrees(res.trees);
        const savedId = localStorage.getItem("inky_last_tree_id");
        const hasSaved = savedId && res.trees.some((t) => t.id === savedId);
        const firstId = (hasSaved ? savedId : null) || res.initialTreeId || res.trees[0]?.id;
        if (firstId) {
          const loaded = await getTree(firstId);
          lastSavedTreeRef.current = loaded;
          setTree(loaded);
        }
      } catch (err) {
        setServerOffline(true);
        showToast(`Could not connect to Inky server: ${(err as Error).message}`);
      }
    })();
  }, [showToast]);

  // Serialized incremental save queue: sends tiny node-level PATCH diffs (~2-10 KB)
  // when mutating an existing tree, falling back to full PUT automatically if needed.
  const drainSaveQueue = useCallback(async () => {
    if (saveInFlightRef.current) return;
    saveInFlightRef.current = true;
    try {
      while (pendingSaveTreeRef.current) {
        const snapshot = pendingSaveTreeRef.current;
        pendingSaveTreeRef.current = null;
        const prev = lastSavedTreeRef.current;
        let usedPatch = false;
        if (prev && prev.id === snapshot.id) {
          const upsertNodes: LoomNode[] = [];
          const deleteNodeIds: string[] = [];
          for (const [id, node] of Object.entries(snapshot.nodes)) {
            if (prev.nodes[id] !== node) upsertNodes.push(node);
          }
          for (const id of Object.keys(prev.nodes)) {
            if (!(id in snapshot.nodes)) deleteNodeIds.push(id);
          }
          const totalNodes = Math.max(1, Object.keys(snapshot.nodes).length);
          if (upsertNodes.length + deleteNodeIds.length < totalNodes * 0.5) {
            try {
              await patchTree(snapshot.id, {
                title: snapshot.title !== prev.title ? snapshot.title : undefined,
                activeNodeId: snapshot.activeNodeId,
                upsertNodes,
                deleteNodeIds,
              });
              usedPatch = true;
            } catch {
              usedPatch = false;
            }
          }
        }
        if (!usedPatch) {
          await saveTree(snapshot);
        }
        lastSavedTreeRef.current = snapshot;
        const res = await listTrees();
        setTrees(res.trees);
      }
    } catch {
      // retry on next mutation
    } finally {
      saveInFlightRef.current = false;
    }
  }, []);

  const flushPendingSave = useCallback(async () => {
    if (saveTimerRef.current) {
      window.clearTimeout(saveTimerRef.current);
      saveTimerRef.current = null;
    }
    await drainSaveQueue();
  }, [drainSaveQueue]);

  const scheduleSave = useCallback(
    (updated: LoomTree) => {
      pendingSaveTreeRef.current = updated;
      if (saveTimerRef.current) window.clearTimeout(saveTimerRef.current);
      saveTimerRef.current = window.setTimeout(() => {
        saveTimerRef.current = null;
        void drainSaveQueue();
      }, 420);
    },
    [drainSaveQueue]
  );

  // Flush any pending debounced save if user switches tabs or locks phone screen
  useEffect(() => {
    const onHide = () => {
      if (document.visibilityState === "hidden" && pendingSaveTreeRef.current) {
        void flushPendingSave();
      }
    };
    document.addEventListener("visibilitychange", onHide);
    return () => document.removeEventListener("visibilitychange", onHide);
  }, [flushPendingSave]);

  const mutateTree = useCallback(
    (updater: (prev: LoomTree) => LoomTree, undoLabel?: string) => {
      setTree((prev) => {
        if (!prev) return prev;
        const next = updater(prev);
        if (next === prev) return prev;
        if (undoLabel) {
          undoStackRef.current.push({ tree: prev, label: undoLabel });
          if (undoStackRef.current.length > 40) undoStackRef.current.shift();
          redoStackRef.current = [];
        }
        scheduleSave(next);
        return next;
      });
    },
    [scheduleSave]
  );

  const handleUndo = useCallback(() => {
    const entry = undoStackRef.current.pop();
    if (!entry || !treeRef.current) return;
    redoStackRef.current.push({ tree: treeRef.current, label: entry.label });
    setTree(entry.tree);
    scheduleSave(entry.tree);
    showToast(`Undid ${entry.label}`);
  }, [scheduleSave, showToast]);

  const handleRedo = useCallback(() => {
    const entry = redoStackRef.current.pop();
    if (!entry || !treeRef.current) return;
    undoStackRef.current.push({ tree: treeRef.current, label: entry.label });
    setTree(entry.tree);
    scheduleSave(entry.tree);
    showToast(`Redid ${entry.label}`);
  }, [scheduleSave, showToast]);

  // Smooth macOS-style draggable splitters (double-click resets)
  const startResizeMap = (e: React.MouseEvent) => {
    e.preventDefault();
    const startX = e.clientX;
    const startW = mapWidth;
    document.body.style.cursor = "col-resize";
    document.body.style.userSelect = "none";
    const onMove = (me: MouseEvent) => {
      const raw = startW + (me.clientX - startX);
      if (raw < 82) {
        setShowMinimap(false);
        return;
      }
      setShowMinimap(true);
      setMapWidth(Math.max(124, Math.min(620, raw)));
    };
    const onUp = () => {
      document.body.style.cursor = "";
      document.body.style.userSelect = "";
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
  };

  const startResizeHorizon = (e: React.MouseEvent) => {
    e.preventDefault();
    const startX = e.clientX;
    const startW = horizonWidth;
    document.body.style.cursor = "col-resize";
    document.body.style.userSelect = "none";
    const onMove = (me: MouseEvent) => {
      const raw = startW - (me.clientX - startX);
      if (raw < 150) {
        setShowHorizon(false);
        return;
      }
      setShowHorizon(true);
      setHorizonWidth(Math.max(230, Math.min(480, raw)));
    };
    const onUp = () => {
      document.body.style.cursor = "";
      document.body.style.userSelect = "";
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
  };

  const lineage = useMemo(
    () => (tree ? getLineage(tree, tree.activeNodeId) : []),
    [tree]
  );

  const activePathIds = useMemo(
    () => new Set(lineage.map((n) => n.id)),
    [lineage]
  );

  const activePromptText = useMemo(
    () => (tree ? getLineageText(tree, tree.activeNodeId) : ""),
    [tree]
  );

  // Immediately clear stale Horizon & Ghost preview whenever cursor moves
  useEffect(() => {
    setHorizon(null);
    setHoveredHorizon(null);
  }, [tree?.id, tree?.activeNodeId, sampler.numPasses]);

  const refreshHorizon = useCallback(async () => {
    const cur = treeRef.current;
    if (!cur || status?.status !== "ready" || isGenerating) return;
    horizonAbortRef.current?.abort();
    const ctrl = new AbortController();
    horizonAbortRef.current = ctrl;
    setHorizonLoading(true);
    try {
      const prompt = getLineageText(cur, cur.activeNodeId);
      const res = await fetchHorizon({
        prompt,
        k: 4,
        rolloutTokens: 9,
        numPasses: sampler.numPasses,
        // Avoid doubling GPU prefill time & KV RAM on 10k-token looms just for a loop-delta arrow
        includeLoopDelta: canLoopControl && prompt.length < 10000,
        prependBos: sampler.prependBos,
        signal: ctrl.signal,
      });
      if (horizonAbortRef.current === ctrl) {
        setHorizon(res);
      }
    } catch (err) {
      if ((err as Error).name !== "AbortError") {
        // silent unless explicit
      }
    } finally {
      if (horizonAbortRef.current === ctrl) {
        setHorizonLoading(false);
      }
    }
  }, [canLoopControl, isGenerating, sampler.numPasses, sampler.prependBos, status?.status]);

  useEffect(() => {
    if (mode !== "loom" || !showHorizon || status?.status !== "ready" || isGenerating || !tree) {
      horizonAbortRef.current?.abort();
      setHorizonLoading(false);
      return;
    }
    const timer = window.setTimeout(() => {
      refreshHorizon();
    }, 240);
    return () => {
      window.clearTimeout(timer);
      horizonAbortRef.current?.abort();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [tree?.activeNodeId, activePromptText, mode, showHorizon, sampler.numPasses, status?.status, isGenerating]);

  // Compute real Pass 1 -> Pass 3 Loop-Diff on any node (cancellable on navigation / Branch)
  const handleAnalyzeLoopDiff = useCallback(
    async (nodeId: string) => {
      const cur = treeRef.current;
      if (!cur || !canLoopControl || status?.status !== "ready") return;
      const node = cur.nodes[nodeId];
      if (!node || !node.parentId || node.tokens.length === 0) return;

      loopDiffAbortRef.current?.abort();
      const ctrl = new AbortController();
      loopDiffAbortRef.current = ctrl;
      const targetTreeId = cur.id;
      setLoopDiffLoading(true);
      try {
        const prefix = getLineageText(cur, node.parentId);
        const tokenIds = node.tokens.map((t) => t.tokenId);
        const res = await fetchLoopDiff({
          prefix,
          tokenIds,
          prependBos: sampler.prependBos,
          signal: ctrl.signal,
        });
        if (loopDiffAbortRef.current !== ctrl) return;
        mutateTree((prev) => {
          if (prev.id !== targetTreeId) return prev;
          const target = prev.nodes[nodeId];
          if (!target) return prev;
          const updatedTokens = target.tokens.map((tok, i) => {
            const d = res.tokens[i];
            if (!d) return tok;
            return {
              ...tok,
              klBits: d.klBits,
              p1Prob: d.p1Prob,
              probDelta: d.probDelta,
              top1Changed: d.top1Changed,
              p1Top1: d.p1Top1,
              p3Top1: d.p3Top1,
            };
          });
          return {
            ...prev,
            nodes: {
              ...prev.nodes,
              [nodeId]: {
                ...target,
                tokens: updatedTokens,
                meta: { ...target.meta, loopDiffComputed: true },
              },
            },
          };
        });
      } catch (err) {
        if ((err as Error).name !== "AbortError") {
          showToast(`Loop-Think analysis failed: ${(err as Error).message}`);
        }
      } finally {
        if (loopDiffAbortRef.current === ctrl) {
          setLoopDiffLoading(false);
        }
      }
    },
    [canLoopControl, mutateTree, sampler.prependBos, showToast, status?.status]
  );

  useEffect(() => {
    if (effectiveLens !== "loop" || !tree || status?.status !== "ready" || isGenerating) {
      loopDiffAbortRef.current?.abort();
      setLoopDiffLoading(false);
      return;
    }
    const node = tree.nodes[tree.activeNodeId];
    if (!node || !node.parentId || node.tokens.length === 0 || node.meta?.loopDiffComputed) {
      loopDiffAbortRef.current?.abort();
      setLoopDiffLoading(false);
      return;
    }
    // Debounce slightly so rapid ↑/↓/←/→ navigation doesn't churn prefills on skipped turns
    const timer = window.setTimeout(() => {
      handleAnalyzeLoopDiff(node.id);
    }, 220);
    return () => {
      window.clearTimeout(timer);
      loopDiffAbortRef.current?.abort();
    };
  }, [effectiveLens, tree?.id, tree?.activeNodeId, status?.status, isGenerating, handleAnalyzeLoopDiff]);

  const runGeneration = useCallback(
    async (
      baseTree: LoomTree,
      parentNodeId: string,
      options?: {
        overrideN?: number;
        forcedFirstToken?: TopKOption;
        focusFirstBranch?: boolean;
      }
    ) => {
      if (isGenerating) return;
      if (status?.status !== "ready") {
        showToast("Model is still loading — give it a moment!");
        return;
      }

      horizonAbortRef.current?.abort();
      loopDiffAbortRef.current?.abort();
      setHorizon(null);
      setHoveredHorizon(null);
      const branchCount = options?.overrideN ?? sampler.n;
      const promptText = getLineageText(baseTree, parentNodeId);
      const now = Date.now() / 1000;

      const newIds: string[] = [];
      const newNodesMap: Record<string, LoomNode> = {};
      for (let i = 0; i < branchCount; i++) {
        const id = makeNodeId();
        newIds.push(id);
        newNodesMap[id] = {
          id,
          parentId: parentNodeId,
          children: [],
          text: "",
          tokens: [],
          source: options?.forcedFirstToken ? "fork" : "model",
          createdAt: now,
          bookmarked: false,
          collapsed: false,
          sampler: { ...sampler, n: branchCount },
          meta: {
            modelId: status?.modelId || undefined,
            numPasses: canLoopControl ? sampler.numPasses : undefined,
            loopAlpha: canLoopControl ? sampler.loopAlpha : undefined,
            forcedToken: options?.forcedFirstToken?.text,
            streaming: true,
          },
        };
      }

      const nextTree: LoomTree = {
        ...baseTree,
        activeNodeId: options?.focusFirstBranch ? newIds[0] : parentNodeId,
        nodes: {
          ...baseTree.nodes,
          ...newNodesMap,
          [parentNodeId]: {
            ...baseTree.nodes[parentNodeId],
            collapsed: false,
            children: [...baseTree.nodes[parentNodeId].children, ...newIds],
          },
        },
      };
      setTree(nextTree);
      setIsGenerating(true);
      setStreamingNodeIds(new Set(newIds));

      const controller = new AbortController();
      abortRef.current = controller;

      try {
        await streamGenerate(
          promptText,
          sampler,
          {
            onMeta: (meta) => {
              setLastGenStats((prev) => ({
                ...prev,
                parentId: parentNodeId,
                childIds: newIds,
                promptTokens: meta.promptTokens,
                cachedTokens: meta.cachedTokens,
                prefillMs: meta.prefillMs,
              }));
            },
            onStep: (_step, items) => {
              setTree((cur) => {
                if (!cur || cur.id !== baseTree.id) return cur;
                const nodesCopy = { ...cur.nodes };
                for (const item of items) {
                  const targetId = newIds[item.branchIndex];
                  const node = nodesCopy[targetId];
                  if (!node) continue;
                  const hasToken = item.text.length > 0 || item.tokenId >= 0;
                  nodesCopy[targetId] = {
                    ...node,
                    text: node.text + item.text,
                    tokens: hasToken
                      ? [
                          ...node.tokens,
                          {
                            tokenId: item.tokenId,
                            text: item.text,
                            tokenStr: item.tokenStr,
                            logprob: item.logprob,
                            prob: item.prob,
                            entropy: item.entropy,
                            topK: item.topK,
                          },
                        ]
                      : node.tokens,
                    meta: {
                      ...node.meta,
                      finishReason: item.finishReason ?? node.meta?.finishReason,
                      streaming: !item.finished,
                    },
                  };
                }
                return { ...cur, nodes: nodesCopy };
              });
            },
            onDone: (done) => {
              setLastGenStats((prev) => ({
                ...prev,
                tokensPerSec: done.tokensPerSec,
                batched: done.batched,
              }));
              if (!done.cancelled) synthAudio.playSproutDone();
            },
            onError: (msg) => {
              showToast(`Generation error: ${msg}`);
            },
          },
          {
            overrideN: branchCount,
            forcedFirstTokenId: canForcedFirstToken ? options?.forcedFirstToken?.id : undefined,
            forcedFirstTokenText: options?.forcedFirstToken?.text,
            signal: controller.signal,
          }
        );
      } catch (err) {
        if ((err as Error).name !== "AbortError") {
          showToast(`Stream interrupted: ${(err as Error).message}`);
        }
      } finally {
        setIsGenerating(false);
        setStreamingNodeIds(new Set());
        abortRef.current = null;
        setTree((cur) => {
          if (!cur || cur.id !== baseTree.id) return cur;
          const nodesCopy = { ...cur.nodes };
          const emptyIds = new Set<string>();
          for (const nid of newIds) {
            const n = nodesCopy[nid];
            if (!n) continue;
            if (n.tokens.length === 0 && n.text === "") {
              emptyIds.add(nid);
              delete nodesCopy[nid];
            } else {
              nodesCopy[nid] = {
                ...n,
                meta: { ...n.meta, streaming: false },
              };
            }
          }
          if (emptyIds.size > 0 && nodesCopy[parentNodeId]) {
            nodesCopy[parentNodeId] = {
              ...nodesCopy[parentNodeId],
              children: nodesCopy[parentNodeId].children.filter(
                (cid) => !emptyIds.has(cid)
              ),
            };
          }
          const nextActive = emptyIds.has(cur.activeNodeId)
            ? parentNodeId
            : cur.activeNodeId;
          const finalTree = { ...cur, activeNodeId: nextActive, nodes: nodesCopy };
          scheduleSave(finalTree);
          return finalTree;
        });
        fetchStatus().then(setStatus).catch(() => {});
      }
    },
    [canForcedFirstToken, canLoopControl, isGenerating, sampler, scheduleSave, showToast, status?.modelId, status?.status]
  );

  const handleSprout = useCallback(
    (nodeId?: string) => {
      if (!treeRef.current) return;
      runGeneration(treeRef.current, nodeId ?? treeRef.current.activeNodeId);
    },
    [runGeneration]
  );

  const handleStop = useCallback(() => {
    abortRef.current?.abort();
  }, []);

  const handleForkAtToken = useCallback(
    (nodeId: string, tokenIndex: number, chosen: TopKOption) => {
      const curTree = treeRef.current;
      if (!curTree || isGenerating) return;
      const target = curTree.nodes[nodeId];
      if (!target || !target.tokens || tokenIndex >= target.tokens.length) return;
      synthAudio.playForkSnap();

      if (tokenIndex === 0) {
        if (!target.parentId) return;
        runGeneration(curTree, target.parentId, {
          overrideN: 1,
          forcedFirstToken: chosen,
          focusFirstBranch: true,
        });
        return;
      }

      const prefixTokens = target.tokens.slice(0, tokenIndex);
      const suffixTokens = target.tokens.slice(tokenIndex);
      const suffixId = makeNodeId();

      const suffixNode: LoomNode = {
        id: suffixId,
        parentId: target.id,
        children: [...target.children],
        text: suffixTokens.map((t) => t.text).join(""),
        tokens: suffixTokens,
        source: target.source,
        createdAt: target.createdAt,
        bookmarked: target.bookmarked,
        collapsed: target.collapsed,
        sampler: target.sampler,
        meta: { ...target.meta },
      };

      const nodesCopy: Record<string, LoomNode> = {
        ...curTree.nodes,
        [suffixId]: suffixNode,
        [target.id]: {
          ...target,
          text: prefixTokens.map((t) => t.text).join(""),
          tokens: prefixTokens,
          children: [suffixId],
          collapsed: false,
        },
      };

      for (const cid of target.children) {
        if (nodesCopy[cid]) {
          nodesCopy[cid] = { ...nodesCopy[cid], parentId: suffixId };
        }
      }

      runGeneration(
        { ...curTree, nodes: nodesCopy },
        target.id,
        { overrideN: 1, forcedFirstToken: chosen, focusFirstBranch: true }
      );
    },
    [isGenerating, runGeneration]
  );

  const handleAdoptHorizon = useCallback(
    (item: HorizonItem) => {
      if (!treeRef.current || isGenerating) return;
      synthAudio.playForkSnap();
      runGeneration(treeRef.current, treeRef.current.activeNodeId, {
        overrideN: 1,
        forcedFirstToken: {
          id: item.tokenId,
          text: item.tokenStr,
          logprob: item.logprob,
          prob: item.prob,
        },
        focusFirstBranch: true,
      });
    },
    [isGenerating, runGeneration]
  );

  const handleAdoptScopeBranch = useCallback(
    (
      text: string,
      tokens: TokenSpan[],
      meta: { numPasses?: number; forcedToken?: string }
    ) => {
      synthAudio.playForkSnap();
      setLastGenStats(null);
      mutateTree((prev) => {
        const parent = prev.nodes[prev.activeNodeId];
        if (!parent) return prev;
        const newId = makeNodeId();
        const node: LoomNode = {
          id: newId,
          parentId: parent.id,
          children: [],
          text,
          tokens,
          source: "model",
          createdAt: Date.now() / 1000,
          meta: {
            ...meta,
            modelId: status?.modelId || undefined,
          },
        };
        return {
          ...prev,
          activeNodeId: newId,
          nodes: {
            ...prev.nodes,
            [newId]: node,
            [parent.id]: {
              ...parent,
              children: [...parent.children, newId],
            },
          },
        };
      });
      setMode("loom");
      showToast(`Adopted ${meta.numPasses ?? 3}× branch into LOOM`);
    },
    [mutateTree, showToast]
  );

  const handleForkFromScopeToken = useCallback(
    (tokenId: number, tokenText: string) => {
      if (!treeRef.current || isGenerating) return;
      synthAudio.playForkSnap();
      setMode("loom");
      runGeneration(treeRef.current, treeRef.current.activeNodeId, {
        overrideN: 1,
        forcedFirstToken: { id: tokenId, text: tokenText, logprob: 0, prob: 0 },
        focusFirstBranch: true,
      });
    },
    [isGenerating, runGeneration]
  );

  // A cone chip stands for a whole token path (ancestors plus any folded
  // chain), and its displayed probability was computed with that context.
  // Adopt the path as a node first, then generate from it, so branching
  // from a nested chip keeps the intervening tokens instead of forcing
  // just the clicked token onto the active node.
  const handleForkFromConePath = useCallback(
    (path: TokenSpan[]) => {
      const curTree = treeRef.current;
      if (!curTree || isGenerating || path.length === 0) return;
      synthAudio.playForkSnap();
      setMode("loom");
      if (path.length === 1) {
        runGeneration(curTree, curTree.activeNodeId, {
          overrideN: 1,
          forcedFirstToken: {
            id: path[0].tokenId,
            text: path[0].text,
            logprob: path[0].logprob,
            prob: path[0].prob,
          },
          focusFirstBranch: true,
        });
        return;
      }
      const parent = curTree.nodes[curTree.activeNodeId];
      if (!parent) return;
      const pathId = makeNodeId();
      const pathNode: LoomNode = {
        id: pathId,
        parentId: parent.id,
        children: [],
        text: path.map((t) => t.text).join(""),
        tokens: path,
        source: "fork",
        createdAt: Date.now() / 1000,
        meta: { modelId: status?.modelId || undefined },
      };
      runGeneration(
        {
          ...curTree,
          nodes: {
            ...curTree.nodes,
            [pathId]: pathNode,
            [parent.id]: {
              ...parent,
              collapsed: false,
              children: [...parent.children, pathId],
            },
          },
        },
        pathId,
        { overrideN: 1, focusFirstBranch: true }
      );
    },
    [isGenerating, runGeneration, status?.modelId]
  );

  const handleUpdateNodeText = useCallback(
    (nodeId: string, newText: string, asFork: boolean) => {
      mutateTree((prev) => {
        const target = prev.nodes[nodeId];
        if (!target) return prev;
        if (asFork && target.parentId) {
          const newId = makeNodeId();
          const parent = prev.nodes[target.parentId];
          const forkNode: LoomNode = {
            id: newId,
            parentId: target.parentId,
            children: [],
            text: newText,
            tokens: [],
            source: "human",
            createdAt: Date.now() / 1000,
          };
          return {
            ...prev,
            activeNodeId: newId,
            nodes: {
              ...prev.nodes,
              [newId]: forkNode,
              [parent.id]: {
                ...parent,
                children: [...parent.children, newId],
              },
            },
          };
        }
        return {
          ...prev,
          nodes: {
            ...prev.nodes,
            [nodeId]: {
              ...target,
              text: newText,
              tokens: [],
              source: "human",
            },
          },
        };
      }, asFork ? "branch edit" : "edit");
    },
    [mutateTree]
  );

  const handleAppendHumanText = useCallback(
    (parentId: string, text: string) => {
      mutateTree((prev) => {
        const parent = prev.nodes[parentId];
        if (!parent) return prev;
        const newId = makeNodeId();
        const child: LoomNode = {
          id: newId,
          parentId,
          children: [],
          text,
          tokens: [],
          source: "human",
          createdAt: Date.now() / 1000,
        };
        return {
          ...prev,
          activeNodeId: newId,
          nodes: {
            ...prev.nodes,
            [newId]: child,
            [parentId]: {
              ...parent,
              collapsed: false,
              children: [...parent.children, newId],
            },
          },
        };
      }, "add text");
    },
    [mutateTree]
  );

  const handleToggleBookmark = useCallback(
    (nodeId: string) => {
      mutateTree((prev) => {
        const node = prev.nodes[nodeId];
        if (!node) return prev;
        return {
          ...prev,
          nodes: {
            ...prev.nodes,
            [nodeId]: { ...node, bookmarked: !node.bookmarked },
          },
        };
      }, "bookmark");
    },
    [mutateTree]
  );

  const handleToggleHoist = useCallback((nodeId: string) => {
    setHoistRootId((cur) => (cur === nodeId ? null : nodeId));
  }, []);

  const handleDeleteNode = useCallback(
    (nodeId: string) => {
      mutateTree((prev) => {
        if (nodeId === prev.rootId) return prev;
        const target = prev.nodes[nodeId];
        if (!target || !target.parentId) return prev;
        const toRemove = new Set(collectSubtreeIds(prev, nodeId));
        const nodesCopy: Record<string, LoomNode> = {};
        for (const [id, n] of Object.entries(prev.nodes)) {
          if (!toRemove.has(id)) nodesCopy[id] = n;
        }
        const parent = nodesCopy[target.parentId];
        if (parent) {
          nodesCopy[parent.id] = {
            ...parent,
            children: parent.children.filter((cid) => cid !== nodeId),
          };
        }
        const nextActive = toRemove.has(prev.activeNodeId)
          ? target.parentId
          : prev.activeNodeId;
        if (hoistRootId && toRemove.has(hoistRootId)) setHoistRootId(null);
        return { ...prev, activeNodeId: nextActive, nodes: nodesCopy };
      }, "delete branch");
    },
    [hoistRootId, mutateTree]
  );

  // Prune all empty 0t leaf nodes in the tree (or under a specific parent)
  const handlePruneEmpty = useCallback(
    (parentFilterId?: string) => {
      let removedCount = 0;
      mutateTree((prev) => {
        const emptyIds = new Set<string>();
        for (const [id, n] of Object.entries(prev.nodes)) {
          if (id === prev.rootId) continue;
          if (parentFilterId && n.parentId !== parentFilterId) continue;
          if (n.tokens.length === 0 && n.text === "" && n.children.length === 0) {
            emptyIds.add(id);
          }
        }
        removedCount = emptyIds.size;
        if (emptyIds.size === 0) return prev;
        const nodesCopy: Record<string, LoomNode> = {};
        for (const [id, n] of Object.entries(prev.nodes)) {
          if (emptyIds.has(id)) continue;
          nodesCopy[id] = {
            ...n,
            children: n.children.filter((cid) => !emptyIds.has(cid)),
          };
        }
        const nextActive = emptyIds.has(prev.activeNodeId)
          ? prev.rootId
          : prev.activeNodeId;
        return { ...prev, activeNodeId: nextActive, nodes: nodesCopy };
      }, "remove empty branches");
      if (removedCount > 0) {
        showToast(`Removed ${removedCount} empty branch${removedCount === 1 ? "" : "es"} (${modKey("Z")} to undo)`);
      }
    },
    [mutateTree, showToast]
  );

  const handleSelectNode = useCallback((nodeId: string) => {
    setTree((prev) => {
      if (!prev) return prev;
      const target = prev.nodes[nodeId];
      if (target?.parentId) {
        setLastChildByParent((m) => ({ ...m, [target.parentId!]: nodeId }));
      }
      return { ...prev, activeNodeId: nodeId };
    });
  }, []);

  // Resolve the exact child `↓` will step into (last-visited child under active node, else first child)
  const nextDownTargetId = useMemo(() => {
    if (!tree) return null;
    const active = tree.nodes[tree.activeNodeId];
    if (!active || active.children.length === 0) return null;
    const remembered = lastChildByParent[active.id];
    if (remembered && active.children.includes(remembered) && tree.nodes[remembered]) {
      return remembered;
    }
    return active.children.find((cid) => Boolean(tree.nodes[cid])) ?? null;
  }, [lastChildByParent, tree]);

  // Inline New Loom creation (zero browser window.prompt!)
  const handleCreateNamedTree = async (titleInput?: string) => {
    window.getSelection()?.removeAllRanges();
    abortRef.current?.abort();
    horizonAbortRef.current?.abort();
    loopDiffAbortRef.current?.abort();
    await flushPendingSave();
    undoStackRef.current = [];
    redoStackRef.current = [];
    const clean = (titleInput ?? newLoomTitle).trim() || `Loom ${trees.length + 1}`;
    const created = await createTree(clean, "");
    lastSavedTreeRef.current = created;
    setTree(created);
    setNewLoomTitle("");
    setHoistRootId(null);
    setMode("loom");
    const res = await listTrees();
    setTrees(res.trees);
    setShowTreeDrawer(false);
  };

  const handleOpenTree = async (treeId: string) => {
    window.getSelection()?.removeAllRanges();
    abortRef.current?.abort();
    horizonAbortRef.current?.abort();
    loopDiffAbortRef.current?.abort();
    await flushPendingSave();
    undoStackRef.current = [];
    redoStackRef.current = [];
    const loaded = await getTree(treeId);
    lastSavedTreeRef.current = loaded;
    setTree(loaded);
    setHoistRootId(null);
    setLastGenStats(null);
    setShowTreeDrawer(false);
  };

  const handleDeleteTree = async (treeId: string) => {
    window.getSelection()?.removeAllRanges();
    if (pendingSaveTreeRef.current?.id === treeId) {
      pendingSaveTreeRef.current = null;
    }
    if (tree?.id === treeId) {
      abortRef.current?.abort();
      horizonAbortRef.current?.abort();
      loopDiffAbortRef.current?.abort();
      undoStackRef.current = [];
      redoStackRef.current = [];
    }
    await deleteTree(treeId);
    const res = await listTrees();
    setTrees(res.trees);
    if (tree?.id === treeId) {
      const nextId = res.trees[0]?.id;
      const nextTree = nextId ? await getTree(nextId) : await createTree("Untitled Loom", "");
      lastSavedTreeRef.current = nextTree;
      setTree(nextTree);
      setHoistRootId(null);
    }
    showToast("Deleted loom");
  };

  const handleRenameTree = async (treeId: string, nextTitleRaw: string) => {
    const nextTitle = nextTitleRaw.trim();
    setRenamingTreeId(null);
    if (!nextTitle) return;
    await patchTree(treeId, { title: nextTitle });
    if (tree?.id === treeId) {
      const updated = { ...tree, title: nextTitle };
      lastSavedTreeRef.current = updated;
      setTree(updated);
    }
    const res = await listTrees();
    setTrees(res.trees);
    showToast(`Renamed to "${nextTitle}"`);
  };

  const handleExportMarkdown = () => {
    if (!tree) return;
    const full = getLineageText(tree, tree.activeNodeId);
    const md = `# ${tree.title}\n\n${full}\n`;
    const blob = new Blob([md], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${tree.title.replace(/[^a-z0-9-_]+/gi, "_").toLowerCase()}.md`;
    a.click();
    URL.revokeObjectURL(url);
    showToast("Exported Markdown");
  };

  const handleExportJson = () => {
    if (!tree) return;
    const blob = new Blob([JSON.stringify(tree, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${tree.title.replace(/[^a-z0-9-_]+/gi, "_").toLowerCase()}.loom.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleImportJson = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = async () => {
      try {
        const parsed = JSON.parse(String(reader.result)) as LoomTree;
        if (!parsed.nodes || !parsed.rootId) throw new Error("Invalid loom JSON");
        parsed.id = `tree_${Math.random().toString(36).slice(2, 10)}`;
        await saveTree(parsed);
        lastSavedTreeRef.current = parsed;
        setTree(parsed);
        const res = await listTrees();
        setTrees(res.trees);
        showToast(`Imported "${parsed.title}"`);
      } catch (err) {
        showToast(`Import failed: ${(err as Error).message}`);
      }
    };
    reader.readAsText(file);
    e.target.value = "";
  };

  // Consistent vertical-time keyboard physics + drawer/palette modal trapping
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Alt") {
        setAltPeek(true);
        return;
      }

      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setShowTreeDrawer(false);
        setContextMenu(null);
        setThemeMenuOpen(false);
        setPaletteOpen((v) => !v);
        return;
      }

      const target = e.target as HTMLElement;
      const inRangeInput =
        target.tagName === "INPUT" && (target as HTMLInputElement).type === "range";
      const inInput =
        target.tagName === "TEXTAREA" ||
        (target.tagName === "INPUT" && !inRangeInput) ||
        target.isContentEditable;

      // macOS Undo / Redo (⌘Z / ⇧⌘Z) outside text inputs
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "z" && !inInput) {
        e.preventDefault();
        if (e.shiftKey) handleRedo();
        else handleUndo();
        return;
      }

      if (e.key === "Escape") {
        if (contextMenu) {
          setContextMenu(null);
          return;
        }
        if (themeMenuOpen) {
          setThemeMenuOpen(false);
          return;
        }
        if (paletteOpen) {
          setPaletteOpen(false);
          return;
        }
        if (showTreeDrawer) {
          setShowTreeDrawer(false);
          return;
        }
        if (isGenerating) {
          e.preventDefault();
          handleStop();
          return;
        }
        if (mode !== "loom") {
          e.preventDefault();
          switchMode("loom");
          return;
        }
      }

      // Trap global shortcuts while modal drawer, menu, or palette is open
      if (paletteOpen || showTreeDrawer || contextMenu) return;

      if ((e.metaKey || e.ctrlKey) && e.key === "Enter" && !inInput) {
        e.preventDefault();
        handleSprout();
        return;
      }

      if (inInput) return;

      if (e.key === "m" || e.key === "M") {
        switchMode(mode === "map" ? "loom" : "map");
        return;
      }
      if (e.key === "i" || e.key === "I" || e.key === "s" || e.key === "S") {
        switchMode(mode === "scope" ? "loom" : "scope");
        return;
      }
      if (e.key === "[") {
        setShowMinimap((v) => !v);
        return;
      }
      if (e.key === "]") {
        setShowHorizon((v) => !v);
        return;
      }
      if (e.key === "/") {
        e.preventDefault();
        setShowTreeDrawer(false);
        setContextMenu(null);
        setThemeMenuOpen(false);
        // Defer mount by one tick so the triggering '/' keystroke never lands in the autofocused input
        window.setTimeout(() => setPaletteOpen(true), 0);
        return;
      }
      if (e.key === "k" || e.key === "K") {
        if (treeRef.current) handleToggleBookmark(treeRef.current.activeNodeId);
        return;
      }
      if (e.key === "h" || e.key === "H") {
        if (treeRef.current) handleToggleHoist(treeRef.current.activeNodeId);
        return;
      }
      if (e.key === "Enter" && mode === "map") {
        e.preventDefault();
        switchMode("loom");
        return;
      }

      // Direct 1-9 jump into visible child branch from active turn
      if (
        (mode === "loom" || mode === "map") &&
        treeRef.current &&
        e.key >= "1" &&
        e.key <= "9" &&
        !e.metaKey &&
        !e.ctrlKey &&
        !e.altKey
      ) {
        const cur = treeRef.current;
        const active = cur.nodes[cur.activeNodeId];
        const idx = Number(e.key) - 1;
        const childId = active?.children[idx];
        if (childId && cur.nodes[childId]) {
          e.preventDefault();
          synthAudio.playTimeStep("down");
          handleSelectNode(childId);
          return;
        }
      }

      // Vertical time (↑/↓) & horizontal branch selection/stepping (←/→)
      // (preserve native arrow scrubbing when a range slider is focused)
      if (
        !inRangeInput &&
        (mode === "loom" || mode === "map") &&
        treeRef.current &&
        ["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"].includes(e.key)
      ) {
        const cur = treeRef.current;
        const active = cur.nodes[cur.activeNodeId];
        if (!active) return;

        if (e.key === "ArrowUp" && active.parentId) {
          e.preventDefault();
          // Remember this exact branch so it stays highlighted below the parent!
          setLastChildByParent((m) => ({ ...m, [active.parentId!]: active.id }));
          synthAudio.playTimeStep("up");
          handleSelectNode(active.parentId);
        } else if (e.key === "ArrowDown" && active.children.length > 0) {
          e.preventDefault();
          const remembered = lastChildByParent[active.id];
          const targetId =
            remembered && active.children.includes(remembered) && cur.nodes[remembered]
              ? remembered
              : active.children[0];
          synthAudio.playTimeStep("down");
          handleSelectNode(targetId);
        } else if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
          const delta = e.key === "ArrowLeft" ? -1 : 1;

          // In Write view, when the current turn has visible children below (and Shift isn't held),
          // ←/→ scrubs the golden ↓ selector across those children so you can compare all of them before descending!
          if (mode === "loom" && !e.shiftKey && active.children.length > 1) {
            e.preventDefault();
            const children = active.children.filter((cid) => Boolean(cur.nodes[cid]));
            const curTarget = lastChildByParent[active.id];
            const curIdx = Math.max(0, children.indexOf(curTarget));
            const nextIdx = (curIdx + delta + children.length) % children.length;
            const nextChildId = children[nextIdx];
            setLastChildByParent((m) => ({ ...m, [active.id]: nextChildId }));
            synthAudio.playSiblingFlip(nextIdx);
          } else if (active.parentId) {
            // In Map view, on a leaf turn, or with Shift+←/→: step directly between siblings
            const sibs = cur.nodes[active.parentId]?.children ?? [];
            const pos = sibs.indexOf(active.id);
            if (pos !== -1 && sibs.length > 1) {
              e.preventDefault();
              const nextIdx = (pos + delta + sibs.length) % sibs.length;
              synthAudio.playSiblingFlip(nextIdx);
              handleSelectNode(sibs[nextIdx]);
            }
          }
        }
      }
    };

    const onKeyUp = (e: KeyboardEvent) => {
      if (e.key === "Alt") setAltPeek(false);
    };
    const onBlur = () => setAltPeek(false);

    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    window.addEventListener("blur", onBlur);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
      window.removeEventListener("blur", onBlur);
    };
  }, [
    contextMenu,
    handleRedo,
    handleSelectNode,
    handleSprout,
    handleStop,
    handleToggleBookmark,
    handleToggleHoist,
    handleUndo,
    isGenerating,
    lastChildByParent,
    mode,
    paletteOpen,
    showTreeDrawer,
    switchMode,
    themeMenuOpen,
  ]);

  const contextMenuItems: ContextMenuItem[] = useMemo(() => {
    if (!contextMenu || !tree) return [];
    const node = tree.nodes[contextMenu.nodeId];
    if (!node) return [];
    const isRoot = node.id === tree.rootId;
    return [
      {
        id: "open",
        label: "Open in Write",
        action: () => {
          handleSelectNode(node.id);
          switchMode("loom");
        },
      },
      {
        id: "branch",
        label: "Branch from here",
        shortcut: modKey("↵"),
        action: () => {
          handleSelectNode(node.id);
          handleSprout(node.id);
        },
      },
      {
        id: "inspect",
        label: "Inspect at this point",
        shortcut: "I",
        action: () => {
          handleSelectNode(node.id);
          switchMode("scope");
        },
      },
      {
        id: "bookmark",
        label: node.bookmarked ? "Remove bookmark" : "Bookmark",
        shortcut: "K",
        dividerBefore: true,
        action: () => handleToggleBookmark(node.id),
      },
      {
        id: "hoist",
        label: hoistRootId === node.id ? "Show full tree" : "Focus subtree",
        shortcut: "H",
        action: () => handleToggleHoist(node.id),
      },
      {
        id: "copy",
        label: "Copy full text from Start",
        action: () => {
          const full = getLineageText(tree, node.id);
          navigator.clipboard?.writeText(full).then(
            () => showToast("Copied full path to clipboard"),
            () => showToast("Clipboard copy failed")
          );
        },
      },
      ...(!isRoot
        ? [
            {
              id: "delete",
              label: "Delete branch",
              danger: true,
              dividerBefore: true,
              action: () => handleDeleteNode(node.id),
            },
          ]
        : []),
    ];
  }, [
    contextMenu,
    handleDeleteNode,
    handleSelectNode,
    handleSprout,
    handleToggleBookmark,
    handleToggleHoist,
    hoistRootId,
    showToast,
    switchMode,
    tree,
  ]);

  const searchableNodes: SearchableNode[] = useMemo(() => {
    if (!tree) return [];
    const depths = buildNodeDepthMap(tree);
    return Object.values(tree.nodes)
      .filter((n) => depths.has(n.id))
      .map((n) => ({
        id: n.id,
        depth: depths.get(n.id) ?? 0,
        text: n.text || "",
        bookmarked: Boolean(n.bookmarked),
        source: n.source,
      }))
      .sort((a, b) => a.depth - b.depth);
  }, [tree]);

  const paletteCommands: PaletteCommand[] = useMemo(
    () => [
      { id: "sprout", label: "Generate Branches", hint: "Create parallel continuations at cursor", shortcut: modKey("↵"), action: () => handleSprout() },
      { id: "mode-loom", label: "Write View", hint: "Focused reading and branching", action: () => switchMode("loom") },
      { id: "mode-map", label: "Map View", hint: "Full-screen vertical tree map", shortcut: "M", action: () => switchMode("map") },
      {
        id: "mode-scope",
        label: "Inspect View",
        hint: canLoopControl
          ? "Probability tree, loop passes, and side-by-side comparison"
          : "Probability tree and next-word odds",
        shortcut: "I",
        action: () => switchMode("scope"),
      },
      { id: "toggle-minimap", label: showMinimap ? "Hide Map Sidebar" : "Show Map Sidebar", shortcut: "[", action: () => setShowMinimap((v) => !v) },
      { id: "toggle-horizon", label: showHorizon ? "Hide Lookahead Panel" : "Show Lookahead Panel", hint: "Live next-phrase previews at cursor", shortcut: "]", action: () => setShowHorizon((v) => !v) },
      { id: "focus-mode", label: "Focus Mode (Hide Sidebars)", hint: "Clean reading column only", action: () => { setShowMinimap(false); setShowHorizon(false); switchMode("loom"); } },
      { id: "lens-clean", label: "Highlight: Off", hint: "Plain text without color overlays", action: () => setLens("clean") },
      { id: "lens-surprise", label: "Highlight: Word Odds", hint: "Highlight uncertain words and show uncertainty bar", action: () => setLens("surprise") },
      ...(canLoopControl
        ? [{ id: "lens-loop", label: "Highlight: Loop Impact", hint: "Highlight words changed by 3× looping", action: () => setLens("loop") }]
        : []),
      ...THEMES.map((t) => ({
        id: `theme-${t.id}`,
        label: `Theme: ${t.name}`,
        hint: `${t.kind === "light" ? "Light" : "Dark"} palette`,
        action: () => setTheme(t.id),
      })),
      { id: "undo", label: "Undo", shortcut: modKey("Z"), action: handleUndo },
      { id: "redo", label: "Redo", shortcut: shiftModKey("Z"), action: handleRedo },
      { id: "reset-layout", label: "Reset Panel Widths", action: () => { setMapWidth(176); setHorizonWidth(296); } },
      { id: "font", label: serifFont ? "Use Monospace Prose" : "Use Theme Default Prose", action: () => setSerifFont((v) => !v) },
      { id: "audio", label: audioOn ? "Mute Interface Sounds" : "Enable Subtle Interface Sounds", action: toggleAudio },
      { id: "hoist", label: hoistRootId ? "Show Full Tree" : "Focus Current Subtree", shortcut: "H", action: () => tree && handleToggleHoist(tree.activeNodeId) },
      { id: "bookmark", label: "Toggle Bookmark", shortcut: "K", action: () => tree && handleToggleBookmark(tree.activeNodeId) },
      { id: "prune-empty", label: "Remove Empty Branches", hint: "Clean up any 0-token placeholder nodes", action: () => handlePruneEmpty() },
      { id: "open-drawer", label: "Documents / New Document…", action: () => setShowTreeDrawer(true) },
      {
        id: "rename-doc",
        label: "Rename Current Document…",
        action: () => {
          if (!tree) return;
          setShowTreeDrawer(true);
          setRenamingTreeId(tree.id);
          setRenameDraft(tree.title);
        },
      },
      { id: "export-md", label: "Export Story as Markdown (.md)", hint: "Clean prose from Start to current turn", action: handleExportMarkdown },
      { id: "export", label: "Export Document JSON", action: handleExportJson },
      ...(canPrefixCache
        ? [{ id: "clear-kv", label: "Clear Model Prefix Cache", action: () => clearPrefixCache().then(setStatus) }]
        : []),
    ],
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [showMinimap, showHorizon, hoistRootId, tree, audioOn, serifFont, canLoopControl, canPrefixCache]
  );

  const activeThemeMeta = THEMES.find((t) => t.id === theme) ?? THEMES[0];

  const statusColor =
    status?.status === "ready"
      ? "var(--focus)"
      : status?.status === "loading"
        ? "var(--accent)"
        : status?.status === "error"
          ? "var(--sig-low)"
          : "var(--text-dim)";

  const statusTooltip =
    status?.status === "ready"
      ? status.backend === "openai-http"
        ? `${status.modelId} · HTTP (${status.apiBase || "completions API"})`
        : `${status.modelId} · ${status.activeMemoryGb ?? 0} GB memory · ${status.prefixCacheEntries ?? 0} cached prefixes`
      : status?.error || "Connecting to model…";

  return (
    <div className="loom-shell">
      {/* Calm, Self-Explanatory Top Bar */}
      <header className="topbar">
        <div className="topbar-left">
          <div className="brand" title={statusTooltip}>
            <span
              className={`status-indicator ${status?.status === "loading" ? "pulsing" : ""}`}
              style={{ backgroundColor: statusColor }}
            />
            <span className="brand-name">Inky</span>
          </div>

          <button
            className="tree-picker-btn"
            onClick={() => setShowTreeDrawer((v) => !v)}
            title="Switch or create documents"
          >
            <FolderOpen size={13} />
            <span className="tree-picker-title">{tree?.title ?? "Loading…"}</span>
          </button>

          {status?.status === "error" && (
            <button
              className="btn-ghost btn-xs"
              onClick={() => triggerModelLoad().then(setStatus)}
              title="Retry loading model"
            >
              <RefreshCw size={12} /> Retry
            </button>
          )}
        </div>

        {/* Center: 3 Plain, Unmistakable Views (Write · Map · Inspect) */}
        <div className="topbar-center">
          <div className="synth-modes">
            <button
              className={`synth-mode-btn ${mode === "loom" ? "active" : ""}`}
              onClick={() => switchMode("loom")}
            >
              <Layers size={12} />
              <span>Write</span>
            </button>
            <button
              className={`synth-mode-btn ${mode === "map" ? "active" : ""}`}
              onClick={() => switchMode("map")}
              title="Full-screen vertical tree map (M)"
            >
              <MapIcon size={12} />
              <span>Map</span>
              <kbd>M</kbd>
            </button>
            <button
              className={`synth-mode-btn ${mode === "scope" ? "active" : ""}`}
              onClick={() => switchMode("scope")}
              title={canLoopControl ? "Probability tree & loop pass comparison (I)" : "Probability tree & next-word odds (I)"}
            >
              <Compass size={12} />
              <span>Inspect</span>
              <kbd>I</kbd>
            </button>
          </div>
        </div>

        {/* Right: Highlight selector + Sidebars + Command Palette */}
        <div className="topbar-right">
          <div
            className="lens-group"
            title={
              canLoopControl
                ? `Highlight uncertain words or words changed by looping (hold ${ALT_KEY} to peek)`
                : `Highlight uncertain words (hold ${ALT_KEY} to peek)`
            }
          >
            {(canLoopControl
              ? (["clean", "surprise", "loop"] as LensMode[])
              : (["clean", "surprise"] as LensMode[])
            ).map((l) => (
              <button
                key={l}
                className={`lens-pill ${effectiveLens === l ? "active" : ""} ${
                  l === "loop" ? "is-loop" : ""
                }`}
                onClick={() => setLens(l)}
              >
                {l === "clean" ? "Off" : l === "surprise" ? "Odds" : "Loops"}
              </button>
            ))}
          </div>

          {mode === "loom" && (
            <div className="rail-toggles">
              <button
                className={`rail-btn ${showMinimap ? "active" : ""}`}
                onClick={() => setShowMinimap((v) => !v)}
                title="Toggle Map sidebar ([)"
              >
                <PanelLeft size={13} />
              </button>
              <button
                className={`rail-btn ${showHorizon ? "active" : ""}`}
                onClick={() => setShowHorizon((v) => !v)}
                title="Toggle Lookahead panel (])"
              >
                <PanelRight size={13} />
              </button>
            </div>
          )}

          <div className="theme-switcher">
            <button
              className="theme-trigger"
              onClick={() => setThemeMenuOpen((v) => !v)}
              title={`Theme: ${activeThemeMeta.name}`}
            >
              <span
                className="theme-swatch-dot"
                style={{
                  background: activeThemeMeta.swatchBg,
                  borderColor: activeThemeMeta.swatchAccent,
                }}
              />
              <span>{activeThemeMeta.name}</span>
            </button>
            {themeMenuOpen && (
              <div className="theme-menu">
                {(["light", "dark"] as const).map((group) => (
                  <React.Fragment key={group}>
                    <div className="theme-group-label">
                      {group === "light" ? "Light" : "Dark"}
                    </div>
                    {THEMES.filter((t) => t.kind === group).map((t) => (
                      <button
                        key={t.id}
                        className={`theme-option ${t.id === theme ? "active" : ""}`}
                        onClick={() => {
                          setTheme(t.id);
                          setThemeMenuOpen(false);
                        }}
                      >
                        <span
                          className="theme-swatch-dot"
                          style={{
                            background: t.swatchBg,
                            borderColor: t.swatchAccent,
                          }}
                        />
                        <span className="theme-opt-name">{t.name}</span>
                        <span className="theme-opt-kind">{t.subtitle}</span>
                      </button>
                    ))}
                  </React.Fragment>
                ))}
              </div>
            )}
          </div>

          <button
            className="cmdk-btn"
            onClick={() => setPaletteOpen(true)}
            title={isMobile ? "Search passages, bookmarks, or commands" : `Commands & Search (${modKey("K")} or /)`}
          >
            {isMobile ? (
              <Search size={14} />
            ) : IS_APPLE ? (
              <>
                <Command size={12} />
                <span>K</span>
              </>
            ) : (
              <span>Ctrl+K</span>
            )}
          </button>
        </div>
      </header>

      {/* Calm first-run / connection status banner (hidden once ready) */}
      {(serverOffline || status?.status === "loading" || status?.status === "error") && (
        <div className={`system-banner ${status?.status === "error" || serverOffline ? "is-warn" : ""}`}>
          <Activity size={13} className={status?.status === "loading" ? "spin" : ""} />
          <span>
            {serverOffline
              ? "Reconnecting to Inky server…"
              : status?.status === "loading"
                ? status.backend === "openai-http"
                  ? `Connecting to ${status.apiBase || "model server"}…`
                  : `Loading ${status.modelId || "model"} into unified memory… (first launch downloads ~19.6 GB)`
                : `Model load error: ${status?.error || "unknown error"}`}
          </span>
          {status?.status === "error" && (
            <button
              className="btn-secondary btn-xs"
              onClick={() => triggerModelLoad().then(setStatus)}
            >
              Retry
            </button>
          )}
        </div>
      )}

      {/* Main Viewport */}
      <main className="workspace">
        {!tree ? (
          <div className="empty-loading">
            <Activity size={18} className="spin" />
            <span>Connecting to Inky…</span>
          </div>
        ) : mode === "loom" ? (
          <div className="loom-stage">
            {showMinimap && !isMobile && (
              <>
                <VerticalMap
                  tree={tree}
                  activePathIds={activePathIds}
                  streamingNodeIds={streamingNodeIds}
                  lens={effectiveLens}
                  hoistRootId={hoistRootId}
                  nextDownTargetId={nextDownTargetId}
                  syncedHoverId={hoveredNodeId}
                  onHoverNode={setHoveredNodeId}
                  compact={true}
                  panelWidth={Math.min(mapWidth, Math.max(150, Math.round(viewportW * 0.42)))}
                  onSelectNode={(nid) => {
                    synthAudio.playTimeStep("down");
                    handleSelectNode(nid);
                  }}
                  onNodeContextMenu={(nid, x, y) =>
                    setContextMenu({ nodeId: nid, x, y })
                  }
                  onExpandFullMap={() => switchMode("map")}
                />
                <div
                  className="panel-resizer"
                  onMouseDown={startResizeMap}
                  onDoubleClick={() => setMapWidth(176)}
                  title="Drag to resize Map · double-click to reset"
                />
              </>
            )}

            <LoomColumn
              tree={tree}
              lineage={lineage}
              lens={effectiveLens}
              loopControl={canLoopControl}
              defaultNumPasses={defaultNumPasses}
              slidingWindowSize={status?.slidingWindowSize ?? null}
              loopDiffLoading={loopDiffLoading}
              onCycleLens={() =>
                setLens((cur) => {
                  if (cur === "clean") return "surprise";
                  if (cur === "surprise") return canLoopControl ? "loop" : "clean";
                  return "clean";
                })
              }
              serifFont={serifFont}
              isGenerating={isGenerating}
              streamingNodeIds={streamingNodeIds}
              hoveredHorizon={hoveredHorizon}
              nextDownTargetId={nextDownTargetId}
              syncedHoverId={hoveredNodeId}
              onHoverNode={setHoveredNodeId}
              lastGenStats={lastGenStats}
              onSelectNode={(nid) => {
                synthAudio.playSiblingFlip(0);
                handleSelectNode(nid);
              }}
              onUpdateNodeText={handleUpdateNodeText}
              onAppendHumanText={handleAppendHumanText}
              onSprout={handleSprout}
              onForkAtToken={handleForkAtToken}
              onToggleBookmark={handleToggleBookmark}
              onAnalyzeLoopDiff={handleAnalyzeLoopDiff}
              onPruneEmptyChildren={(pid) => handlePruneEmpty(pid)}
              onNodeContextMenu={(nid, x, y) =>
                setContextMenu({ nodeId: nid, x, y })
              }
            />

            {showHorizon && !isCompactLayout && (
              <>
                <div
                  className="panel-resizer"
                  onMouseDown={startResizeHorizon}
                  onDoubleClick={() => setHorizonWidth(296)}
                  title="Drag to resize Lookahead · double-click to reset"
                />
                <HorizonRail
                  horizon={horizon}
                  loading={horizonLoading}
                  isGenerating={isGenerating}
                  numPasses={sampler.numPasses}
                  loopControl={canLoopControl}
                  panelWidth={horizonWidth}
                  onRefresh={refreshHorizon}
                  onHoverHorizon={setHoveredHorizon}
                  onAdoptHorizon={handleAdoptHorizon}
                  onClose={() => {
                    setHoveredHorizon(null);
                    setShowHorizon(false);
                  }}
                />
              </>
            )}

            {showHorizon && isCompactLayout && (
              <div
                className="horizon-overlay-backdrop"
                onClick={() => {
                  setHoveredHorizon(null);
                  setShowHorizon(false);
                }}
              >
                <div
                  className="horizon-overlay-sheet"
                  onClick={(e) => e.stopPropagation()}
                >
                  <HorizonRail
                    horizon={horizon}
                    loading={horizonLoading}
                    isGenerating={isGenerating}
                    numPasses={sampler.numPasses}
                    loopControl={canLoopControl}
                    onRefresh={refreshHorizon}
                    onHoverHorizon={setHoveredHorizon}
                    onAdoptHorizon={(item) => {
                      handleAdoptHorizon(item);
                      setShowHorizon(false);
                    }}
                    onClose={() => {
                      setHoveredHorizon(null);
                      setShowHorizon(false);
                    }}
                  />
                </div>
              </div>
            )}
          </div>
        ) : mode === "map" ? (
          <VerticalMap
            tree={tree}
            activePathIds={activePathIds}
            streamingNodeIds={streamingNodeIds}
            lens={effectiveLens}
            hoistRootId={hoistRootId}
            nextDownTargetId={nextDownTargetId}
            compact={false}
            onSelectNode={(nid) => {
              synthAudio.playTimeStep("down");
              handleSelectNode(nid);
            }}
            onEnterLoom={(nid) => {
              handleSelectNode(nid);
              switchMode("loom");
            }}
            onNodeContextMenu={(nid, x, y) =>
              setContextMenu({ nodeId: nid, x, y })
            }
            onToggleBookmark={handleToggleBookmark}
            onToggleHoist={handleToggleHoist}
            onDeleteNode={handleDeleteNode}
          />
        ) : (
          <ScopeView
            promptText={activePromptText}
            sampler={sampler}
            modelReady={status?.status === "ready"}
            loopControl={canLoopControl}
            onSamplerChange={setSampler}
            onAdoptTextBranch={handleAdoptScopeBranch}
            onForkFromTokenId={handleForkFromScopeToken}
            onForkFromConePath={handleForkFromConePath}
          />
        )}
      </main>

      {/* Bottom Transport Bar */}
      {mode !== "scope" ? (
        <SamplerBar
          sampler={sampler}
          isGenerating={isGenerating}
          modelReady={!serverOffline && status?.status === "ready"}
          loopControl={canLoopControl}
          onChange={setSampler}
          onSprout={() => handleSprout()}
          onStop={handleStop}
        />
      ) : (
        <div className="scope-footer-whisper">
          <span>
            {canLoopControl
              ? "Click any word in the probability tree or choose Use Branch to return to Write view"
              : "Click any word in the probability tree to branch and return to Write view"}
          </span>
          <span className="font-mono">Esc → Write · {modKey("K")} → Commands</span>
        </div>
      )}

      {/* Thumb-zone Mobile Navigation Dock (< 720px) */}
      {isMobile && (
        <nav className="mobile-nav-bar" aria-label="Views">
          <button
            className={`mobile-nav-btn ${mode === "loom" && !showHorizon ? "active" : ""}`}
            onClick={() => {
              setShowHorizon(false);
              switchMode("loom");
            }}
          >
            <Layers size={15} />
            <span>Write</span>
          </button>
          <button
            className={`mobile-nav-btn ${mode === "map" ? "active" : ""}`}
            onClick={() => {
              setShowHorizon(false);
              switchMode("map");
            }}
          >
            <MapIcon size={15} />
            <span>Map</span>
          </button>
          <button
            className={`mobile-nav-btn ${mode === "loom" && showHorizon ? "active" : ""}`}
            onClick={() => {
              if (mode !== "loom") switchMode("loom");
              setShowHorizon((v) => !v);
            }}
          >
            <PanelRight size={15} />
            <span>Lookahead</span>
          </button>
          <button
            className={`mobile-nav-btn ${mode === "scope" ? "active" : ""}`}
            onClick={() => {
              setShowHorizon(false);
              switchMode("scope");
            }}
          >
            <Compass size={15} />
            <span>Inspect</span>
          </button>
        </nav>
      )}

      {/* Documents Drawer */}
      {showTreeDrawer && (
        <div className="drawer-backdrop" onClick={() => setShowTreeDrawer(false)}>
          <div className="tree-drawer" onClick={(e) => e.stopPropagation()}>
            <div className="drawer-head">
              <div className="drawer-title">
                <Layers size={14} />
                <span>Documents</span>
              </div>
              <div style={{ display: "flex", gap: 4 }}>
                <button className="btn-ghost btn-xs" onClick={handleExportMarkdown} title="Export current story as Markdown (.md)">
                  <FileText size={13} />
                </button>
                <button className="btn-ghost btn-xs" onClick={handleExportJson} title="Export full tree as JSON">
                  <Download size={13} />
                </button>
                <label className="btn-ghost btn-xs import-label" title="Import JSON">
                  <Upload size={13} />
                  <input type="file" accept=".json" onChange={handleImportJson} hidden />
                </label>
                <button
                  className="btn-ghost btn-xs"
                  onClick={() => setShowTreeDrawer(false)}
                  title="Close (Esc)"
                >
                  <X size={14} />
                </button>
              </div>
            </div>

            <form
              className="drawer-new-form"
              onSubmit={(e) => {
                e.preventDefault();
                handleCreateNamedTree();
              }}
            >
              <input
                className="drawer-new-input"
                value={newLoomTitle}
                onChange={(e) => setNewLoomTitle(e.target.value)}
                placeholder="New document title…"
              />
              <button type="submit" className="btn-primary btn-sm">
                <Plus size={12} /> New
              </button>
            </form>

            <div className="drawer-list">
              {trees.map((t) => {
                const isRenaming = renamingTreeId === t.id;
                return (
                  <div
                    key={t.id}
                    className={`drawer-item ${tree?.id === t.id ? "active" : ""}`}
                    onClick={() => {
                      if (!isRenaming) handleOpenTree(t.id);
                    }}
                  >
                    <div className="drawer-item-top">
                      {isRenaming ? (
                        <input
                          className="drawer-rename-input"
                          value={renameDraft}
                          autoFocus
                          onClick={(e) => e.stopPropagation()}
                          onChange={(e) => setRenameDraft(e.target.value)}
                          onBlur={() => handleRenameTree(t.id, renameDraft)}
                          onKeyDown={(e) => {
                            if (e.key === "Enter") {
                              e.preventDefault();
                              handleRenameTree(t.id, renameDraft);
                            } else if (e.key === "Escape") {
                              setRenamingTreeId(null);
                            }
                          }}
                        />
                      ) : (
                        <span className="drawer-item-title">{t.title}</span>
                      )}
                      <span className="drawer-item-count">
                        {t.nodeCount} {t.nodeCount === 1 ? "node" : "nodes"}
                      </span>
                    </div>
                    <div className="drawer-item-preview">{t.preview || "(empty root)"}</div>
                    <div className="drawer-item-actions">
                      {confirmDeleteTreeId === t.id ? (
                        <span
                          className="drawer-confirm-delete"
                          onClick={(e) => e.stopPropagation()}
                        >
                          <button
                            className="drawer-confirm-btn"
                            onClick={() => {
                              setConfirmDeleteTreeId(null);
                              handleDeleteTree(t.id);
                            }}
                          >
                            Delete
                          </button>
                          <button
                            className="drawer-cancel-btn"
                            onClick={() => setConfirmDeleteTreeId(null)}
                          >
                            Cancel
                          </button>
                        </span>
                      ) : (
                        <>
                          <button
                            className="drawer-action-btn"
                            title="Rename document"
                            onClick={(e) => {
                              e.stopPropagation();
                              setConfirmDeleteTreeId(null);
                              setRenamingTreeId(t.id);
                              setRenameDraft(t.title);
                            }}
                          >
                            <Pencil size={11} />
                          </button>
                          <button
                            className="drawer-action-btn danger"
                            title="Delete document"
                            onClick={(e) => {
                              e.stopPropagation();
                              setConfirmDeleteTreeId(t.id);
                            }}
                          >
                            <Trash2 size={12} />
                          </button>
                        </>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      )}

      <CommandPalette
        open={paletteOpen}
        commands={paletteCommands}
        nodes={searchableNodes}
        onSelectNode={(nid) => {
          synthAudio.playTimeStep("down");
          handleSelectNode(nid);
        }}
        onClose={() => setPaletteOpen(false)}
      />

      {contextMenu && contextMenuItems.length > 0 && (
        <ContextMenu
          x={contextMenu.x}
          y={contextMenu.y}
          items={contextMenuItems}
          onClose={() => setContextMenu(null)}
        />
      )}

      {toast && <div className="toast">{toast}</div>}
    </div>
  );
}
