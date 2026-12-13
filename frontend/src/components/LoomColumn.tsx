import React, { useEffect, useRef, useState } from "react";
import {
  ArrowUp,
  Bookmark,
  Check,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ChevronUp,
  GitBranch,
  Plus,
  Trash2,
  X,
} from "lucide-react";
import type {
  HorizonItem,
  LensMode,
  LoomNode,
  LoomTree,
  TopKOption,
} from "../types";
import {
  avgNodeEntropy,
  formatTokenVisible,
  probAccentColor,
} from "../utils/tree";
import { modKey } from "../utils/platform";
import { TokenHeatmapText } from "./TokenHeatmapText";

interface LoomColumnProps {
  tree: LoomTree;
  lineage: LoomNode[];
  lens: LensMode;
  loopControl?: boolean;
  defaultNumPasses?: number;
  slidingWindowSize?: number | null;
  loopDiffLoading: boolean;
  onCycleLens?: () => void;
  serifFont: boolean;
  isGenerating: boolean;
  streamingNodeIds: Set<string>;
  hoveredHorizon: HorizonItem | null;
  nextDownTargetId: string | null;
  syncedHoverId: string | null;
  onHoverNode: (nodeId: string | null) => void;
  lastGenStats: {
    parentId?: string;
    childIds?: string[];
    tokensPerSec?: number;
    cachedTokens?: number;
    promptTokens?: number;
    prefillMs?: number;
    batched?: boolean;
  } | null;
  onSelectNode: (nodeId: string) => void;
  onUpdateNodeText: (nodeId: string, newText: string, asFork: boolean) => void;
  onAppendHumanText: (parentId: string, text: string) => void;
  onSprout: (nodeId: string) => void;
  onForkAtToken: (nodeId: string, tokenIndex: number, chosen: TopKOption) => void;
  onToggleBookmark: (nodeId: string) => void;
  onAnalyzeLoopDiff: (nodeId: string) => void;
  onPruneEmptyChildren: (parentId: string) => void;
  onNodeContextMenu?: (nodeId: string, x: number, y: number) => void;
}

export const LoomColumn: React.FC<LoomColumnProps> = ({
  tree,
  lineage,
  lens,
  loopControl = true,
  defaultNumPasses = 3,
  slidingWindowSize = null,
  loopDiffLoading,
  onCycleLens,
  serifFont,
  isGenerating,
  streamingNodeIds,
  hoveredHorizon,
  nextDownTargetId,
  syncedHoverId,
  onHoverNode,
  lastGenStats,
  onSelectNode,
  onUpdateNodeText,
  onAppendHumanText,
  onSprout,
  onForkAtToken,
  onToggleBookmark,
  onAnalyzeLoopDiff,
  onPruneEmptyChildren,
  onNodeContextMenu,
}) => {
  const activeNode = tree.nodes[tree.activeNodeId];
  const [editingNodeId, setEditingNodeId] = useState<string | null>(null);
  const [editDraft, setEditDraft] = useState("");
  const [appendDraft, setAppendDraft] = useState("");
  const [showAppend, setShowAppend] = useState(false);
  const [sparkHoverIdx, setSparkHoverIdx] = useState<number | null>(null);
  const [sparkOpenIdx, setSparkOpenIdx] = useState<number | null>(null);
  const [dockHeight, setDockHeight] = useState<number>(() => {
    const saved = Number(localStorage.getItem("inky_branches_height"));
    return saved >= 145 && saved <= 480 ? saved : 252;
  });
  const [swipeDragX, setSwipeDragX] = useState(0);
  const [swipeSettling, setSwipeSettling] = useState(false);
  const [swipeAnim, setSwipeAnim] = useState<"left" | "right" | null>(null);
  const swipeCommitTimerRef = useRef<number | null>(null);
  const [mobileCardIdx, setMobileCardIdx] = useState(0);
  const [branchesCollapsed, setBranchesCollapsed] = useState(false);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const appendTextareaRef = useRef<HTMLTextAreaElement>(null);
  const proseScrollRef = useRef<HTMLDivElement>(null);
  const takeCardRefs = useRef<Record<string, HTMLDivElement | null>>({});
  const takesRowRef = useRef<HTMLDivElement>(null);
  const cardLongPressRef = useRef<number | null>(null);
  const proseTouchRef = useRef<{
    x: number;
    y: number;
    t: number;
    active: boolean;
    locked: "h" | "v" | null;
  }>({
    x: 0,
    y: 0,
    t: 0,
    active: false,
    locked: null,
  });

  useEffect(() => {
    setMobileCardIdx(0);
    if (takesRowRef.current) takesRowRef.current.scrollLeft = 0;
  }, [activeNode?.id]);

  // Keep the trailing edge of the active turn visible right above docked Branches.
  // Use instant jump on document load or long distances (>1200px) so 50-turn looms never stall mid-scroll.
  const childCount = activeNode?.children.length ?? 0;
  const lastScrolledTreeRef = useRef<string | null>(null);
  useEffect(() => {
    const el = proseScrollRef.current;
    if (!el || editingNodeId) return;
    const isNewTree = lastScrolledTreeRef.current !== tree.id;
    lastScrolledTreeRef.current = tree.id;
    const scrollToBottom = () => {
      const target = Math.max(0, el.scrollHeight - el.clientHeight);
      const dist = Math.abs(target - el.scrollTop);
      el.scrollTo({
        top: el.scrollHeight,
        behavior: isNewTree || dist > 1200 ? "instant" : "smooth",
      });
    };
    requestAnimationFrame(() => {
      scrollToBottom();
      if (isNewTree) requestAnimationFrame(scrollToBottom);
    });
  }, [tree.id, activeNode?.id, childCount, hoveredHorizon?.tokenId, editingNodeId]);

  const stepSibling = (dir: -1 | 1) => {
    if (siblings.length <= 1 || sibIdx < 0) return;
    setSwipeAnim(dir > 0 ? "left" : "right");
    window.setTimeout(() => setSwipeAnim(null), 220);
    onSelectNode(siblings[(sibIdx + dir + siblings.length) % siblings.length]);
  };

  const handleProseTouchStart = (e: React.TouchEvent) => {
    if (siblings.length <= 1 || e.touches.length !== 1 || editingNodeId) return;
    if (swipeCommitTimerRef.current) {
      window.clearTimeout(swipeCommitTimerRef.current);
      swipeCommitTimerRef.current = null;
    }
    setSwipeSettling(false);
    const t = e.touches[0];
    proseTouchRef.current = {
      x: t.clientX,
      y: t.clientY,
      t: performance.now(),
      active: true,
      locked: null,
    };
  };

  const handleProseTouchMove = (e: React.TouchEvent) => {
    const st = proseTouchRef.current;
    if (!st.active || e.touches.length !== 1) return;
    const t = e.touches[0];
    const dx = t.clientX - st.x;
    const dy = t.clientY - st.y;
    if (!st.locked) {
      if (Math.abs(dx) > 10 && Math.abs(dx) > Math.abs(dy) * 1.4) {
        st.locked = "h";
      } else if (Math.abs(dy) > 10) {
        st.locked = "v";
      }
    }
    if (st.locked === "h") {
      // True 1:1 finger tracking across the full viewport width!
      setSwipeDragX(dx);
    }
  };

  const handleProseTouchEnd = (e: React.TouchEvent) => {
    const st = proseTouchRef.current;
    if (!st.active) return;
    const dx = (e.changedTouches[0]?.clientX ?? st.x) - st.x;
    const dt = Math.max(16, performance.now() - st.t);
    const vx = dx / dt; // px/ms
    const wasH = st.locked === "h";
    proseTouchRef.current = { x: 0, y: 0, t: 0, active: false, locked: null };

    if (!wasH) {
      setSwipeDragX(0);
      return;
    }

    const stageW = proseScrollRef.current?.clientWidth || window.innerWidth || 360;
    const commit = Math.abs(dx) > stageW * 0.24 || Math.abs(vx) > 0.45;

    if (commit && siblings.length > 1 && sibIdx >= 0) {
      const dir: -1 | 1 = dx < 0 ? 1 : -1;
      const targetId = siblings[(sibIdx + dir + siblings.length) % siblings.length];
      setSwipeSettling(true);
      setSwipeDragX(dir > 0 ? -stageW : stageW);
      swipeCommitTimerRef.current = window.setTimeout(() => {
        setSwipeSettling(false);
        setSwipeDragX(0);
        onSelectNode(targetId);
      }, 210);
    } else {
      setSwipeSettling(true);
      setSwipeDragX(0);
      swipeCommitTimerRef.current = window.setTimeout(() => {
        setSwipeSettling(false);
      }, 200);
    }
  };

  const handleTakesRowScroll = () => {
    const el = takesRowRef.current;
    if (!el || childrenNodes.length === 0) return;
    const firstCard = el.querySelector<HTMLElement>(".take-card");
    if (!firstCard) return;
    const step = firstCard.offsetWidth + 8;
    const idx = Math.max(0, Math.min(childrenNodes.length - 1, Math.round(el.scrollLeft / step)));
    setMobileCardIdx(idx);
  };

  useEffect(() => {
    localStorage.setItem("inky_branches_height", String(Math.round(dockHeight)));
  }, [dockHeight]);

  const startResizeDock = (e: React.MouseEvent) => {
    e.preventDefault();
    const startY = e.clientY;
    const startH = dockHeight;
    document.body.style.cursor = "row-resize";
    document.body.style.userSelect = "none";
    const onMove = (ev: MouseEvent) => {
      const next = Math.max(145, Math.min(480, startH - (ev.clientY - startY)));
      setDockHeight(next);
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

  // Smoothly scroll the selected ↓ target branch into view when scrubbing ←/→ across >4 branches
  useEffect(() => {
    if (!nextDownTargetId) return;
    const el = takeCardRefs.current[nextDownTargetId];
    if (el) {
      el.scrollIntoView({ behavior: "smooth", inline: "nearest", block: "nearest" });
    }
  }, [nextDownTargetId]);

  useEffect(() => {
    setSparkHoverIdx(null);
    setSparkOpenIdx(null);
    if (activeNode && activeNode.source === "human" && activeNode.text === "") {
      setEditingNodeId(activeNode.id);
      setEditDraft("");
    }
  }, [activeNode?.id]);

  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.max(82, el.scrollHeight)}px`;
  }, [editDraft, editingNodeId]);

  useEffect(() => {
    const el = appendTextareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.max(64, el.scrollHeight)}px`;
  }, [appendDraft, showAppend]);

  const startEdit = (node: LoomNode) => {
    setEditingNodeId(node.id);
    setEditDraft(node.text);
  };

  const commitEdit = (asFork: boolean) => {
    if (!editingNodeId) return;
    onUpdateNodeText(editingNodeId, editDraft, asFork);
    setEditingNodeId(null);
  };

  const parentNode = activeNode?.parentId ? tree.nodes[activeNode.parentId] : null;
  const siblings = parentNode
    ? parentNode.children.filter((id) => Boolean(tree.nodes[id]))
    : [];
  const sibIdx = activeNode ? siblings.indexOf(activeNode.id) : -1;
  const peekNeighborDir: -1 | 1 | null =
    siblings.length > 1 && sibIdx >= 0 && Math.abs(swipeDragX) > 2
      ? swipeDragX < 0
        ? 1
        : -1
      : null;
  const peekNeighborIdx =
    peekNeighborDir !== null
      ? (sibIdx + peekNeighborDir + siblings.length) % siblings.length
      : -1;
  const peekNeighborNode =
    peekNeighborIdx >= 0 ? tree.nodes[siblings[peekNeighborIdx]] : null;

  const childrenNodes = (activeNode?.children ?? [])
    .map((cid) => tree.nodes[cid])
    .filter((n): n is LoomNode => Boolean(n));

  const emptyChildrenCount = childrenNodes.filter(
    (c) => !streamingNodeIds.has(c.id) && c.tokens.length === 0 && c.text === ""
  ).length;

  const activeTokens = activeNode?.tokens ?? [];
  const hasLoopData = Boolean(activeNode?.meta?.loopDiffComputed);
  const useLoopSpark = lens === "loop" && hasLoopData;
  const lastTok = activeTokens.length > 0 ? activeTokens[activeTokens.length - 1] : null;
  const caretColor = lastTok ? probAccentColor(lastTok.prob) : "var(--accent)";

  // Progressive disclosure: only show the sparkline ribbon when a highlight lens is ON!
  const showSparkline = lens !== "clean" && activeTokens.length > 1;

  // Estimate path token length & locate local sliding-window boundary (if the active model uses one)
  const turnTokenEstimates = lineage.map((node) =>
    node.tokens.length > 0
      ? node.tokens.length
      : node.text.length > 0
        ? Math.max(1, Math.round(node.text.length / 4))
        : 0
  );
  const totalContextTokens = turnTokenEstimates.reduce((sum, n) => sum + n, 0);
  const hasEstimatedTurn = lineage.some((n) => n.tokens.length === 0 && n.text.length > 0);
  let windowBoundaryIdx = -1;
  if (slidingWindowSize && slidingWindowSize > 0 && totalContextTokens > slidingWindowSize) {
    let tailTokens = 0;
    for (let i = lineage.length - 1; i >= 0; i--) {
      const nextTail = tailTokens + turnTokenEstimates[i];
      if (nextTail > slidingWindowSize) {
        if (i === 0) {
          windowBoundaryIdx = 0;
        } else if (tailTokens >= slidingWindowSize * 0.65 && i + 1 < lineage.length) {
          windowBoundaryIdx = i + 1;
        } else {
          windowBoundaryIdx = i;
        }
        break;
      }
      tailTokens = nextTail;
    }
  }
  const formatCtxTokens = (n: number) =>
    n >= 1000 ? `${(n / 1000).toFixed(1)}k` : `${n}`;

  return (
    <div className="loom-col">
      {/* Turn location bar: Parent back + Turn # + Current turn's sibling switcher */}
      <div className="loom-whisper-bar">
        <div className="loom-whisper-path">
          {parentNode && (
            <button
              className="whisper-back-btn"
              onClick={() => onSelectNode(parentNode.id)}
              title="Back to parent turn (↑)"
            >
              <ArrowUp size={12} />
            </button>
          )}
          <span className="whisper-turn-label">
            {lineage.length <= 1 ? "Start" : `Turn ${lineage.length - 1}`}
          </span>

          {siblings.length > 1 && activeNode && (
            <div className="sibling-pager" title="Switch between sibling versions of this turn (Shift+←/→)">
              <button
                className="pager-arrow"
                onClick={() => stepSibling(-1)}
                title="Previous version of this turn"
              >
                <ChevronLeft size={12} />
              </button>
              <div className="pager-dots">
                {siblings.map((sid, i) => (
                  <button
                    key={sid}
                    className={`pager-dot ${sid === activeNode.id ? "active" : ""}`}
                    onClick={() => onSelectNode(sid)}
                    title={`Version ${i + 1} of ${siblings.length}`}
                  />
                ))}
              </div>
              <button
                className="pager-arrow"
                onClick={() => stepSibling(1)}
                title="Next version of this turn"
              >
                <ChevronRight size={12} />
              </button>
              <span className="pager-label">
                {sibIdx + 1} of {siblings.length}
              </span>
            </div>
          )}

          {loopControl && activeNode?.meta?.numPasses && activeNode.meta.numPasses !== defaultNumPasses && (
            <span className="whisper-tag">{activeNode.meta.numPasses}×</span>
          )}
          {loopControl && activeNode?.meta?.loopAlpha && Math.abs(activeNode.meta.loopAlpha) > 0.01 ? (
            <span className="whisper-tag">
              Strength {activeNode.meta.loopAlpha > 0 ? `+${activeNode.meta.loopAlpha.toFixed(1)}` : activeNode.meta.loopAlpha.toFixed(1)}
            </span>
          ) : null}
          {loopControl &&
            lens === "loop" &&
            activeNode &&
            activeNode.tokens.length > 0 &&
            !activeNode.meta?.loopDiffComputed && (
              <button
                className="whisper-action"
                disabled={loopDiffLoading}
                onClick={() => onAnalyzeLoopDiff(activeNode.id)}
              >
                {loopDiffLoading ? "Comparing…" : "Measure loop impact"}
              </button>
            )}
        </div>

        <div className="loom-whisper-right">
          {totalContextTokens >= 500 && (
            <span
              className="whisper-stat"
              title={
                slidingWindowSize
                  ? `Context along this path (~${totalContextTokens.toLocaleString()} tokens) · model local attention window is ${slidingWindowSize.toLocaleString()} tokens`
                  : `Context along this path (~${totalContextTokens.toLocaleString()} tokens)`
              }
            >
              {hasEstimatedTurn ? "~" : ""}
              {formatCtxTokens(totalContextTokens)} tok
            </span>
          )}
          {lastGenStats?.tokensPerSec &&
            activeNode &&
            (lastGenStats.parentId === activeNode.id ||
              lastGenStats.childIds?.includes(activeNode.id)) && (
              <span className="whisper-stat">{lastGenStats.tokensPerSec} tok/s</span>
            )}
          {onCycleLens && (
            <button
              className={`mobile-lens-cycle ${lens !== "clean" ? "active" : ""} ${lens === "loop" ? "is-loop" : ""}`}
              onClick={onCycleLens}
              title="Cycle word highlighting"
            >
              {lens === "clean" ? "Odds" : lens === "surprise" ? "Odds ●" : "Loops ●"}
            </button>
          )}
          {activeNode && (
            <button
              className={`btn-ghost btn-xs ${activeNode.bookmarked ? "is-bookmarked" : ""}`}
              onClick={() => onToggleBookmark(activeNode.id)}
              title={activeNode.bookmarked ? "Remove bookmark (K)" : "Bookmark this turn (K)"}
            >
              <Bookmark size={13} />
            </button>
          )}
        </div>
      </div>

      {/* Progressive-disclosure sparkline: appears only when Odds or Loops highlight is ON */}
      {showSparkline && (
        <div
          className="pulse-ribbon"
          onMouseLeave={() => setSparkHoverIdx(null)}
          title={
            useLoopSpark
              ? "Words changed by 3× looping — hover to locate, click to see alternatives"
              : "Chosen-word surprise (−log₂ odds) — taller bars mean lower-probability picks; click to see alternatives"
          }
        >
          <span className="pulse-label">
            {useLoopSpark ? "Loop impact" : "Surprise"}
          </span>
          <div className="pulse-bars">
            {activeTokens.map((tok, i) => {
              const rawVal = useLoopSpark
                ? Math.min(1, (tok.klBits ?? 0) / 2.8)
                : Math.min(1, -Math.log2(Math.max(1e-4, tok.prob)) / 5.5);
              const pct = Math.max(10, Math.round(rawVal * 100));
              const color = useLoopSpark
                ? tok.top1Changed
                  ? "var(--sig-loop)"
                  : rawVal > 0.16
                    ? "color-mix(in srgb, var(--sig-loop) 70%, transparent)"
                    : "var(--spark-muted)"
                : tok.prob < 0.06
                  ? "var(--sig-low)"
                  : tok.prob < 0.25
                    ? "var(--sig-mid)"
                    : "var(--spark-muted)";
              const isHov = sparkHoverIdx === i;
              return (
                <button
                  key={i}
                  className={`pulse-tick-btn ${isHov ? "hovered" : ""}`}
                  onMouseEnter={() => setSparkHoverIdx(i)}
                  onClick={() => setSparkOpenIdx(i)}
                >
                  <span
                    className="pulse-tick"
                    style={{
                      height: `${pct}%`,
                      backgroundColor: isHov ? "var(--text)" : color,
                    }}
                  />
                </button>
              );
            })}
          </div>
          {sparkHoverIdx !== null && activeTokens[sparkHoverIdx] && (
            <span className="pulse-readout">
              <code>{formatTokenVisible(activeTokens[sparkHoverIdx].tokenStr)}</code>{" "}
              {useLoopSpark
                ? `${(activeTokens[sparkHoverIdx].klBits ?? 0).toFixed(1)}b shift`
                : `${(activeTokens[sparkHoverIdx].prob * 100).toFixed(0)}% odds · ${activeTokens[sparkHoverIdx].entropy.toFixed(1)}b H`}
            </span>
          )}
        </div>
      )}

      {/* Seamless vertical reading & editing column (1:1 finger-tracked L/R sibling swipe) */}
      <div
        ref={proseScrollRef}
        className="loom-scroll"
        onTouchStart={handleProseTouchStart}
        onTouchMove={handleProseTouchMove}
        onTouchEnd={handleProseTouchEnd}
        onTouchCancel={handleProseTouchEnd}
      >
        <div className="loom-swipe-stage">
          <div
            className={`loom-swipe-track ${swipeSettling ? "is-settling" : ""}`}
            style={
              swipeDragX !== 0 || swipeSettling
                ? { transform: `translateX(${swipeDragX}px)` }
                : undefined
            }
          >
            {peekNeighborNode && peekNeighborDir !== null && (
              <div
                className={`swipe-neighbor-peek ${
                  peekNeighborDir > 0 ? "is-right" : "is-left"
                } ${serifFont ? "font-serif" : "font-mono"}`}
              >
                <div className="swipe-peek-badge">
                  Turn {lineage.length - 1} · {peekNeighborIdx + 1} of {siblings.length}
                </div>
                <div className="swipe-peek-body">
                  {(peekNeighborNode.text || "(empty)")
                    .replace(/<\|endoftext\|>/g, "")
                    .trim()}
                </div>
              </div>
            )}

            <div
              key={activeNode?.id}
              className={[
                "loom-spine",
                serifFont ? "font-serif" : "font-mono",
                swipeAnim === "left" ? "swipe-in-left" : "",
                swipeAnim === "right" ? "swipe-in-right" : "",
              ]
                .filter(Boolean)
                .join(" ")}
            >
          {lineage.map((node, idx) => {
            const isActive = node.id === tree.activeNodeId;
            const isEditing = editingNodeId === node.id;
            const isStreaming = streamingNodeIds.has(node.id);
            const isRoot = idx === 0;
            const sibCount = node.parentId
              ? tree.nodes[node.parentId]?.children.length ?? 1
              : 1;

            return (
              <React.Fragment key={node.id}>
                {windowBoundaryIdx === idx && slidingWindowSize && (
                  <div
                    className="horizon-window-line"
                    title={`This model's local attention layers attend to the most recent ${slidingWindowSize.toLocaleString()} tokens; earlier passages remain reachable only through global attention layers.`}
                  >
                    <span>
                      {idx === 0
                        ? `Exceeds ${slidingWindowSize.toLocaleString()}-tok local window · earliest text via global layers`
                        : `${slidingWindowSize.toLocaleString()}-tok local window · global layers above`}
                    </span>
                  </div>
                )}
                <span
                  className={[
                    "spine-turn",
                    isActive ? "is-active" : "is-ancestor",
                    node.source === "human" ? "is-human" : "is-model",
                    isStreaming ? "is-streaming" : "",
                  ]
                    .filter(Boolean)
                    .join(" ")}
                >
                {!isRoot && (
                  <span
                    className={`hairline-seam ${isActive ? "active" : ""}`}
                    onClick={() => onSelectNode(node.id)}
                    title={`Jump to turn ${idx}${sibCount > 1 ? ` (${sibCount} branches)` : ""}`}
                  >
                    {sibCount > 1 ? `|${sibCount}` : "|"}
                  </span>
                )}

                {isEditing ? (
                  <div className="inline-editor-box" onClick={(e) => e.stopPropagation()}>
                    <textarea
                      ref={textareaRef}
                      className={`inline-textarea ${serifFont ? "font-serif" : "font-mono"}`}
                      value={editDraft}
                      onChange={(e) => setEditDraft(e.target.value)}
                      placeholder="Start writing…"
                      autoFocus
                      onKeyDown={(e) => {
                        if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
                          e.preventDefault();
                          commitEdit(false);
                          setTimeout(() => onSprout(node.id), 30);
                        } else if (e.key === "Escape") {
                          setEditingNodeId(null);
                        }
                      }}
                    />
                    <div className="inline-editor-actions">
                      <span className="editor-hint">
                        {modKey("↵")} save &amp; branch · Esc cancel
                      </span>
                      <div className="editor-btn-group">
                        <button
                          className="btn-ghost btn-sm"
                          onClick={() => setEditingNodeId(null)}
                        >
                          <X size={12} /> Cancel
                        </button>
                        {!isRoot && (
                          <button
                            className="btn-secondary btn-sm"
                            onClick={() => commitEdit(true)}
                          >
                            <GitBranch size={12} /> Save as branch
                          </button>
                        )}
                        <button
                          className="btn-primary btn-sm"
                          onClick={() => commitEdit(node.children.length > 0 && !isRoot)}
                        >
                          <Check size={12} /> Save
                        </button>
                      </div>
                    </div>
                  </div>
                ) : (
                  <span
                    className="spine-body"
                    onClick={!isActive ? () => onSelectNode(node.id) : undefined}
                    onDoubleClick={() => startEdit(node)}
                    title={
                      isActive
                        ? "Click any generated word for alternatives · double-click to edit"
                        : `Click to jump to turn ${idx} · double-click to edit`
                    }
                  >
                    {isActive ? (
                      <TokenHeatmapText
                        node={node}
                        lens={lens}
                        interactive={true}
                        externalHighlightIdx={sparkHoverIdx}
                        externalOpenIdx={sparkOpenIdx}
                        onClearExternalOpen={() => setSparkOpenIdx(null)}
                        onForkAtToken={onForkAtToken}
                        isGenerating={isGenerating}
                      />
                    ) : (
                      <span className="token-stream-text">
                        {(node.text || "").replace(/<\|endoftext\|>/g, "")}
                      </span>
                    )}
                    {isStreaming && (
                      <span
                        className="live-caret"
                        style={{
                          backgroundColor: caretColor,
                          boxShadow: `0 0 8px ${caretColor}`,
                        }}
                      />
                    )}
                  </span>
                )}
              </span>
              </React.Fragment>
            );
          })}

          {/* Inline Lookahead Ghost Preview when hovering a candidate */}
          {hoveredHorizon && !isGenerating && editingNodeId !== activeNode?.id && (
            <span className="ghost-horizon-inline">
              <span className="ghost-horizon-first">{hoveredHorizon.tokenStr}</span>
              <span className="ghost-horizon-rest">{hoveredHorizon.continuation}</span>
              <span className="ghost-horizon-badge">
                {(hoveredHorizon.prob * 100).toFixed(1)}%
              </span>
            </span>
          )}

          {/* Sibling switcher + quiet Edit / Add text controls */}
          {activeNode && editingNodeId !== activeNode.id && (
            <div className="spine-tail">
              {showAppend ? (
                <div className="inline-editor-box" onClick={(e) => e.stopPropagation()}>
                  <textarea
                    ref={appendTextareaRef}
                    className={`inline-textarea ${serifFont ? "font-serif" : "font-mono"}`}
                    value={appendDraft}
                    onChange={(e) => setAppendDraft(e.target.value)}
                    placeholder="Write a continuation turn…"
                    autoFocus
                    onKeyDown={(e) => {
                      if (e.key === "Escape") {
                        setShowAppend(false);
                        setAppendDraft("");
                      } else if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
                        e.preventDefault();
                        if (appendDraft) {
                          onAppendHumanText(activeNode.id, appendDraft);
                          setAppendDraft("");
                          setShowAppend(false);
                        }
                      }
                    }}
                  />
                  <div className="inline-editor-actions">
                    <span className="editor-hint">
                      {modKey("↵")} add turn · Esc cancel
                    </span>
                    <div className="editor-btn-group">
                      <button
                        className="btn-ghost btn-sm"
                        onClick={() => {
                          setShowAppend(false);
                          setAppendDraft("");
                        }}
                      >
                        <X size={12} /> Cancel
                      </button>
                      <button
                        className="btn-primary btn-sm"
                        disabled={!appendDraft}
                        onClick={() => {
                          if (appendDraft) {
                            onAppendHumanText(activeNode.id, appendDraft);
                            setAppendDraft("");
                          }
                          setShowAppend(false);
                        }}
                      >
                        <Check size={12} /> Add turn
                      </button>
                    </div>
                  </div>
                </div>
              ) : (
                <div className="spine-seam-bar">
                  <span className="seam-hint">
                    {activeTokens.length > 0
                      ? childrenNodes.length === 0
                        ? `Press ${modKey("↵")} to branch · click any word for alternatives`
                        : "Click any word for alternatives · double-click to edit"
                      : `Double-click to edit · press ${modKey("↵")} to branch`}
                  </span>

                  <div className="seam-quick-btns">
                    <button
                      className="btn-ghost btn-xs"
                      onClick={() => setShowAppend(true)}
                      title="Add a manual continuation turn"
                    >
                      <Plus size={13} /> Add text
                    </button>
                    <button
                      className="btn-ghost btn-xs"
                      onClick={() => startEdit(activeNode)}
                      title="Edit this turn"
                    >
                      Edit
                    </button>
                  </div>
                </div>
              )}
            </div>
          )}
            </div>
          </div>
        </div>
      </div>

      {/* Predictable bottom-docked Branches region (never jumps on Lookahead hover) */}
      {childrenNodes.length > 0 && (
        <>
          <div
            className="takes-resizer"
            onMouseDown={startResizeDock}
            onDoubleClick={() => setDockHeight(252)}
            title="Drag to resize Branches area · double-click to reset"
          />
          <div
            className={`takes-dock ${branchesCollapsed ? "is-collapsed" : ""}`}
            style={{ height: branchesCollapsed ? undefined : dockHeight }}
          >
            <div className="takes-header">
              <button
                className="takes-collapse-trigger"
                onClick={() => setBranchesCollapsed((v) => !v)}
                title={branchesCollapsed ? "Show branches" : "Hide branches"}
              >
                <GitBranch size={12} />
                <span>Branches ({childrenNodes.length})</span>
                <span className="takes-collapse-ico">
                  {branchesCollapsed ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
                </span>
              </button>
              {emptyChildrenCount > 0 && activeNode && (
                <button
                  className="sweep-empty-btn"
                  onClick={() => onPruneEmptyChildren(activeNode.id)}
                  title="Remove empty branches"
                >
                  <Trash2 size={10} /> Remove {emptyChildrenCount} empty
                </button>
              )}
              {!branchesCollapsed && (
                <span className="takes-mobile-pager">
                  {mobileCardIdx + 1} / {childrenNodes.length}
                </span>
              )}
              <span className="takes-hint">
                ←/→ select · ↓ enter · 1–{Math.min(9, childrenNodes.length)} jump
              </span>
            </div>

            {!branchesCollapsed && (
              <div
                ref={takesRowRef}
                className="takes-row"
                onScroll={handleTakesRowScroll}
              >
              {childrenNodes.map((child, idx) => {
                const isStreaming = streamingNodeIds.has(child.id);
                const isDownTarget = nextDownTargetId === child.id;
                const isMapHovered = syncedHoverId === child.id;
                const ent = avgNodeEntropy(child);
                return (
                  <div
                    key={child.id}
                    ref={(el) => {
                      takeCardRefs.current[child.id] = el;
                    }}
                    className={[
                      "take-card",
                      isStreaming ? "is-streaming" : "",
                      isDownTarget ? "is-down-target" : "",
                      isMapHovered ? "is-map-hovered" : "",
                    ]
                      .filter(Boolean)
                      .join(" ")}
                    style={{ animationDelay: `${Math.min(idx, 5) * 35}ms` }}
                    onMouseEnter={() => onHoverNode(child.id)}
                    onMouseLeave={() => onHoverNode(null)}
                    onClick={() => onSelectNode(child.id)}
                    onContextMenu={(e) => {
                      e.preventDefault();
                      e.stopPropagation();
                      onNodeContextMenu?.(child.id, e.clientX, e.clientY);
                    }}
                    onTouchStart={(e) => {
                      if (e.touches.length !== 1) return;
                      const t = e.touches[0];
                      const x = t.clientX;
                      const y = t.clientY;
                      cardLongPressRef.current = window.setTimeout(() => {
                        onNodeContextMenu?.(child.id, x, y);
                      }, 520);
                    }}
                    onTouchMove={() => {
                      if (cardLongPressRef.current) {
                        window.clearTimeout(cardLongPressRef.current);
                        cardLongPressRef.current = null;
                      }
                    }}
                    onTouchEnd={() => {
                      if (cardLongPressRef.current) {
                        window.clearTimeout(cardLongPressRef.current);
                        cardLongPressRef.current = null;
                      }
                    }}
                  >
                    {isStreaming && <div className="take-stream-bar" />}
                    <div className="take-card-head">
                      <span className={`take-num ${isDownTarget ? "is-target" : ""}`}>
                        {idx + 1}
                      </span>
                      {isDownTarget && (
                        <span className="down-target-pill" title="Press ↓ to step into this branch">
                          ↓
                        </span>
                      )}
                      <span className="take-meta">
                        {child.source === "fork"
                          ? `from "${formatTokenVisible(child.meta?.forcedToken || "")}"`
                          : child.source === "human"
                            ? "edited"
                            : child.meta?.finishReason === "fork"
                              ? `${child.tokens.length} tok · at fork`
                              : `${child.tokens.length} tok`}
                      </span>
                      <div className="take-right">
                        {loopControl && child.meta?.numPasses && child.meta.numPasses !== defaultNumPasses && (
                          <span className="take-loop-pill">{child.meta.numPasses}×</span>
                        )}
                        {lens !== "clean" && ent !== null && (
                          <span className="take-ent" title="Average uncertainty">
                            {ent.toFixed(1)}b
                          </span>
                        )}
                        {child.children.length > 0 && (
                          <span className="take-sub">↓{child.children.length}</span>
                        )}
                      </div>
                    </div>

                    <div className={`take-body ${serifFont ? "font-serif" : "font-mono"}`}>
                      <TokenHeatmapText
                        node={child}
                        lens={lens}
                        interactive={true}
                        trimLeadingSpace={true}
                        onForkAtToken={onForkAtToken}
                        isGenerating={isGenerating}
                      />
                      {isStreaming && <span className="live-caret" />}
                    </div>
                  </div>
                );
              })}
              </div>
            )}
          </div>
        </>
      )}
    </div>
  );
};
