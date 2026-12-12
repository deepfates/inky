import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Bookmark,
  Crosshair,
  GitBranch,
  Maximize2,
  Pin,
  Trash2,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import type { LensMode, LoomTree } from "../types";
import { avgNodeEntropy, computeVerticalMapLayout } from "../utils/tree";
import { modKey } from "../utils/platform";

interface VerticalMapProps {
  tree: LoomTree;
  activePathIds: Set<string>;
  streamingNodeIds: Set<string>;
  lens: LensMode;
  hoistRootId: string | null;
  nextDownTargetId?: string | null;
  syncedHoverId?: string | null;
  onHoverNode?: (nodeId: string | null) => void;
  compact?: boolean;
  panelWidth?: number;
  onSelectNode: (nodeId: string) => void;
  onEnterLoom?: (nodeId: string) => void;
  onNodeContextMenu?: (nodeId: string, x: number, y: number) => void;
  onToggleBookmark?: (nodeId: string) => void;
  onToggleHoist?: (nodeId: string) => void;
  onDeleteNode?: (nodeId: string) => void;
  onExpandFullMap?: () => void;
}

export const VerticalMap: React.FC<VerticalMapProps> = ({
  tree,
  activePathIds,
  streamingNodeIds,
  lens,
  hoistRootId,
  nextDownTargetId = null,
  syncedHoverId = null,
  onHoverNode,
  compact = false,
  panelWidth,
  onSelectNode,
  onEnterLoom,
  onNodeContextMenu,
  onToggleBookmark,
  onToggleHoist,
  onDeleteNode,
  onExpandFullMap,
}) => {
  const containerRef = useRef<HTMLDivElement>(null);
  const [transform, setTransform] = useState({ x: 24, y: 24, scale: 1 });
  const [isDragging, setIsDragging] = useState(false);
  const dragStartRef = useRef({ x: 0, y: 0, tx: 0, ty: 0 });
  const touchPointersRef = useRef<Map<number, { x: number; y: number }>>(new Map());
  const pinchStartRef = useRef<{ dist: number; scale: number; mx: number; my: number; tx: number; ty: number } | null>(null);
  const longPressTimerRef = useRef<number | null>(null);
  const [hoveredId, setHoveredId] = useState<string | null>(null);
  const [viewportSize, setViewportSize] = useState({ w: 0, h: 0 });

  // Adaptive upgrade: stretching the Map sidebar past 250px smoothly unlocks full pan/zoom!
  const isWideSidebar = compact && viewportSize.w >= 250;
  const allowPanZoom = !compact || isWideSidebar;

  const layout = useMemo(
    () =>
      computeVerticalMapLayout(tree, activePathIds, {
        hoistRootId,
        compact: compact && !isWideSidebar,
        lens,
      }),
    [tree, activePathIds, hoistRootId, compact, isWideSidebar, lens]
  );

  // Live ResizeObserver so stretching the splitter re-frames smoothly at 60fps
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      const r = entries[0]?.contentRect;
      if (r) setViewportSize({ w: Math.round(r.width), h: Math.round(r.height) });
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    setHoveredId(null);
  }, [tree.activeNodeId]);

  const fitView = useCallback(() => {
    const container = containerRef.current;
    if (!container || layout.nodes.length === 0) return;
    const rect = container.getBoundingClientRect();
    if (rect.width === 0 || rect.height === 0) return;

    if (compact && !isWideSidebar) {
      const target =
        layout.nodes.find((n) => n.id === tree.activeNodeId) ?? layout.nodes[0];
      const childSet = new Set(tree.nodes[tree.activeNodeId]?.children ?? []);
      const focusNodes = layout.nodes.filter(
        (n) => n.id === target.id || childSet.has(n.id)
      );
      let fMinX = Infinity,
        fMaxX = -Infinity,
        fMinY = Infinity,
        fMaxY = -Infinity;
      for (const n of focusNodes) {
        fMinX = Math.min(fMinX, n.x);
        fMaxX = Math.max(fMaxX, n.x + n.w);
        fMinY = Math.min(fMinY, n.y);
        fMaxY = Math.max(fMaxY, n.y + n.h);
      }
      const focusW = Math.max(40, fMaxX - fMinX + 24);
      const focusH = Math.max(80, fMaxY - fMinY + 54);
      const fitFocusScale = Math.min(rect.width / focusW, rect.height / focusH);
      const scale = Math.max(0.24, Math.min(0.95, fitFocusScale));
      const fCenterX = (fMinX + fMaxX) / 2;
      const x = rect.width * 0.5 - fCenterX * scale;
      const y = Math.min(20, rect.height * 0.22 - fMinY * scale);
      setTransform({ x, y, scale });
      return;
    }

    let minX = Infinity,
      minY = Infinity,
      maxX = -Infinity,
      maxY = -Infinity;
    for (const n of layout.nodes) {
      minX = Math.min(minX, n.x);
      minY = Math.min(minY, n.y);
      maxX = Math.max(maxX, n.x + n.w);
      maxY = Math.max(maxY, n.y + n.h);
    }

    const padX = isWideSidebar ? 54 : 110;
    const padY = isWideSidebar ? 64 : 120;
    const bw = Math.max(80, maxX - minX + padX);
    const bh = Math.max(100, maxY - minY + padY);
    const scale = Math.max(
      0.18,
      Math.min(1.25, Math.min(rect.width / bw, rect.height / bh))
    );
    const x = (rect.width - (maxX - minX) * scale) / 2 - minX * scale;
    const y = (rect.height - (maxY - minY) * scale) / 2 - minY * scale - 10;
    setTransform({ x, y, scale });
  }, [compact, isWideSidebar, layout.nodes, tree.activeNodeId, tree.nodes]);

  const centerOnActive = useCallback(() => {
    const container = containerRef.current;
    const target = layout.nodes.find((n) => n.id === tree.activeNodeId);
    if (!container || !target) return;
    const rect = container.getBoundingClientRect();
    setTransform((prev) => ({
      ...prev,
      x: rect.width * 0.5 - (target.x + target.w / 2) * prev.scale,
      y: rect.height * 0.45 - (target.y + target.h / 2) * prev.scale,
    }));
  }, [layout.nodes, tree.activeNodeId]);

  useEffect(() => {
    fitView();
  }, [tree.id, hoistRootId, compact, isWideSidebar, layout.nodes.length, viewportSize.w, viewportSize.h, fitView]);

  useEffect(() => {
    if (compact && !isWideSidebar) {
      fitView();
    }
  }, [compact, isWideSidebar, tree.activeNodeId, fitView]);

  useEffect(() => {
    if (!allowPanZoom) return;
    const container = containerRef.current;
    if (!container) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const rect = container.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      if (e.ctrlKey || e.metaKey || Math.abs(e.deltaX) < 0.5) {
        const factor = e.deltaY < 0 ? 1.1 : 0.91;
        setTransform((prev) => {
          const nextScale = Math.max(0.18, Math.min(2.6, prev.scale * factor));
          const ratio = nextScale / prev.scale;
          return {
            scale: nextScale,
            x: mx - (mx - prev.x) * ratio,
            y: my - (my - prev.y) * ratio,
          };
        });
      } else {
        setTransform((prev) => ({
          ...prev,
          x: prev.x - e.deltaX,
          y: prev.y - e.deltaY,
        }));
      }
    };
    container.addEventListener("wheel", onWheel, { passive: false });
    return () => container.removeEventListener("wheel", onWheel);
  }, [allowPanZoom]);

  const handlePointerDown = (e: React.PointerEvent) => {
    if (!allowPanZoom) return;
    if (e.pointerType === "mouse" && e.button !== 0) return;
    if ((e.target as HTMLElement).closest("[data-bar-node]")) return;

    touchPointersRef.current.set(e.pointerId, { x: e.clientX, y: e.clientY });
    (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);

    if (touchPointersRef.current.size === 2) {
      const pts = Array.from(touchPointersRef.current.values());
      const dist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
      const rect = containerRef.current?.getBoundingClientRect();
      const mx = (pts[0].x + pts[1].x) / 2 - (rect?.left ?? 0);
      const my = (pts[0].y + pts[1].y) / 2 - (rect?.top ?? 0);
      pinchStartRef.current = {
        dist: Math.max(10, dist),
        scale: transform.scale,
        mx,
        my,
        tx: transform.x,
        ty: transform.y,
      };
      setIsDragging(true);
      return;
    }

    setIsDragging(true);
    dragStartRef.current = {
      x: e.clientX,
      y: e.clientY,
      tx: transform.x,
      ty: transform.y,
    };
  };

  const handlePointerMove = (e: React.PointerEvent) => {
    if (!isDragging) return;
    if (touchPointersRef.current.has(e.pointerId)) {
      touchPointersRef.current.set(e.pointerId, { x: e.clientX, y: e.clientY });
    }
    if (touchPointersRef.current.size === 2 && pinchStartRef.current) {
      const pts = Array.from(touchPointersRef.current.values());
      const dist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
      const start = pinchStartRef.current;
      const nextScale = Math.max(0.18, Math.min(2.6, start.scale * (dist / start.dist)));
      const ratio = nextScale / start.scale;
      setTransform({
        scale: nextScale,
        x: start.mx - (start.mx - start.tx) * ratio,
        y: start.my - (start.my - start.ty) * ratio,
      });
      return;
    }
    setTransform((prev) => ({
      ...prev,
      x: dragStartRef.current.tx + (e.clientX - dragStartRef.current.x),
      y: dragStartRef.current.ty + (e.clientY - dragStartRef.current.y),
    }));
  };

  const handlePointerUp = (e?: React.PointerEvent) => {
    if (e) touchPointersRef.current.delete(e.pointerId);
    else touchPointersRef.current.clear();
    if (touchPointersRef.current.size < 2) {
      pinchStartRef.current = null;
    }
    if (touchPointersRef.current.size === 0) {
      setIsDragging(false);
    }
  };

  const activeChildIndex = useMemo(() => {
    const map = new Map<string, number>();
    const active = tree.nodes[tree.activeNodeId];
    if (active) {
      active.children.forEach((cid, i) => map.set(cid, i + 1));
    }
    return map;
  }, [tree]);

  const effectiveHoverId = hoveredId ?? syncedHoverId;
  const isHoverPreview = Boolean(effectiveHoverId && effectiveHoverId !== tree.activeNodeId);
  const previewNode =
    (isHoverPreview && effectiveHoverId ? tree.nodes[effectiveHoverId] : null) ??
    tree.nodes[tree.activeNodeId];
  const previewText =
    (previewNode?.text || "").replace(/\s+/g, " ").trim() || "(empty)";
  const previewEntropy = previewNode ? avgNodeEntropy(previewNode) : null;
  const activeSiblings = previewNode?.parentId
    ? tree.nodes[previewNode.parentId]?.children ?? []
    : [];
  const sibIndex = previewNode ? activeSiblings.indexOf(previewNode.id) : -1;

  return (
    <div
      className={`vmap-shell ${compact ? "is-compact" : "is-full"} ${
        allowPanZoom ? "can-pan" : ""
      } ${isDragging ? "is-dragging" : ""}`}
      style={compact && panelWidth ? { width: panelWidth, minWidth: panelWidth } : undefined}
    >
      {compact && (
        <div className="vmap-compact-head">
          <span>Map</span>
          <div style={{ display: "flex", gap: 4 }}>
            {isWideSidebar && (
              <button
                className="vmap-expand-btn"
                onClick={fitView}
                title="Fit entire tree"
              >
                Fit
              </button>
            )}
            <button
              className="vmap-expand-btn"
              onClick={onExpandFullMap}
              title="Expand full-screen Map (M)"
            >
              M
            </button>
          </div>
        </div>
      )}

      {!compact && hoistRootId && (
        <div className="vmap-hoist-banner">
          <Pin size={12} />
          <span>Focused subtree</span>
          <button onClick={() => onToggleHoist?.(hoistRootId)}>
            Show all (H)
          </button>
        </div>
      )}

      <div
        ref={containerRef}
        className="vmap-viewport"
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerUp}
        onPointerLeave={() => {
          handlePointerUp();
          setHoveredId(null);
          onHoverNode?.(null);
        }}
      >
        {allowPanZoom && (
          <div
            className="tree-grid-bg"
            style={{
              backgroundPosition: `${Math.round(transform.x % 16)}px ${Math.round(transform.y % 16)}px`,
              backgroundSize: "16px 16px",
            }}
          />
        )}

        <div
          className={`vmap-world ${isDragging ? "no-transition" : ""}`}
          style={{
            transform: `translate(${transform.x}px, ${transform.y}px) scale(${transform.scale})`,
          }}
        >
          <svg
            className="vmap-svg"
            width={layout.width + 200}
            height={layout.height + 200}
          >
            <defs>
              <filter id="vmap-glow" x="-40%" y="-40%" width="180%" height="180%">
                <feGaussianBlur stdDeviation="2.8" result="blur" />
                <feMerge>
                  <feMergeNode in="blur" />
                  <feMergeNode in="SourceGraphic" />
                </feMerge>
              </filter>
            </defs>

            {layout.edges.map((edge) => {
              const midY = edge.y1 + (edge.y2 - edge.y1) * 0.5;
              const d = `M ${edge.x1} ${edge.y1} C ${edge.x1} ${midY}, ${edge.x2} ${midY}, ${edge.x2} ${edge.y2}`;
              const isDownEdge =
                edge.fromId === tree.activeNodeId && edge.toId === nextDownTargetId;
              const isHoverEdge =
                edge.fromId === tree.activeNodeId && edge.toId === effectiveHoverId;
              const width = compact && !isWideSidebar
                ? edge.onActivePath || isDownEdge || isHoverEdge
                  ? 2.0
                  : 1.15
                : edge.onActivePath
                  ? 2.8
                  : isDownEdge || isHoverEdge
                    ? 2.4
                    : 1.2 + edge.probWeight * 2.0;
              return (
                <path
                  key={`${edge.fromId}-${edge.toId}`}
                  d={d}
                  fill="none"
                  className={[
                    "vmap-edge",
                    edge.onActivePath ? "active" : "",
                    isDownEdge ? "is-down-target" : "",
                    isHoverEdge ? "is-hover-target" : "",
                  ]
                    .filter(Boolean)
                    .join(" ")}
                  style={{ strokeWidth: width }}
                />
              );
            })}

            {layout.nodes.map((vn) => {
              const isActive = tree.activeNodeId === vn.id;
              const onPath = activePathIds.has(vn.id);
              const isStreaming = streamingNodeIds.has(vn.id);
              const isDownTarget = nextDownTargetId === vn.id;
              const isHovered = effectiveHoverId === vn.id;
              const childNum = activeChildIndex.get(vn.id);

              let fill = "var(--map-bar-fill)";
              let stroke = "var(--map-bar-stroke)";
              let dashArray: string | undefined = undefined;
              if (onPath) {
                fill = "var(--map-path-fill)";
                stroke = "var(--accent)";
              }
              if (isDownTarget && !isActive) {
                fill = "var(--accent-soft)";
                stroke = "var(--accent)";
                dashArray = "3 2";
              }
              if (isActive) {
                fill = "var(--focus-soft)";
                stroke = "var(--focus)";
              }
              if (isStreaming) {
                fill = "var(--focus-soft)";
                stroke = "var(--focus)";
              }
              if (isHovered && !isActive) {
                fill = "var(--accent-soft)";
                stroke = "var(--accent)";
                dashArray = undefined;
              }

              return (
                <g
                  key={vn.id}
                  data-bar-node="true"
                  className="vmap-bar-group"
                  onClick={() => onSelectNode(vn.id)}
                  onDoubleClick={() => onEnterLoom?.(vn.id)}
                  onContextMenu={(e) => {
                    e.preventDefault();
                    e.stopPropagation();
                    onNodeContextMenu?.(vn.id, e.clientX, e.clientY);
                  }}
                  onTouchStart={(e) => {
                    if (e.touches.length !== 1) return;
                    const t = e.touches[0];
                    const x = t.clientX;
                    const y = t.clientY;
                    longPressTimerRef.current = window.setTimeout(() => {
                      onNodeContextMenu?.(vn.id, x, y);
                    }, 520);
                  }}
                  onTouchMove={() => {
                    if (longPressTimerRef.current) {
                      window.clearTimeout(longPressTimerRef.current);
                      longPressTimerRef.current = null;
                    }
                  }}
                  onTouchEnd={() => {
                    if (longPressTimerRef.current) {
                      window.clearTimeout(longPressTimerRef.current);
                      longPressTimerRef.current = null;
                    }
                  }}
                  onMouseEnter={() => {
                    setHoveredId(vn.id);
                    onHoverNode?.(vn.id);
                  }}
                  onMouseLeave={() => {
                    setHoveredId((cur) => (cur === vn.id ? null : cur));
                    onHoverNode?.(null);
                  }}
                >
                  {isActive && (
                    <rect
                      x={vn.x - 3}
                      y={vn.y - 3}
                      width={vn.w + 6}
                      height={vn.h + 6}
                      rx={compact && !isWideSidebar ? 5 : 7}
                      fill="none"
                      stroke="var(--focus)"
                      strokeOpacity={0.45}
                      strokeWidth={1.5}
                      filter="url(#vmap-glow)"
                    />
                  )}

                  <rect
                    x={vn.x}
                    y={vn.y}
                    width={vn.w}
                    height={vn.h}
                    rx={compact && !isWideSidebar ? 3 : 5}
                    fill={fill}
                    stroke={stroke}
                    strokeWidth={isActive || isHovered || isDownTarget ? 2 : 1.25}
                    strokeDasharray={dashArray}
                  />

                  {childNum !== undefined && (
                    <text
                      x={vn.x + vn.w / 2}
                      y={vn.y - 4}
                      textAnchor="middle"
                      fill={isDownTarget || isHovered ? "var(--accent)" : "var(--text-muted)"}
                      fontSize={compact && !isWideSidebar ? "9" : "11"}
                      fontFamily="JetBrains Mono, monospace"
                      fontWeight={isDownTarget || isHovered ? "700" : "500"}
                    >
                      {childNum}
                    </text>
                  )}

                  {vn.ticks.map((tk, ti) => {
                    const ty = vn.y + 3 + tk.relY * Math.max(4, vn.h - 6);
                    const pad = compact && !isWideSidebar ? 3 : 5;
                    const halfSpan = ((vn.w - pad * 2) * (0.4 + tk.strength * 0.6)) / 2;
                    const cx = vn.x + vn.w / 2;
                    return (
                      <line
                        key={ti}
                        x1={cx - halfSpan}
                        y1={ty}
                        x2={cx + halfSpan}
                        y2={ty}
                        stroke={tk.color}
                        strokeWidth={compact && !isWideSidebar ? 1.5 : 2}
                        strokeOpacity={0.6 + tk.strength * 0.35}
                        strokeLinecap="round"
                      />
                    );
                  })}

                  {vn.node.bookmarked && (
                    <circle
                      cx={vn.x + vn.w - (compact && !isWideSidebar ? 2 : 4)}
                      cy={vn.y + (compact && !isWideSidebar ? 2 : 4)}
                      r={compact && !isWideSidebar ? 2.5 : 3.5}
                      fill="var(--accent)"
                    />
                  )}

                  {(!compact || isWideSidebar) &&
                    vn.node.meta?.numPasses &&
                    vn.node.meta.numPasses !== 3 && (
                      <text
                        x={vn.x + vn.w / 2}
                        y={vn.y + vn.h / 2 + 4}
                        textAnchor="middle"
                        fill="var(--accent)"
                        fontSize="10"
                        fontFamily="JetBrains Mono, monospace"
                        fontWeight="600"
                      >
                        {vn.node.meta.numPasses}×
                      </text>
                    )}
                </g>
              );
            })}
          </svg>
        </div>

        {allowPanZoom && (
          <div className="tree-controls">
            <button
              onClick={() =>
                setTransform((p) => ({
                  ...p,
                  scale: Math.min(2.6, p.scale * 1.18),
                }))
              }
              title="Zoom in"
            >
              <ZoomIn size={13} />
            </button>
            <button
              onClick={() =>
                setTransform((p) => ({
                  ...p,
                  scale: Math.max(0.18, p.scale * 0.85),
                }))
              }
              title="Zoom out"
            >
              <ZoomOut size={13} />
            </button>
            <button onClick={centerOnActive} title="Center on active turn">
              <Crosshair size={13} />
            </button>
            <button onClick={fitView} title="Fit tree">
              <Maximize2 size={13} />
            </button>
          </div>
        )}
      </div>

      {!compact && previewNode && (
        <div className="vmap-footer">
          <div className="vmap-footer-meta">
            <span className={`vmap-footer-pill ${isHoverPreview ? "is-hover" : ""}`}>
              {isHoverPreview
                ? "Preview"
                : previewNode.id === tree.rootId
                  ? "Start"
                  : previewNode.source === "fork"
                    ? "Branch"
                    : `${previewNode.tokens.length || "0"} tok`}
            </span>
            {activeSiblings.length > 1 && sibIndex >= 0 && (
              <span className="vmap-footer-sib">
                {sibIndex + 1} of {activeSiblings.length}
              </span>
            )}
            {previewEntropy !== null && (
              <span className="vmap-footer-ent" title="Average uncertainty">
                {previewEntropy.toFixed(1)}b
              </span>
            )}
            <span className="vmap-footer-preview">{previewText}</span>
          </div>

          <div className="vmap-footer-actions">
            <span className="vmap-nav-hint">↑↓ turns · ←→ branches</span>
            <button
              className="btn-secondary btn-sm"
              onClick={() => onEnterLoom?.(tree.activeNodeId)}
              title="Open selected turn in Write view (Enter)"
            >
              Open <kbd>↵</kbd>
            </button>
            <button
              className={`btn-ghost btn-xs ${
                tree.nodes[tree.activeNodeId]?.bookmarked ? "is-bookmarked" : ""
              }`}
              onClick={() => onToggleBookmark?.(tree.activeNodeId)}
              title="Bookmark (K)"
            >
              <Bookmark size={13} />
            </button>
            <button
              className={`btn-ghost btn-xs ${
                hoistRootId === tree.activeNodeId ? "is-bookmarked" : ""
              }`}
              onClick={() => onToggleHoist?.(tree.activeNodeId)}
              title="Focus subtree (H)"
            >
              <Pin size={13} />
            </button>
            {tree.activeNodeId !== tree.rootId && (
              <button
                className="btn-ghost btn-xs danger-text"
                onClick={() => onDeleteNode?.(tree.activeNodeId)}
                title={`Delete branch (${modKey("Z")} to undo)`}
              >
                <Trash2 size={13} />
              </button>
            )}
          </div>
        </div>
      )}

      {compact && (
        <div className="vmap-compact-foot">
          <GitBranch size={11} />
          <span>{Object.keys(tree.nodes).length}</span>
          {isWideSidebar && previewNode && (
            <span className="vmap-wide-snippet">{previewText}</span>
          )}
        </div>
      )}
    </div>
  );
};
