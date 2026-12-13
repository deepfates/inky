import React, { useState, useRef, useEffect } from "react";
import { createPortal } from "react-dom";
import { GitBranch, ArrowRight } from "lucide-react";
import type { LensMode, LoomNode, TokenSpan, TopKOption } from "../types";
import {
  formatTokenVisible,
  probAccentColor,
  tokenLensColors,
} from "../utils/tree";

interface TokenHeatmapTextProps {
  node: LoomNode;
  lens: LensMode;
  interactive?: boolean;
  trimLeadingSpace?: boolean;
  externalHighlightIdx?: number | null;
  externalOpenIdx?: number | null;
  onClearExternalOpen?: () => void;
  onForkAtToken?: (nodeId: string, tokenIndex: number, chosen: TopKOption) => void;
  isGenerating?: boolean;
}

const SPECIAL_TOKEN_RE = /^<\|[^|]+\|>$/;

export const TokenHeatmapText: React.FC<TokenHeatmapTextProps> = ({
  node,
  lens,
  interactive = true,
  trimLeadingSpace = false,
  externalHighlightIdx = null,
  externalOpenIdx = null,
  onClearExternalOpen,
  onForkAtToken,
  isGenerating = false,
}) => {
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);
  const [hoverRect, setHoverRect] = useState<DOMRect | null>(null);
  const [selectedIdx, setSelectedIdx] = useState<number | null>(null);
  const [popoverRect, setPopoverRect] = useState<DOMRect | null>(null);
  const popoverRef = useRef<HTMLDivElement>(null);
  const spanRefs = useRef<Record<number, HTMLSpanElement | null>>({});

  useEffect(() => {
    if (externalOpenIdx === null || externalOpenIdx === undefined) return;
    const el = spanRefs.current[externalOpenIdx];
    if (el) {
      el.scrollIntoView({ behavior: "smooth", block: "nearest" });
      setSelectedIdx(externalOpenIdx);
      setPopoverRect(el.getBoundingClientRect());
    }
    onClearExternalOpen?.();
  }, [externalOpenIdx, onClearExternalOpen]);

  useEffect(() => {
    if (selectedIdx === null) return;
    const onDocClick = (e: MouseEvent) => {
      if (popoverRef.current && !popoverRef.current.contains(e.target as Node)) {
        setSelectedIdx(null);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setSelectedIdx(null);
    };
    window.addEventListener("mousedown", onDocClick);
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("mousedown", onDocClick);
      window.removeEventListener("keydown", onKey);
    };
  }, [selectedIdx]);

  if (!node.tokens || node.tokens.length === 0) {
    const plain = trimLeadingSpace ? node.text.replace(/^\s+/, "") : node.text;
    return <span className="plain-node-text">{plain}</span>;
  }

  const firstNonEmptyIdx = trimLeadingSpace
    ? node.tokens.findIndex(
        (t) => SPECIAL_TOKEN_RE.test(t.text.trim()) || t.text.trim().length > 0
      )
    : 0;

  // Coalesce multi-subword BPE words (e.g. " Acoust" + "ic") so visual highlights
  // underline whole words cleanly instead of jagged subword shards, while preserving
  // exact per-token hover telemetry and click-to-fork surgery!
  const wordGroupProb: number[] = new Array(node.tokens.length);
  const wordGroupKl: (number | undefined)[] = new Array(node.tokens.length);
  const wordGroupTop1Flip: (boolean | undefined)[] = new Array(node.tokens.length);
  const wordJoinLeft: boolean[] = new Array(node.tokens.length).fill(false);
  const wordJoinRight: boolean[] = new Array(node.tokens.length).fill(false);
  let gi = 0;
  while (gi < node.tokens.length) {
    const t0 = node.tokens[gi];
    if (SPECIAL_TOKEN_RE.test(t0.text.trim()) || !/[A-Za-z0-9]/.test(t0.text)) {
      wordGroupProb[gi] = t0.prob;
      wordGroupKl[gi] = t0.klBits;
      wordGroupTop1Flip[gi] = t0.top1Changed;
      gi++;
      continue;
    }
    let gj = gi + 1;
    let jointProb = t0.prob;
    let maxKl = t0.klBits;
    let anyFlip = t0.top1Changed;
    while (gj < node.tokens.length) {
      const tn = node.tokens[gj];
      // Continuation subword starts directly with a letter/digit/apostrophe (no leading space/newline)
      if (
        !SPECIAL_TOKEN_RE.test(tn.text.trim()) &&
        /^[A-Za-z0-9'’]/.test(tn.text)
      ) {
        jointProb *= tn.prob;
        if (tn.klBits !== undefined) {
          maxKl = maxKl === undefined ? tn.klBits : Math.max(maxKl, tn.klBits);
        }
        if (tn.top1Changed) anyFlip = true;
        gj++;
      } else {
        break;
      }
    }
    for (let k = gi; k < gj; k++) {
      wordGroupProb[k] = jointProb;
      wordGroupKl[k] = maxKl;
      wordGroupTop1Flip[k] = anyFlip;
      if (k > gi) wordJoinLeft[k] = true;
      if (k < gj - 1) wordJoinRight[k] = true;
    }
    gi = gj;
  }

  const hoveredToken: TokenSpan | null =
    hoveredIdx !== null ? node.tokens[hoveredIdx] ?? null : null;
  const selectedToken: TokenSpan | null =
    selectedIdx !== null ? node.tokens[selectedIdx] ?? null : null;

  return (
    <>
      {node.tokens.map((tok, idx) => {
        if (trimLeadingSpace && firstNonEmptyIdx > 0 && idx < firstNonEmptyIdx) {
          return null;
        }
        const colors = tokenLensColors(
          wordGroupProb[idx] ?? tok.prob,
          wordGroupKl[idx],
          wordGroupTop1Flip[idx],
          lens
        );
        const isSelected = selectedIdx === idx;
        const isExtHit = externalHighlightIdx === idx;
        const isFresh = Boolean(node.meta?.streaming && idx >= node.tokens.length - 3);
        const isSpecial = SPECIAL_TOKEN_RE.test(tok.text.trim());
        const displayText =
          !isSpecial && trimLeadingSpace && idx === firstNonEmptyIdx
            ? tok.text.replace(/^\s+/, "")
            : tok.text;
        const leadMatch = !isSpecial ? displayText.match(/^([ \t]+)(.+)$/s) : null;
        const leadingWs = leadMatch ? leadMatch[1] : "";
        const coreText = leadMatch ? leadMatch[2] : displayText;
        const hasHighlight =
          !isSpecial &&
          coreText.trim().length > 0 &&
          (isSelected || isExtHit || (lens !== "clean" && colors.border !== "transparent"));
        const highlightStyle = hasHighlight
          ? {
              backgroundColor:
                isSelected || isExtHit ? "var(--accent-soft)" : colors.bg,
              borderBottomColor:
                isSelected || isExtHit ? "var(--accent)" : colors.border,
            }
          : undefined;
        return (
          <span
            key={`${node.id}-t-${idx}`}
            ref={(el) => {
              spanRefs.current[idx] = el;
            }}
            className={[
              "tok-span",
              !leadingWs && hasHighlight ? "heatmap-on" : "",
              !leadingWs && wordJoinLeft[idx] ? "tok-join-left" : "",
              !leadingWs && wordJoinRight[idx] ? "tok-join-right" : "",
              !leadingWs && lens === "surprise"
                ? "lens-surprise"
                : !leadingWs && lens === "loop"
                  ? "lens-loop"
                  : "",
              colors.strong ? "tok-strong" : "",
              interactive ? "tok-interactive" : "",
              isSelected ? "tok-selected" : "",
              isExtHit ? "tok-spark-hit" : "",
              isFresh ? "tok-bloom" : "",
            ]
              .filter(Boolean)
              .join(" ")}
            style={!leadingWs ? highlightStyle : undefined}
            onMouseEnter={(e) => {
              if (!interactive || lens === "clean") return;
              setHoveredIdx(idx);
              setHoverRect(e.currentTarget.getBoundingClientRect());
            }}
            onMouseLeave={() => {
              if (!interactive) return;
              setHoveredIdx((prev) => (prev === idx ? null : prev));
            }}
            onClick={(e) => {
              if (!interactive) return;
              e.stopPropagation();
              if (selectedIdx === idx) {
                setSelectedIdx(null);
              } else {
                setSelectedIdx(idx);
                setPopoverRect(e.currentTarget.getBoundingClientRect());
              }
            }}
          >
            {isSpecial ? (
              <span className="eos-badge" title={tok.text}>
                END
              </span>
            ) : leadingWs ? (
              <>
                {leadingWs}
                <span
                  className={[
                    "tok-span",
                    hasHighlight ? "heatmap-on" : "",
                    wordJoinLeft[idx] ? "tok-join-left" : "",
                    wordJoinRight[idx] ? "tok-join-right" : "",
                    lens === "surprise"
                      ? "lens-surprise"
                      : lens === "loop"
                        ? "lens-loop"
                        : "",
                    colors.strong ? "tok-strong" : "",
                  ]
                    .filter(Boolean)
                    .join(" ")}
                  style={highlightStyle}
                >
                  {coreText}
                </span>
              </>
            ) : (
              coreText
            )}
          </span>
        );
      })}

      {/* Floating hover tooltip (portaled to body so transformed ancestors never trap position:fixed) */}
      {interactive &&
        lens !== "clean" &&
        hoveredToken &&
        hoverRect &&
        selectedIdx === null &&
        createPortal(
          <div
            className="token-hover-hud"
            style={{
              left: Math.min(window.innerWidth - 280, Math.max(12, hoverRect.left)),
              top: Math.max(12, hoverRect.top - 82),
            }}
          >
            <div className="token-hud-top">
              <code className="token-hud-glyph">
                {formatTokenVisible(hoveredToken.tokenStr || hoveredToken.text)}
              </code>
              <span
                className="token-hud-prob"
                style={{ color: probAccentColor(hoveredToken.prob) }}
              >
                {(hoveredToken.prob * 100).toFixed(1)}%
              </span>
            </div>
            <div className="token-hud-meta">
              <span>Uncertainty {hoveredToken.entropy.toFixed(1)}b</span>
              {hoveredToken.klBits !== undefined && (
                <>
                  <span>·</span>
                  <span style={{ color: "var(--sig-loop)" }}>
                    Loop shift {hoveredToken.klBits.toFixed(1)}b
                  </span>
                </>
              )}
            </div>
          </div>,
          document.body
        )}

      {/* Alternatives Popover (portaled to body so transformed ancestors never trap position:fixed) */}
      {interactive &&
        selectedToken &&
        popoverRect &&
        selectedIdx !== null &&
        createPortal(
          <div
            ref={popoverRef}
            className="token-surgery-popover"
            style={{
              left: Math.min(window.innerWidth - 324, Math.max(12, popoverRect.left)),
              top: Math.min(window.innerHeight - 370, Math.max(12, popoverRect.bottom + 8)),
            }}
            onClick={(e) => e.stopPropagation()}
          >
            <div className="surgery-header">
              <div className="surgery-title">
                <GitBranch size={13} />
                <span>Alternatives</span>
              </div>
              <div className="surgery-entropy">
                <span>Uncertainty {selectedToken.entropy.toFixed(1)}b</span>
                {selectedToken.klBits !== undefined && (
                  <span style={{ color: "var(--sig-loop)", marginLeft: 6 }}>
                    · Loop {selectedToken.klBits.toFixed(1)}b
                  </span>
                )}
              </div>
            </div>

            {selectedToken.top1Changed && selectedToken.p1Top1 && selectedToken.p3Top1 && (
              <div className="surgery-loop-flip">
                Top choice in a 1-pass run: <code>{formatTokenVisible(selectedToken.p1Top1)}</code> · Top choice in a 3-pass run:{" "}
                <code>{formatTokenVisible(selectedToken.p3Top1)}</code>
              </div>
            )}

            <div className="surgery-subtitle">
              Choose an alternative to branch from this point:
            </div>

            <div className="surgery-list">
              {selectedToken.topK.map((opt) => {
                const isChosen = opt.id === selectedToken.tokenId;
                const pct = Math.max(0.1, opt.prob * 100);
                return (
                  <button
                    key={opt.id}
                    className={`surgery-row ${isChosen ? "is-chosen" : ""}`}
                    disabled={isGenerating}
                    onClick={() => {
                      onForkAtToken?.(node.id, selectedIdx, opt);
                      setSelectedIdx(null);
                    }}
                  >
                    <div
                      className="surgery-bar"
                      style={{
                        width: `${Math.min(100, pct)}%`,
                        backgroundColor: isChosen
                          ? "var(--accent-soft)"
                          : "var(--focus-soft)",
                      }}
                    />
                    <div className="surgery-row-content">
                      <code className="surgery-token">
                        {formatTokenVisible(opt.text)}
                      </code>
                      <span className="surgery-metrics">
                        {isChosen && <span className="chosen-dot">●</span>}
                        <span className="surgery-pct">
                          {pct >= 1 ? `${pct.toFixed(1)}%` : `${pct.toFixed(2)}%`}
                        </span>
                        <ArrowRight size={11} className="surgery-fork-ico" />
                      </span>
                    </div>
                  </button>
                );
              })}
            </div>
          </div>,
          document.body
        )}
    </>
  );
};
