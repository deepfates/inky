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

function formatPct(prob: number): string {
  const pct = Math.max(0, Math.min(100, prob * 100));
  if (pct >= 10) return `${pct.toFixed(1)}%`;
  if (pct >= 1) return `${pct.toFixed(1)}%`;
  return `${pct.toFixed(2)}%`;
}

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
    setSelectedIdx(null);
    setHoveredIdx(null);
  }, [node.id]);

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

  // Coalesce multi-subword BPE words (e.g. " deliber" + "ately") so visual highlights
  // underline whole words cleanly instead of jagged subword shards, while tracking
  // which subword actually drove the highlight so clicking a passenger subword
  // (like "ately" at 100% / 0.0b) opens the driving subword (" deliber") instead!
  const nToks = node.tokens.length;
  const wordGroupProb: number[] = new Array(nToks);
  const wordGroupKl: (number | undefined)[] = new Array(nToks);
  const wordGroupTop1Flip: (boolean | undefined)[] = new Array(nToks);
  const wordGroupStart: number[] = new Array(nToks);
  const wordGroupEnd: number[] = new Array(nToks);
  const wordGroupLeadIdx: number[] = new Array(nToks);
  const wordJoinLeft: boolean[] = new Array(nToks).fill(false);
  const wordJoinRight: boolean[] = new Array(nToks).fill(false);

  let gi = 0;
  while (gi < nToks) {
    const t0 = node.tokens[gi];
    if (SPECIAL_TOKEN_RE.test(t0.text.trim()) || !/[A-Za-z0-9]/.test(t0.text)) {
      wordGroupProb[gi] = t0.prob;
      wordGroupKl[gi] = t0.klBits;
      wordGroupTop1Flip[gi] = t0.top1Changed;
      wordGroupStart[gi] = gi;
      wordGroupEnd[gi] = gi + 1;
      wordGroupLeadIdx[gi] = gi;
      gi++;
      continue;
    }
    let gj = gi + 1;
    let jointProb = t0.prob;
    let maxKl = t0.klBits;
    let anyFlip = t0.top1Changed;
    while (gj < nToks) {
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

    // Determine which subword in [gi, gj) actually drives the current lens highlight
    let leadIdx = gi;
    if (gj - gi > 1) {
      if (lens === "loop") {
        let bestScore = -1;
        for (let k = gi; k < gj; k++) {
          const tk = node.tokens[k];
          const score = (tk.top1Changed ? 1000 : 0) + (tk.klBits ?? -1);
          if (score > bestScore) {
            bestScore = score;
            leadIdx = k;
          }
        }
      } else if (lens === "surprise") {
        let minP = Infinity;
        for (let k = gi; k < gj; k++) {
          if (node.tokens[k].prob < minP) {
            minP = node.tokens[k].prob;
            leadIdx = k;
          }
        }
      }
    }

    for (let k = gi; k < gj; k++) {
      wordGroupProb[k] = jointProb;
      wordGroupKl[k] = maxKl;
      wordGroupTop1Flip[k] = anyFlip;
      wordGroupStart[k] = gi;
      wordGroupEnd[k] = gj;
      wordGroupLeadIdx[k] = leadIdx;
      if (k > gi) wordJoinLeft[k] = true;
      if (k < gj - 1) wordJoinRight[k] = true;
    }
    gi = gj;
  }

  const resolveSubwordIdx = (idx: number): number => {
    if (wordGroupEnd[idx] - wordGroupStart[idx] <= 1) return idx;
    const tok = node.tokens[idx];
    if (lens === "loop") {
      if (tok.top1Changed || (tok.klBits ?? 0) >= 0.55) return idx;
      if (wordGroupTop1Flip[idx] || (wordGroupKl[idx] ?? 0) >= 0.55) {
        return wordGroupLeadIdx[idx];
      }
      return idx;
    }
    if (lens === "surprise") {
      if (tok.prob < 0.25) return idx;
      if ((wordGroupProb[idx] ?? tok.prob) < 0.25) return wordGroupLeadIdx[idx];
      return idx;
    }
    return idx;
  };

  const hoveredToken: TokenSpan | null =
    hoveredIdx !== null ? node.tokens[hoveredIdx] ?? null : null;
  const selectedToken: TokenSpan | null =
    selectedIdx !== null ? node.tokens[selectedIdx] ?? null : null;

  const selectedGroupStart =
    selectedIdx !== null ? wordGroupStart[selectedIdx] ?? selectedIdx : 0;
  const selectedGroupEnd =
    selectedIdx !== null ? wordGroupEnd[selectedIdx] ?? selectedIdx + 1 : 0;
  const selectedIsMultiSubword =
    selectedIdx !== null && selectedGroupEnd - selectedGroupStart > 1;
  const selectedInTopK =
    selectedToken !== null &&
    selectedToken.topK.some((opt) => opt.id === selectedToken.tokenId);

  const selectedP3Prob =
    selectedToken && selectedToken.p1Prob !== undefined
      ? Math.max(0, Math.min(1, selectedToken.p1Prob + (selectedToken.probDelta ?? 0)))
      : null;
  const selectedDeltaPp =
    selectedToken && selectedToken.p1Prob !== undefined && selectedP3Prob !== null
      ? (selectedP3Prob - selectedToken.p1Prob) * 100
      : null;
  const generatedPasses = node.meta?.numPasses;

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
        const isPureWhitespace = !isSpecial && coreText.trim().length === 0;

        // Pure whitespace tokens (like standalone ' ' tokId=220 or '\n') stay non-clickable
        // in prose so stray clicks between words never hijack adjacent word selection.
        if (isPureWhitespace) {
          return (
            <span
              key={`${node.id}-t-${idx}`}
              ref={(el) => {
                spanRefs.current[idx] = el;
              }}
              className={`tok-ws ${isSelected ? "tok-selected" : ""} ${isExtHit ? "tok-spark-hit" : ""}`.trim()}
            >
              {displayText}
            </span>
          );
        }

        const hasHighlight =
          !isSpecial &&
          (isSelected || isExtHit || (lens !== "clean" && colors.border !== "transparent"));
        const highlightStyle = hasHighlight
          ? {
              backgroundColor:
                isSelected || isExtHit ? "var(--accent-soft)" : colors.bg,
              borderBottomColor:
                isSelected || isExtHit ? "var(--accent)" : colors.border,
            }
          : undefined;

        const tokenEl = (
          <span
            ref={(el) => {
              spanRefs.current[idx] = el;
            }}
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
              interactive ? "tok-interactive" : "",
              isSelected ? "tok-selected" : "",
              isExtHit ? "tok-spark-hit" : "",
              isFresh ? "tok-bloom" : "",
            ]
              .filter(Boolean)
              .join(" ")}
            style={highlightStyle}
            onMouseEnter={(e) => {
              if (!interactive || lens === "clean") return;
              const targetIdx = resolveSubwordIdx(idx);
              const anchorEl = spanRefs.current[targetIdx] ?? e.currentTarget;
              setHoveredIdx(targetIdx);
              setHoverRect(anchorEl.getBoundingClientRect());
            }}
            onMouseLeave={() => {
              if (!interactive) return;
              const targetIdx = resolveSubwordIdx(idx);
              setHoveredIdx((prev) =>
                prev === idx || prev === targetIdx ? null : prev
              );
            }}
            onClick={(e) => {
              if (!interactive) return;
              e.stopPropagation();
              const targetIdx = resolveSubwordIdx(idx);
              if (selectedIdx === targetIdx) {
                setSelectedIdx(null);
              } else {
                const anchorEl = spanRefs.current[targetIdx] ?? e.currentTarget;
                setSelectedIdx(targetIdx);
                setPopoverRect(anchorEl.getBoundingClientRect());
              }
            }}
          >
            {isSpecial ? (
              <span className="eos-badge" title={tok.text}>
                END
              </span>
            ) : (
              coreText
            )}
          </span>
        );

        // Render leading whitespace OUTSIDE the interactive span so hitboxes and
        // bounding rects stay tightly bound to the visible word even across line wraps.
        if (leadingWs) {
          return (
            <React.Fragment key={`${node.id}-t-${idx}`}>
              {leadingWs}
              {tokenEl}
            </React.Fragment>
          );
        }

        return (
          <React.Fragment key={`${node.id}-t-${idx}`}>{tokenEl}</React.Fragment>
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
                {formatPct(hoveredToken.prob)}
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
              left: Math.min(window.innerWidth - 332, Math.max(12, popoverRect.left)),
              top: Math.min(window.innerHeight - 400, Math.max(12, popoverRect.bottom + 8)),
            }}
            onClick={(e) => e.stopPropagation()}
          >
            <div className="surgery-header">
              <div className="surgery-title">
                <GitBranch size={13} />
                <code className="surgery-selected-tok">
                  {formatTokenVisible(selectedToken.tokenStr || selectedToken.text)}
                </code>
                <span
                  className="surgery-selected-prob"
                  style={{ color: probAccentColor(selectedToken.prob) }}
                >
                  {formatPct(selectedToken.prob)}
                </span>
              </div>
              <div className="surgery-entropy">
                <span>H {selectedToken.entropy.toFixed(1)}b</span>
                {selectedToken.klBits !== undefined && (
                  <span style={{ color: "var(--sig-loop)", marginLeft: 5 }}>
                    · Loop {selectedToken.klBits.toFixed(1)}b
                  </span>
                )}
              </div>
            </div>

            {selectedIsMultiSubword && (
              <div className="surgery-subwords" title="This word spans multiple tokens — click any piece to inspect it">
                <span className="surgery-subwords-label">Pieces:</span>
                {Array.from(
                  { length: selectedGroupEnd - selectedGroupStart },
                  (_, offset) => {
                    const k = selectedGroupStart + offset;
                    const piece = node.tokens[k];
                    const active = k === selectedIdx;
                    return (
                      <button
                        key={k}
                        type="button"
                        className={`surgery-subword-pill ${active ? "active" : ""}`}
                        onClick={() => {
                          setSelectedIdx(k);
                          const el = spanRefs.current[k];
                          if (el) setPopoverRect(el.getBoundingClientRect());
                        }}
                      >
                        <code>{formatTokenVisible(piece.tokenStr || piece.text)}</code>
                        {piece.klBits !== undefined && piece.klBits >= 0.55 && (
                          <span className="subword-kl-dot" />
                        )}
                      </button>
                    );
                  }
                )}
              </div>
            )}

            {selectedToken.klBits !== undefined &&
              selectedToken.p1Prob !== undefined &&
              selectedP3Prob !== null &&
              selectedDeltaPp !== null && (
                <div className="surgery-loop-flip">
                  <div className="surgery-loop-line">
                    <span>
                      Pass 1 → 3 on{" "}
                      <code>{formatTokenVisible(selectedToken.tokenStr || selectedToken.text)}</code>:{" "}
                      {formatPct(selectedToken.p1Prob)} → {formatPct(selectedP3Prob)}{" "}
                      <span
                        className={
                          selectedDeltaPp > 0.5
                            ? "loop-delta-pos"
                            : selectedDeltaPp < -0.5
                              ? "loop-delta-neg"
                              : ""
                        }
                      >
                        ({selectedDeltaPp >= 0 ? "+" : ""}
                        {selectedDeltaPp.toFixed(1)}pp)
                      </span>
                    </span>
                    {generatedPasses && generatedPasses !== 3 && (
                      <span className="surgery-loop-note"> · turn was {generatedPasses}×</span>
                    )}
                  </div>
                  {selectedToken.top1Changed &&
                    selectedToken.p1Top1 &&
                    selectedToken.p3Top1 && (
                      <div className="surgery-loop-line is-top1">
                        #1 pick flipped: <code>{formatTokenVisible(selectedToken.p1Top1)}</code>{" "}
                        → <code>{formatTokenVisible(selectedToken.p3Top1)}</code>
                        {selectedToken.p3Top1 === selectedToken.text ? (
                          <span className="surgery-loop-note"> (chosen)</span>
                        ) : (
                          <span className="surgery-loop-note">
                            {" "}
                            (sampled <code>{formatTokenVisible(selectedToken.text)}</code>)
                          </span>
                        )}
                      </div>
                    )}
                </div>
              )}

            {!selectedInTopK && (
              <div className="surgery-chosen-note">
                Chosen <code>{formatTokenVisible(selectedToken.tokenStr || selectedToken.text)}</code>{" "}
                ({formatPct(selectedToken.prob)}) ranked outside the top {selectedToken.topK.length}.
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
