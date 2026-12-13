import React from "react";
import { Compass, RefreshCw, ArrowRight, X } from "lucide-react";
import type { HorizonItem, HorizonResponse } from "../types";
import { formatTokenVisible, probAccentColor } from "../utils/tree";

interface HorizonRailProps {
  horizon: HorizonResponse | null;
  loading: boolean;
  isGenerating: boolean;
  numPasses: number;
  loopControl?: boolean;
  panelWidth?: number;
  onRefresh: () => void;
  onHoverHorizon: (item: HorizonItem | null) => void;
  onAdoptHorizon: (item: HorizonItem) => void;
  onClose: () => void;
}

export const HorizonRail: React.FC<HorizonRailProps> = ({
  horizon,
  loading,
  isGenerating,
  numPasses,
  loopControl = true,
  panelWidth,
  onRefresh,
  onHoverHorizon,
  onAdoptHorizon,
  onClose,
}) => {
  return (
    <aside
      className="horizon-rail"
      style={panelWidth ? { width: panelWidth, minWidth: panelWidth } : undefined}
      onMouseLeave={() => onHoverHorizon(null)}
    >
      <div className="horizon-head">
        <div className="horizon-title">
          <Compass size={13} />
          <span>Lookahead</span>
          {loopControl && <span className="horizon-pass-tag">{numPasses}×</span>}
        </div>
        <div className="horizon-head-btns">
          <button
            className="btn-ghost btn-xs"
            disabled={loading || isGenerating}
            onClick={onRefresh}
            title="Refresh likely continuations"
          >
            <RefreshCw size={12} className={loading ? "spin" : ""} />
          </button>
          <button
            className="btn-ghost btn-xs"
            onClick={onClose}
            title="Hide Lookahead (])"
          >
            <X size={13} />
          </button>
        </div>
      </div>

      <div className="horizon-telemetry">
        {horizon ? (
          <>
            <span title="Entropy of the next-word distribution">
              Uncertainty {horizon.entropy.toFixed(1)} bits
            </span>
            {horizon.klBits !== null && (
              <span title="How much the next-word odds differ from a separate 1-pass run">
                · Loop shift {horizon.klBits.toFixed(1)}b
              </span>
            )}
          </>
        ) : (
          <span>{loading ? "Predicting next phrases…" : "Ready at cursor"}</span>
        )}
      </div>

      <div className="horizon-list">
        {loading && !horizon ? (
          <>
            {[0, 1, 2, 3].map((sk) => (
              <div key={sk} className="horizon-skeleton">
                <div className="skel-line short" />
                <div className="skel-line long" />
              </div>
            ))}
          </>
        ) : !horizon || horizon.items.length === 0 ? (
          <div className="horizon-empty">
            Most likely phrases continuing from your cursor will appear here.
          </div>
        ) : (
          horizon.items.map((item, idx) => {
            const pct = item.prob * 100;
            const deltaPct =
              item.loopDelta !== null ? item.loopDelta * 100 : null;
            return (
              <button
                key={item.tokenId}
                className="horizon-card"
                disabled={isGenerating}
                onMouseEnter={() => onHoverHorizon(item)}
                onMouseLeave={() => onHoverHorizon(null)}
                onClick={() => {
                  onHoverHorizon(null);
                  onAdoptHorizon(item);
                }}
                title="Hover to preview inline · click to start a new branch from this word"
              >
                <div
                  className="horizon-prob-bar"
                  style={{
                    width: `${Math.min(100, Math.max(4, pct))}%`,
                    backgroundColor: `color-mix(in srgb, ${probAccentColor(item.prob)} 15%, transparent)`,
                  }}
                />
                <div className="horizon-card-top">
                  <span className="horizon-idx">{idx + 1}</span>
                  <code className="horizon-hinge">
                    {formatTokenVisible(item.tokenStr)}
                  </code>
                  <span className="horizon-metrics">
                    <span style={{ color: probAccentColor(item.prob) }}>
                      {pct >= 1 ? `${pct.toFixed(1)}%` : `${pct.toFixed(2)}%`}
                    </span>
                    {deltaPct !== null && Math.abs(deltaPct) >= 0.8 && (
                      <span
                        className={`horizon-delta ${
                          deltaPct > 0 ? "up" : "down"
                        }`}
                        title="Probability difference vs. a separate 1-pass run"
                      >
                        {deltaPct > 0 ? "↑" : "↓"}
                        {Math.abs(deltaPct).toFixed(0)}%
                      </span>
                    )}
                  </span>
                </div>
                <div className="horizon-preview">
                  <span className="horizon-preview-first">{item.tokenStr}</span>
                  <span className="horizon-preview-rest">
                    {item.continuation}
                  </span>
                </div>
                <span className="horizon-adopt-hint">
                  Branch <ArrowRight size={10} />
                </span>
              </button>
            );
          })
        )}
      </div>

      <div className="horizon-foot">
        <span className="hover-only">Hover to preview in text · click to branch</span>
        <span className="touch-only">Tap any continuation to branch from here</span>
      </div>
    </aside>
  );
};
