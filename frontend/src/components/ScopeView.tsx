import React, { useEffect, useState } from "react";
import {
  Activity,
  GitBranch,
  Layers,
  Play,
  RefreshCw,
  Sliders,
  Square,
} from "lucide-react";
import { fetchCone, probeNextTokens, streamGenerate } from "../api";
import type {
  ConeNode,
  ConeResponse,
  ProbeResponse,
  SamplerConfig,
  TokenSpan,
} from "../types";
import { formatTokenVisible, probAccentColor } from "../utils/tree";

interface ScopeViewProps {
  promptText: string;
  sampler: SamplerConfig;
  modelReady: boolean;
  loopPassControl: boolean;
  defaultNumPasses: number;
  onSamplerChange: (next: SamplerConfig) => void;
  onAdoptTextBranch: (
    text: string,
    tokens: TokenSpan[],
    meta: { numPasses?: number; forcedToken?: string }
  ) => void;
  onForkFromTokenId: (tokenId: number, tokenText: string) => void;
}

interface RaceLane {
  passes: number;
  label: string;
  text: string;
  tokens: TokenSpan[];
  done: boolean;
}

const INITIAL_LANES: RaceLane[] = [
  { passes: 1, label: "1 Pass", text: "", tokens: [], done: false },
  { passes: 2, label: "2 Passes", text: "", tokens: [], done: false },
  { passes: 3, label: "3 Passes (Default)", text: "", tokens: [], done: false },
  { passes: 4, label: "4 Passes", text: "", tokens: [], done: false },
];

export const ScopeView: React.FC<ScopeViewProps> = ({
  promptText,
  sampler,
  modelReady,
  loopPassControl,
  defaultNumPasses,
  onSamplerChange,
  onAdoptTextBranch,
  onForkFromTokenId,
}) => {
  const [cone, setCone] = useState<ConeResponse | null>(null);
  const [coneLoading, setConeLoading] = useState(false);
  const [coneDepth, setConeDepth] = useState(2);

  const [waterfall, setWaterfall] = useState<ProbeResponse | null>(null);
  const [wfLoading, setWfLoading] = useState(false);

  const [raceLanes, setRaceLanes] = useState<RaceLane[]>(INITIAL_LANES);
  const [racing, setRacing] = useState(false);
  const [raceAbort, setRaceAbort] = useState<AbortController | null>(null);
  const [raceError, setRaceError] = useState<string | null>(null);

  const loadDiagnostics = async () => {
    if (!modelReady) return;
    setConeLoading(true);
    setWfLoading(true);
    try {
      const [c, wf] = await Promise.all([
        fetchCone({
          prompt: promptText,
          depth: coneDepth,
          maxChildren: 3,
          topP: 0.85,
          numPasses: sampler.numPasses,
          prependBos: sampler.prependBos,
        }),
        probeNextTokens({
          prompt: promptText,
          topK: 8,
          loopLens: true,
          prependBos: sampler.prependBos,
        }),
      ]);
      setCone(c);
      setWaterfall(wf);
    } catch {
      // handled in empty state
    } finally {
      setConeLoading(false);
      setWfLoading(false);
    }
  };

  useEffect(() => {
    loadDiagnostics();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [promptText, coneDepth, sampler.numPasses, modelReady]);

  const runLoopRace = async () => {
    if (!modelReady || !loopPassControl || racing) return;
    const ctrl = new AbortController();
    setRaceAbort(ctrl);
    setRaceError(null);
    setRacing(true);
    setRaceLanes(INITIAL_LANES.map((l) => ({ ...l, text: "", tokens: [], done: false })));

    try {
      await streamGenerate(
        promptText,
        { ...sampler, maxTokens: Math.min(64, sampler.maxTokens) },
        {
          onStep: (_step, items) => {
            setRaceLanes((prev) => {
              const next = [...prev];
              for (const it of items) {
                const lane = next[it.branchIndex];
                if (!lane) continue;
                next[it.branchIndex] = {
                  ...lane,
                  text: lane.text + it.text,
                  tokens: [
                    ...lane.tokens,
                    {
                      tokenId: it.tokenId,
                      text: it.text,
                      tokenStr: it.tokenStr,
                      logprob: it.logprob,
                      prob: it.prob,
                      entropy: it.entropy,
                      topK: it.topK,
                    },
                  ],
                  done: it.finished,
                };
              }
              return next;
            });
          },
          onError: setRaceError,
        },
        { mode: "loop_race", overrideN: 4, signal: ctrl.signal }
      );
    } catch (err) {
      if (!ctrl.signal.aborted) {
        setRaceError(err instanceof Error ? err.message : "Loop-pass comparison failed.");
      }
    } finally {
      setRacing(false);
      setRaceAbort(null);
    }
  };

  const renderConeBranch = (node: ConeNode, depthIdx: number): React.ReactNode => {
    const pct = node.prob * 100;
    const cumPct = node.cumProb * 100;
    return (
      <div key={`${depthIdx}-${node.tokenId}-${node.cumProb}`} className="cone-branch">
        <button
          className="cone-chip"
          onClick={() => onForkFromTokenId(node.tokenId, node.text)}
          title={`Word odds ${pct.toFixed(1)}% · path odds ${cumPct.toFixed(1)}% — click to branch`}
        >
          <span
            className="cone-chip-bar"
            style={{
              width: `${Math.min(100, Math.max(4, pct))}%`,
              backgroundColor: `color-mix(in srgb, ${probAccentColor(node.prob)} 18%, transparent)`,
            }}
          />
          <code className="cone-glyph">{formatTokenVisible(node.text)}</code>
          <span className="cone-pct" style={{ color: probAccentColor(node.prob) }}>
            {pct >= 1 ? `${pct.toFixed(0)}%` : `${pct.toFixed(1)}%`}
          </span>
        </button>
        {node.children.length > 0 && (
          <div className="cone-children">
            {node.children.map((child) => renderConeBranch(child, depthIdx + 1))}
          </div>
        )}
      </div>
    );
  };

  const p1Map = new Map<number, number>();
  if (waterfall?.passes?.[0]) {
    for (const opt of waterfall.passes[0].topK) p1Map.set(opt.id, opt.prob);
  }

  return (
    <div className="scope-shell">
      <div className="scope-context-bar">
        <Activity size={13} className="scope-accent" />
        <span className="scope-context-label">At cursor:</span>
        <span className="scope-context-tail">
          …{promptText.slice(-110) || "(empty)"}
        </span>
        <button
          className="btn-ghost btn-xs"
          onClick={loadDiagnostics}
          disabled={coneLoading || wfLoading}
        >
          <RefreshCw size={12} className={coneLoading ? "spin" : ""} /> Refresh
        </button>
      </div>

      <div className="scope-grid">
        {/* Panel 1: Probability Tree */}
        <section className="scope-card">
          <div className="scope-card-head">
            <div className="scope-card-title">
              <GitBranch size={14} />
              <span>Probability Tree</span>
            </div>
            <div className="scope-card-controls">
              <span className="scope-meta">
                {cone ? `Uncertainty ${cone.entropy.toFixed(1)}b` : ""}
              </span>
              <div className="loop-pills">
                {[2, 3].map((d) => (
                  <button
                    key={d}
                    className={`loop-pill ${coneDepth === d ? "active" : ""}`}
                    onClick={() => setConeDepth(d)}
                  >
                    {d} steps
                  </button>
                ))}
              </div>
            </div>
          </div>

          <div className="cone-canvas">
            {coneLoading && !cone ? (
              <div className="scope-placeholder">Calculating likely paths…</div>
            ) : cone && cone.children.length > 0 ? (
              <div className="cone-root-list">
                {cone.children.map((c) => renderConeBranch(c, 0))}
              </div>
            ) : (
              <div className="scope-placeholder">No predictions yet.</div>
            )}
          </div>
        </section>

        {/* Panel 2: Loop Passes (1 -> 2 -> 3) + Loop Strength */}
        <section className="scope-card">
          <div className="scope-card-head">
            <div className="scope-card-title">
              <Layers size={14} />
              <span>
                {loopPassControl
                  ? "Loop Passes (1 → 2 → 3)"
                  : `Loop Passes (fixed at ${defaultNumPasses}×)`}
              </span>
            </div>
            {waterfall?.passes && (
              <span className="scope-meta" title="Next-word uncertainty across passes">
                {waterfall.passes.map((p) => `${p.entropy.toFixed(1)}b`).join(" → ")}
              </span>
            )}
          </div>

          {wfLoading && !waterfall ? (
            <div className="scope-placeholder">Comparing passes…</div>
          ) : waterfall?.passes ? (
            <div className="wf-cols">
              {waterfall.passes.map((pass) => (
                <div key={pass.numPasses} className="wf-col">
                  <div className="wf-col-head">
                    <span>
                      Pass {pass.numPasses}
                      {pass.numPasses === defaultNumPasses ? " (default)" : ""}
                    </span>
                    <span className="wf-ent">{pass.entropy.toFixed(1)}b</span>
                  </div>
                  <div className="wf-rows">
                    {pass.topK.slice(0, 6).map((opt) => {
                      const pct = opt.prob * 100;
                      const prevP = p1Map.get(opt.id);
                      const delta =
                        pass.numPasses === 3 && prevP !== undefined
                          ? (opt.prob - prevP) * 100
                          : null;
                      return (
                        <button
                          key={opt.id}
                          className="wf-row"
                          onClick={() => onForkFromTokenId(opt.id, opt.text)}
                        >
                          <div
                            className="wf-bar"
                            style={{
                              width: `${Math.min(100, pct)}%`,
                              backgroundColor: `color-mix(in srgb, ${probAccentColor(opt.prob)} 18%, transparent)`,
                            }}
                          />
                          <code className="wf-glyph">
                            {formatTokenVisible(opt.text)}
                          </code>
                          <span className="wf-pct">
                            {pct.toFixed(1)}%
                            {delta !== null && Math.abs(delta) >= 1 && (
                              <span className={delta > 0 ? "delta-up" : "delta-down"}>
                                {delta > 0 ? "↑" : "↓"}
                              </span>
                            )}
                          </span>
                        </button>
                      );
                    })}
                  </div>
                </div>
              ))}
            </div>
          ) : null}

          {loopPassControl && (
            <div className="steer-box">
              <div className="steer-head">
                <Sliders size={13} />
                <span>Loop Strength</span>
                <span className="steer-val">
                  {sampler.loopAlpha === 0
                    ? "Default (0.0)"
                    : sampler.loopAlpha > 0
                      ? `Stronger (+${sampler.loopAlpha.toFixed(1)})`
                      : `Lighter (${sampler.loopAlpha.toFixed(1)})`}
                </span>
              </div>
              <input
                type="range"
                min={-1.0}
                max={1.4}
                step={0.1}
                value={sampler.loopAlpha}
                onChange={(e) =>
                  onSamplerChange({ ...sampler, loopAlpha: Number(e.target.value) })
                }
              />
              <div className="steer-hint">
                Amplifies or softens the difference between 3 passes and 1 pass when generating branches.
              </div>
            </div>
          )}
        </section>
      </div>

      {/* Panel 3: Compare Loop Passes side-by-side */}
      <section className="scope-card race-card">
        <div className="scope-card-head">
          <div className="scope-card-title">
            <Layers size={14} />
            <span>Compare Loop Passes</span>
          </div>
          {!loopPassControl ? (
            <span className="scope-meta">Pass comparisons unavailable for this llama.cpp build</span>
          ) : racing ? (
            <button
              className="btn-danger btn-sm"
              onClick={() => raceAbort?.abort()}
            >
              <Square size={12} /> Stop
            </button>
          ) : (
            <button
              className="btn-primary btn-sm"
              disabled={!modelReady}
              onClick={runLoopRace}
            >
              <Play size={12} /> Generate 1–4 Passes
            </button>
          )}
        </div>

        {raceError && <div className="scope-placeholder">{raceError}</div>}

        {loopPassControl ? (
          <div className="race-grid">
            {raceLanes.map((lane) => (
              <div key={lane.passes} className="race-lane">
                <div className="race-lane-head">
                  <span className="race-lane-label">{lane.label}</span>
                  {lane.text && !racing && (
                    <button
                      className="btn-secondary btn-xs"
                      onClick={() =>
                        onAdoptTextBranch(lane.text, lane.tokens, {
                          numPasses: lane.passes,
                        })
                      }
                    >
                      Use Branch
                    </button>
                  )}
                </div>
                <div className="race-lane-body">
                  {lane.text ? (
                    <>
                      {lane.text.replace(/^ /, "").replace(/<\|endoftext\|>/g, "")}
                      {lane.text.includes("<|endoftext|>") && (
                        <span className="eos-badge" title="<|endoftext|>">
                          END
                        </span>
                      )}
                    </>
                  ) : (
                    <span className="race-placeholder">
                      Generate side-by-side continuations at 1, 2, 3, and 4 loop passes from your current cursor.
                    </span>
                  )}
                </div>
              </div>
            ))}
          </div>
        ) : (
          <div className="scope-placeholder">
            This build can report only the fixed {defaultNumPasses}× pass count; cross-pass comparisons are disabled.
          </div>
        )}
      </section>
    </div>
  );
};
