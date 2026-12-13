import React, { useEffect, useMemo, useRef, useState } from "react";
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
  TopKOption,
} from "../types";
import { formatTokenVisible, probAccentColor } from "../utils/tree";

interface ScopeViewProps {
  promptText: string;
  sampler: SamplerConfig;
  modelReady: boolean;
  loopControl?: boolean;
  fixtureCone?: ConeResponse;
  fixtureWaterfall?: ProbeResponse;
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

interface CollapsedForkNode {
  tokenId: number;
  text: string;
  prob: number;
  cumProb: number;
  children: CollapsedForkNode[];
}

interface LiveSpectrumRow {
  id: number;
  text: string;
  rawProb: number;
  steeredProb: number;
  p1Prob: number | null;
  pruned: boolean;
}

const INITIAL_LANES: RaceLane[] = [
  { passes: 1, label: "1 Pass", text: "", tokens: [], done: false },
  { passes: 2, label: "2 Passes", text: "", tokens: [], done: false },
  { passes: 3, label: "3 Passes (Default)", text: "", tokens: [], done: false },
  { passes: 4, label: "4 Passes", text: "", tokens: [], done: false },
];

/**
 * Direct dimensionless information readout: effective branching factor 2^H
 * (the equivalent number of equally-likely next words competing at the cursor).
 * No arbitrary opaque labels — works identically across code, prose, and models.
 */
function effectiveChoicesCue(entropy: number): { label: string; tone: "high" | "mid" | "low" } {
  const eff = Math.pow(2, Math.max(0, Math.min(12, entropy)));
  const formatted =
    eff < 1.05
      ? "1 choice"
      : eff < 10
        ? `~${eff.toFixed(1)} choices`
        : `~${Math.round(eff)} choices`;
  if (eff < 2.2) return { label: formatted, tone: "high" };
  if (eff < 10) return { label: formatted, tone: "mid" };
  return { label: formatted, tone: "low" };
}

/**
 * Collapse obvious single-child high-confidence chains (e.g. " " -> "captain" -> "'s")
 * into readable phrases so every visible branch is an actual creative fork.
 */
function collapseForkNode(node: ConeNode): CollapsedForkNode {
  let cur = node;
  let text = cur.text;
  let prob = cur.prob;
  let cumProb = cur.cumProb;
  const firstId = cur.tokenId;

  while (cur.children.length === 1) {
    const only = cur.children[0];
    const trivialSelf = text.trim().length === 0;
    if (only.prob >= 0.82 || (trivialSelf && only.prob >= 0.55)) {
      text += only.text;
      prob = prob * only.prob;
      cumProb = only.cumProb;
      cur = only;
    } else {
      break;
    }
  }

  return {
    tokenId: firstId,
    text,
    prob,
    cumProb,
    children: cur.children.map(collapseForkNode),
  };
}

/**
 * Exact 60fps client-side recomputation of contrastive loop steering, temperature,
 * and min-P sampling cutoff from cached top-K logprobs. Zero network round-trips!
 */
function computeLiveSpectrum(
  waterfall: ProbeResponse | null,
  activePass: number,
  loopControl: boolean,
  temperature: number,
  minP: number,
  loopAlpha: number
): { rows: LiveSpectrumRow[]; entropy: number; keptCount: number; tailMass: number } {
  if (!waterfall) return { rows: [], entropy: 0, keptCount: 0, tailMass: 0 };

  let baseTopK: TopKOption[] = [];
  let p1TopK: TopKOption[] = [];
  let entropy = waterfall.entropy ?? 0;
  let explicitTail: number | undefined = waterfall.tailMass;

  if (loopControl && waterfall.passes && waterfall.passes.length > 0) {
    const passObj =
      waterfall.passes.find((p) => p.numPasses === activePass) ??
      waterfall.passes[waterfall.passes.length - 1];
    baseTopK = passObj.topK;
    entropy = passObj.entropy;
    explicitTail = passObj.tailMass;
    p1TopK = waterfall.passes[0]?.topK ?? [];
  } else {
    baseTopK = waterfall.topK ?? waterfall.passes?.[0]?.topK ?? [];
    entropy = waterfall.entropy ?? waterfall.passes?.[0]?.entropy ?? 0;
    explicitTail = waterfall.tailMass ?? waterfall.passes?.[0]?.tailMass;
  }

  if (baseTopK.length === 0) return { rows: [], entropy, keptCount: 0, tailMass: 0 };

  const rawTopSum = baseTopK.reduce((acc, o) => acc + o.prob, 0);
  const tailMass =
    explicitTail !== undefined ? Math.max(0, explicitTail) : Math.max(0, 1 - rawTopSum);

  const p1Map = new Map<number, TopKOption>();
  for (const o of p1TopK) p1Map.set(o.id, o);

  // Union of base pass and pass-1 candidates when contrastive steering is active.
  // Prefer exact full-vocab `p1Logprob` attached by the backend so out-of-top-K
  // tokens never suffer a synthetic floor cliff!
  const byId = new Map<
    number,
    { id: number; text: string; baseLp: number; p1Lp: number; p1Prob: number | null; rawProb: number }
  >();
  const p1FloorLp =
    p1TopK.length > 0 ? Math.min(...p1TopK.map((o) => o.logprob)) - 0.5 : -10;
  const baseFloorLp = Math.min(...baseTopK.map((o) => o.logprob)) - 0.5;

  for (const o of baseTopK) {
    const p1 = p1Map.get(o.id);
    const exactP1Lp =
      typeof o.p1Logprob === "number"
        ? o.p1Logprob
        : p1
          ? p1.logprob
          : Math.min(p1FloorLp, o.logprob);
    byId.set(o.id, {
      id: o.id,
      text: o.text,
      baseLp: o.logprob,
      p1Lp: exactP1Lp,
      p1Prob:
        typeof o.p1Logprob === "number"
          ? Math.exp(o.p1Logprob)
          : p1
            ? p1.prob
            : null,
      rawProb: o.prob,
    });
  }

  const useLoopSteer = loopControl && activePass >= 2 && Math.abs(loopAlpha) > 0.001 && p1TopK.length > 0;
  if (useLoopSteer) {
    for (const p1 of p1TopK) {
      if (!byId.has(p1.id)) {
        // Use exact full-vocab Pass-2 / Pass-3 logprob attached by backend when present
        // so negative Loop Strength has ZERO synthetic floor cliff!
        const exactBaseLp =
          activePass === 2
            ? p1.p2Logprob
            : activePass === 3
              ? p1.p3Logprob
              : undefined;
        const resolvedBaseLp =
          typeof exactBaseLp === "number"
            ? exactBaseLp
            : Math.min(baseFloorLp, p1.logprob);
        byId.set(p1.id, {
          id: p1.id,
          text: p1.text,
          baseLp: resolvedBaseLp,
          p1Lp: p1.logprob,
          p1Prob: p1.prob,
          rawProb: Math.exp(resolvedBaseLp),
        });
      }
    }
  }

  const temp = Math.max(0.05, temperature);
  const scored = Array.from(byId.values()).map((entry) => {
    const steeredLp = useLoopSteer
      ? entry.baseLp + loopAlpha * (entry.baseLp - entry.p1Lp)
      : entry.baseLp;
    return {
      ...entry,
      steeredLp,
      scaled: steeredLp / temp,
    };
  });

  const maxScaled = Math.max(...scored.map((s) => s.scaled));
  const exps = scored.map((s) => Math.exp(Math.max(-40, s.scaled - maxScaled)));
  const sumExp = exps.reduce((a, b) => a + b, 0) || 1;
  const maxExp = Math.max(...exps);
  const minPThresh = minP > 0 ? maxExp * minP : 0;

  // Apply Min-P pruning consistently to both top-K candidates AND the unprobed long tail.
  const keptMask = exps.map((e) => e >= minPThresh - 1e-12);
  const keptSum = exps.reduce((acc, e, i) => (keptMask[i] ? acc + e : acc), 0) || 1;

  // Estimate surviving long-tail mass under the same (temperature, minP) transform:
  // If the weakest probed token is already cut by Min-P, the entire long tail is cut too (0%).
  const minProbedExp = Math.min(...exps);
  const minProbedRatio = Math.max(1e-4, Math.exp(Math.min(...scored.map((s) => s.steeredLp)) - Math.max(...scored.map((s) => s.steeredLp))));
  let tailWeight = 0;
  if (tailMass > 1e-4 && (minP <= 0 || minProbedExp >= minPThresh - 1e-12)) {
    const baseTailRatio = tailMass / Math.max(1e-4, 1 - tailMass);
    const tempScale = Math.pow(minProbedRatio, 1 / temp - 1);
    tailWeight = Math.min(sumExp * 9, baseTailRatio * sumExp * Math.min(12, tempScale));
  }

  // Single unified denominator so displayed rows + "Other words" ALWAYS sum to exact 100.0%!
  const totalDenom = keptSum + tailWeight || 1;
  const effectiveTail = tailWeight / totalDenom;

  const allRows: LiveSpectrumRow[] = scored
    .map((s, i) => ({
      id: s.id,
      text: s.text,
      rawProb: s.rawProb,
      steeredProb: keptMask[i] ? exps[i] / totalDenom : exps[i] / (sumExp + tailWeight),
      p1Prob: s.p1Prob,
      pruned: !keptMask[i],
    }))
    .sort((a, b) => {
      if (a.pruned !== b.pruned) return a.pruned ? 1 : -1;
      return b.steeredProb - a.steeredProb;
    });

  const shownRows = allRows.slice(0, 8);
  const hiddenKeptMass = allRows
    .slice(8)
    .reduce((acc, r) => (r.pruned ? acc : acc + r.steeredProb), 0);
  const otherMass = Math.max(0, effectiveTail + hiddenKeptMass);

  // Compute live entropy of kept distribution (including surviving tail contribution)
  let liveEntropy = 0;
  let keptCount = 0;
  for (const r of allRows) {
    if (!r.pruned && r.steeredProb > 1e-9) {
      keptCount++;
      liveEntropy -= r.steeredProb * Math.log2(r.steeredProb);
    }
  }
  if (effectiveTail > 1e-4) {
    // Lower-bound entropy contribution from the unprobed tail
    liveEntropy -= effectiveTail * Math.log2(Math.max(1e-6, effectiveTail / 32));
  }

  return { rows: shownRows, entropy: liveEntropy || entropy, keptCount, tailMass: otherMass };
}

export const ScopeView: React.FC<ScopeViewProps> = ({
  promptText,
  sampler,
  modelReady,
  loopControl = true,
  fixtureCone,
  fixtureWaterfall,
  onSamplerChange,
  onAdoptTextBranch,
  onForkFromTokenId,
}) => {
  const [cone, setCone] = useState<ConeResponse | null>(fixtureCone ?? null);
  const [coneLoading, setConeLoading] = useState(false);
  const [coneDepth, setConeDepth] = useState(3);

  const [waterfall, setWaterfall] = useState<ProbeResponse | null>(fixtureWaterfall ?? null);
  const [wfLoading, setWfLoading] = useState(false);
  const [inspectPass, setInspectPass] = useState<number>(3);
  const [mobileTab, setMobileTab] = useState<"eq" | "forks" | "compare">("eq");

  const [raceLanes, setRaceLanes] = useState<RaceLane[]>(INITIAL_LANES);
  const [racing, setRacing] = useState(false);
  const [raceAbort, setRaceAbort] = useState<AbortController | null>(null);
  const diagSeqRef = useRef(0);
  const coneSeqRef = useRef(0);
  const probeAbortRef = useRef<AbortController | null>(null);
  const coneAbortRef = useRef<AbortController | null>(null);
  const isLongPrompt = promptText.length >= 10000;

  const loadProbe = async (forceFullLoopLens = false) => {
    if (fixtureWaterfall) {
      setWaterfall(fixtureWaterfall);
      return;
    }
    if (!modelReady) return;
    probeAbortRef.current?.abort();
    const ctrl = new AbortController();
    probeAbortRef.current = ctrl;
    const seq = ++diagSeqRef.current;
    setWfLoading(true);
    const wantLoopLens = loopControl && (!isLongPrompt || forceFullLoopLens);
    try {
      const wf = await probeNextTokens({
        prompt: promptText,
        topK: 32,
        loopLens: wantLoopLens,
        numPasses: loopControl ? inspectPass : sampler.numPasses,
        prependBos: sampler.prependBos,
        signal: ctrl.signal,
      });
      if (seq === diagSeqRef.current) setWaterfall(wf);
    } catch {
      // aborted or handled in empty state
    } finally {
      if (seq === diagSeqRef.current) setWfLoading(false);
    }
  };

  const loadCone = async () => {
    if (fixtureCone) {
      setCone(fixtureCone);
      return;
    }
    if (!modelReady) return;
    coneAbortRef.current?.abort();
    const ctrl = new AbortController();
    coneAbortRef.current = ctrl;
    const seq = ++coneSeqRef.current;
    setConeLoading(true);
    try {
      const c = await fetchCone({
        prompt: promptText,
        depth: coneDepth,
        maxChildren: 3,
        topP: 0.85,
        numPasses: loopControl ? inspectPass : sampler.numPasses,
        prependBos: sampler.prependBos,
        signal: ctrl.signal,
      });
      if (seq === coneSeqRef.current) setCone(c);
    } catch {
      // aborted or handled in empty state
    } finally {
      if (seq === coneSeqRef.current) setConeLoading(false);
    }
  };

  const loadDiagnostics = async () => {
    await Promise.all([loadProbe(false), loadCone()]);
  };

  useEffect(() => {
    loadProbe(false);
    return () => {
      probeAbortRef.current?.abort();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [promptText, modelReady, loopControl, sampler.prependBos, fixtureWaterfall]);

  useEffect(() => {
    loadCone();
    return () => {
      coneAbortRef.current?.abort();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [promptText, coneDepth, inspectPass, sampler.numPasses, modelReady, loopControl, sampler.prependBos, fixtureCone]);

  const liveSpectrum = useMemo(
    () =>
      computeLiveSpectrum(
        waterfall,
        inspectPass,
        loopControl,
        sampler.temperature,
        sampler.minP,
        sampler.loopAlpha
      ),
    [waterfall, inspectPass, loopControl, sampler.temperature, sampler.minP, sampler.loopAlpha]
  );

  const collapsedForks = useMemo(
    () => (Array.isArray(cone?.children) ? cone.children.map(collapseForkNode) : []),
    [cone]
  );

  const runLoopRace = async () => {
    if (!modelReady || racing) return;
    const ctrl = new AbortController();
    setRaceAbort(ctrl);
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
        },
        { mode: "loop_race", overrideN: 4, signal: ctrl.signal }
      );
    } catch {
      // aborted
    } finally {
      setRacing(false);
      setRaceAbort(null);
    }
  };

  const renderCollapsedBranch = (node: CollapsedForkNode, depthIdx: number): React.ReactNode => {
    const pct = node.prob * 100;
    const cumPct = node.cumProb * 100;
    return (
      <div key={`${depthIdx}-${node.tokenId}-${node.text}`} className="cone-branch">
        <button
          className="cone-chip"
          onClick={() => onForkFromTokenId(node.tokenId, node.text)}
          title={`Odds ${pct.toFixed(1)}% · path odds ${cumPct.toFixed(1)}% — click to branch`}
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
            {node.children.map((child) => renderCollapsedBranch(child, depthIdx + 1))}
          </div>
        )}
      </div>
    );
  };

  const cue = effectiveChoicesCue(liveSpectrum.entropy);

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

      {/* Mobile segmented tabs so Inspect feels crisp instead of an endless scroll stack */}
      <div className="scope-mobile-tabs">
        <button
          className={`scope-mob-tab ${mobileTab === "eq" ? "active" : ""}`}
          onClick={() => setMobileTab("eq")}
        >
          Next Word
        </button>
        <button
          className={`scope-mob-tab ${mobileTab === "forks" ? "active" : ""}`}
          onClick={() => setMobileTab("forks")}
        >
          Paths Ahead
        </button>
        {loopControl && (
          <button
            className={`scope-mob-tab ${mobileTab === "compare" ? "active" : ""}`}
            onClick={() => setMobileTab("compare")}
          >
            Compare 1–4×
          </button>
        )}
      </div>

      <div className="scope-grid">
        {/* Panel 1: Live 60fps Next-Word Spectrum + Interactive Dials (Audio EQ + Chess Depth) */}
        <section className={`scope-card ${mobileTab !== "eq" ? "scope-mob-hide" : ""}`}>
          <div className="scope-card-head">
            <div className="scope-card-title">
              <Sliders size={14} />
              <span>Next Word</span>
              {liveSpectrum.rows.length > 0 && (
                <span
                  className={`scope-cue is-${cue.tone}`}
                  title={`Entropy ${liveSpectrum.entropy.toFixed(1)} bits`}
                >
                  {cue.label}
                </span>
              )}
            </div>
            <div className="scope-card-controls">
              {loopControl && waterfall?.passes && waterfall.passes.length > 1 ? (
                <div className="loop-pills" title="Inspect thinking depth (Pass 1 → Pass 3)">
                  {waterfall.passes.map((p) => (
                    <button
                      key={p.numPasses}
                      className={`loop-pill ${inspectPass === p.numPasses ? "active" : ""}`}
                      onClick={() => setInspectPass(p.numPasses)}
                    >
                      {p.numPasses}×
                    </button>
                  ))}
                </div>
              ) : loopControl && isLongPrompt && waterfall && !wfLoading ? (
                <button
                  className="btn-ghost btn-xs"
                  onClick={() => loadProbe(true)}
                  title="Also run 1× and 2× passes to compare loop depth and enable live Loop Strength EQ"
                >
                  Compare 1–3×
                </button>
              ) : liveSpectrum.rows.length > 0 ? (
                <span className="scope-meta">
                  {liveSpectrum.keptCount} active
                </span>
              ) : null}
            </div>
          </div>

          {wfLoading && !waterfall ? (
            <div className="scope-placeholder">Sampling next-word odds…</div>
          ) : liveSpectrum.rows.length > 0 ? (
            <div className="eq-list">
              {liveSpectrum.rows.map((row) => {
                const pct = row.steeredProb * 100;
                const delta =
                  loopControl && inspectPass >= 2 && row.p1Prob !== null
                    ? (row.steeredProb - row.p1Prob) * 100
                    : null;
                return (
                  <button
                    key={row.id}
                    className={`eq-row ${row.pruned ? "is-pruned" : ""}`}
                    onClick={() => onForkFromTokenId(row.id, row.text)}
                    title={
                      row.pruned
                        ? "Filtered out by current Min-P — click anyway to branch from this word"
                        : "Click to branch from this word"
                    }
                  >
                    <div
                      className="eq-bar"
                      style={{
                        width: `${Math.min(100, Math.max(2, pct))}%`,
                        backgroundColor: row.pruned
                          ? "var(--surface-tint)"
                          : `color-mix(in srgb, ${probAccentColor(row.steeredProb)} 22%, transparent)`,
                      }}
                    />
                    <code className="wf-glyph">{formatTokenVisible(row.text)}</code>
                    <span className="wf-pct">
                      {row.pruned ? (
                        <span className="eq-pruned-tag">cut</span>
                      ) : (
                        <>
                          {pct >= 1 ? `${pct.toFixed(1)}%` : `${pct.toFixed(2)}%`}
                          {delta !== null && Math.abs(delta) >= 1.5 && (
                            <span className={delta > 0 ? "delta-up" : "delta-down"}>
                              {delta > 0 ? "↑" : "↓"}
                            </span>
                          )}
                        </>
                      )}
                    </span>
                  </button>
                );
              })}
              {liveSpectrum.tailMass > 0.005 && (
                <div
                  className="eq-tail-note"
                  title="Remaining effective probability mass across all other surviving words (rows + other = 100%)"
                >
                  <span>Other surviving words</span>
                  <span>{(liveSpectrum.tailMass * 100).toFixed(1)}%</span>
                </div>
              )}
            </div>
          ) : (
            <div className="scope-placeholder">No next-word odds yet.</div>
          )}

          {/* Live 60fps Interactive Dials — turn any dial and watch the spectrum respond immediately */}
          <div className="eq-controls">
            <div className="eq-dial">
              <div className="eq-dial-head">
                <span>Temperature</span>
                <span className="steer-val">{sampler.temperature.toFixed(2)}</span>
              </div>
              <input
                type="range"
                data-dial="temperature"
                min={0.05}
                max={1.8}
                step={0.05}
                value={sampler.temperature}
                onChange={(e) =>
                  onSamplerChange({ ...sampler, temperature: Number(e.target.value) })
                }
              />
            </div>

            <div className="eq-dial">
              <div className="eq-dial-head">
                <span>Min-P cutoff</span>
                <span className="steer-val">{sampler.minP.toFixed(2)}</span>
              </div>
              <input
                type="range"
                data-dial="minP"
                min={0}
                max={0.35}
                step={0.01}
                value={sampler.minP}
                onChange={(e) =>
                  onSamplerChange({ ...sampler, minP: Number(e.target.value) })
                }
              />
            </div>

            {loopControl && (
              <div className="eq-dial wide">
                <div className="eq-dial-head">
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
                  data-dial="loopAlpha"
                  min={-1.0}
                  max={1.4}
                  step={0.1}
                  value={sampler.loopAlpha}
                  onChange={(e) => {
                    const nextAlpha = Number(e.target.value);
                    onSamplerChange({ ...sampler, loopAlpha: nextAlpha });
                    if (Math.abs(nextAlpha) > 0.01 && isLongPrompt && !waterfall?.passes && !wfLoading) {
                      loadProbe(true);
                    }
                  }}
                />
              </div>
            )}
          </div>
        </section>

        {/* Panel 2: Smart Fork Tree (Principal Variations — skips deterministic filler) */}
        <section className={`scope-card ${mobileTab !== "forks" ? "scope-mob-hide" : ""}`}>
          <div className="scope-card-head">
            <div className="scope-card-title">
              <GitBranch size={14} />
              <span>Paths Ahead</span>
            </div>
            <div className="scope-card-controls">
              <span className="scope-meta" title="Entropy at cursor">
                {cone ? `${cone.entropy.toFixed(1)}b` : ""}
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
              <div className="scope-placeholder">Mapping likely paths…</div>
            ) : collapsedForks.length > 0 ? (
              <div className="cone-root-list">
                {collapsedForks.map((c) => renderCollapsedBranch(c, 0))}
              </div>
            ) : (
              <div className="scope-placeholder">No paths yet.</div>
            )}
          </div>
        </section>
      </div>

      {/* Panel 3: Compare Loop Passes side-by-side (only on loop-capable backends) */}
      {loopControl && (
        <section className={`scope-card race-card ${mobileTab !== "compare" ? "scope-mob-hide" : ""}`}>
          <div className="scope-card-head">
            <div className="scope-card-title">
              <Layers size={14} />
              <span>Compare Passes (1×–4×)</span>
            </div>
            {racing ? (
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
        </section>
      )}
    </div>
  );
};
