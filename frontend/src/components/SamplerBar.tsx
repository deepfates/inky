import React, { useState } from "react";
import { ChevronDown, ChevronUp, GitBranch, Sliders, Square } from "lucide-react";
import type { SamplerConfig, StopMode } from "../types";
import { modKey } from "../utils/platform";

const STOP_MODES: { id: StopMode; label: string; title: string }[] = [
  { id: "natural", label: "Natural", title: "Finish cleanly at a paragraph or sentence break near your length scale" },
  { id: "fork", label: "Fork", title: "Pause right before an uncertain crossroads so you can choose what happens next" },
  { id: "exact", label: "Exact", title: "Stop strictly at the token count" },
];

interface SamplerBarProps {
  sampler: SamplerConfig;
  isGenerating: boolean;
  modelReady?: boolean;
  loopControl?: boolean;
  onChange: (next: SamplerConfig) => void;
  onSprout: () => void;
  onStop: () => void;
}

const PRESETS: { name: string; title: string; loopOnly?: boolean; patch: Partial<SamplerConfig> }[] = [
  {
    name: "Pure (1.0)",
    title: "Exact base-model distribution (T=1.0, Min-P=0)",
    patch: { temperature: 1.0, minP: 0.0, topP: 1.0, topK: 0, repetitionPenalty: 1.0, loopAlpha: 0 },
  },
  {
    name: "Balanced",
    title: "Calibrated base distribution with light tail floor (T=1.0, Min-P=0.02)",
    patch: { temperature: 1.0, minP: 0.02, topP: 1.0, topK: 0, repetitionPenalty: 1.0, loopAlpha: 0 },
  },
  {
    name: "Focused",
    title: "Tighter trajectories around high-probability paths (T=0.85, Min-P=0.05)",
    patch: { temperature: 0.85, minP: 0.05, topP: 1.0, topK: 0, repetitionPenalty: 1.0, loopAlpha: 0 },
  },
  {
    name: "Deep Loop",
    title: "Amplified 3× looped reasoning passes (T=1.0, Strength +0.5)",
    loopOnly: true,
    patch: { temperature: 1.0, minP: 0.02, topP: 1.0, topK: 0, repetitionPenalty: 1.0, numPasses: 3, loopAlpha: 0.5 },
  },
];

export const SamplerBar: React.FC<SamplerBarProps> = ({
  sampler,
  isGenerating,
  modelReady = true,
  loopControl = true,
  onChange,
  onSprout,
  onStop,
}) => {
  const [expanded, setExpanded] = useState(false);

  const set = <K extends keyof SamplerConfig>(key: K, val: SamplerConfig[K]) => {
    onChange({ ...sampler, [key]: val });
  };

  const visiblePresets = loopControl ? PRESETS : PRESETS.filter((p) => !p.loopOnly);

  return (
    <div className="sampler-bar">
      <div className="sampler-compact">
        {isGenerating ? (
          <button className="btn-danger btn-sm" onClick={onStop}>
            <Square size={12} /> Stop <kbd>Esc</kbd>
          </button>
        ) : (
          <button
            className="btn-primary btn-sm"
            disabled={!modelReady}
            onClick={onSprout}
            title={modelReady ? `Generate parallel branches (${modKey("↵")})` : "Waiting for model to finish loading…"}
          >
            <GitBranch size={13} /> {modelReady ? "Branch" : "Loading…"} {modelReady && <kbd>{modKey("↵")}</kbd>}
          </button>
        )}

        <div className="transport-sep sampler-desktop-only" />

        <div className="sampler-mobile-summary">
          <span>{sampler.n}×{sampler.stopMode === "natural" ? "Nat" : sampler.stopMode === "fork" ? "Fork" : sampler.maxTokens}</span>
          <span>·</span>
          <span>T {sampler.temperature.toFixed(2)}</span>
          {loopControl && (
            <>
              <span>·</span>
              <span>{sampler.numPasses}×</span>
            </>
          )}
        </div>

        <div className="sampler-field sampler-desktop-only">
          <label>Branches</label>
          <input
            type="range"
            min={1}
            max={8}
            step={1}
            value={sampler.n}
            onChange={(e) => set("n", Number(e.target.value))}
          />
          <span className="sampler-val">{sampler.n}</span>
        </div>

        <div className="sampler-field sampler-desktop-only">
          <label>Length</label>
          <input
            type="range"
            min={16}
            max={320}
            step={8}
            value={sampler.maxTokens}
            onChange={(e) => set("maxTokens", Number(e.target.value))}
          />
          <span className="sampler-val">{sampler.maxTokens}</span>
        </div>

        <div className="sampler-field sampler-desktop-only">
          <label title="How each branch decides where to pause">Stop</label>
          <div className="loop-pills">
            {STOP_MODES.map((m) => (
              <button
                key={m.id}
                className={`loop-pill ${sampler.stopMode === m.id ? "active" : ""}`}
                onClick={() => set("stopMode", m.id)}
                title={m.title}
              >
                {m.label}
              </button>
            ))}
          </div>
        </div>

        <div className="sampler-field sampler-desktop-only">
          <label>Temperature</label>
          <input
            type="range"
            min={0}
            max={1.8}
            step={0.05}
            value={sampler.temperature}
            onChange={(e) => set("temperature", Number(e.target.value))}
          />
          <span className="sampler-val">{sampler.temperature.toFixed(2)}</span>
        </div>

        {loopControl && (
          <div className="sampler-field sampler-desktop-only">
            <label title="Loop passes through the middle layers before the remaining layers run (default = 3). Each setting re-runs the model at that recurrence depth.">Passes</label>
            <div className="loop-pills">
              {[1, 2, 3, 4].map((p) => (
                <button
                  key={p}
                  className={`loop-pill ${sampler.numPasses === p ? "active" : ""}`}
                  onClick={() => set("numPasses", p)}
                >
                  {p}×
                </button>
              ))}
            </div>
          </div>
        )}

        {loopControl && sampler.loopAlpha !== 0 && (
          <span className="alpha-pill" title="Loop strength adjustment active">
            Strength {sampler.loopAlpha > 0 ? `+${sampler.loopAlpha.toFixed(1)}` : sampler.loopAlpha.toFixed(1)}
          </span>
        )}

        <button
          className="btn-ghost btn-xs sampler-more-btn"
          onClick={() => setExpanded((v) => !v)}
        >
          <Sliders size={13} />
          <span>Settings</span>
          {expanded ? <ChevronDown size={13} /> : <ChevronUp size={13} />}
        </button>
      </div>

      {expanded && (
        <div className="sampler-advanced">
          <div className="sampler-mobile-sliders">
            <div className="sampler-field">
              <label>Branches</label>
              <input
                type="range"
                min={1}
                max={8}
                step={1}
                value={sampler.n}
                onChange={(e) => set("n", Number(e.target.value))}
              />
              <span className="sampler-val">{sampler.n}</span>
            </div>
            <div className="sampler-field">
              <label>Length</label>
              <input
                type="range"
                min={16}
                max={320}
                step={8}
                value={sampler.maxTokens}
                onChange={(e) => set("maxTokens", Number(e.target.value))}
              />
              <span className="sampler-val">{sampler.maxTokens}</span>
            </div>
            <div className="sampler-field">
              <label>Temp</label>
              <input
                type="range"
                min={0}
                max={1.8}
                step={0.05}
                value={sampler.temperature}
                onChange={(e) => set("temperature", Number(e.target.value))}
              />
              <span className="sampler-val">{sampler.temperature.toFixed(2)}</span>
            </div>
            <div className="sampler-field">
              <label>Stop</label>
              <div className="loop-pills">
                {STOP_MODES.map((m) => (
                  <button
                    key={m.id}
                    className={`loop-pill ${sampler.stopMode === m.id ? "active" : ""}`}
                    onClick={() => set("stopMode", m.id)}
                    title={m.title}
                  >
                    {m.label}
                  </button>
                ))}
              </div>
            </div>
            {loopControl && (
              <div className="sampler-field">
                <label>Passes</label>
                <div className="loop-pills">
                  {[1, 2, 3, 4].map((p) => (
                    <button
                      key={p}
                      className={`loop-pill ${sampler.numPasses === p ? "active" : ""}`}
                      onClick={() => set("numPasses", p)}
                    >
                      {p}×
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>

          <div className="sampler-presets">
            <span className="presets-label">Presets:</span>
            {visiblePresets.map((p) => (
              <button
                key={p.name}
                className="preset-chip"
                title={p.title}
                onClick={() => onChange({ ...sampler, ...p.patch })}
              >
                {p.name}
              </button>
            ))}
          </div>

          <div className="sampler-adv-grid">
            <div className="sampler-field">
              <label title="Drop tokens below this fraction of the top token's probability (0 = pure ancestral sampling)">
                Min-P
              </label>
              <input
                type="number"
                min={0}
                max={0.5}
                step={0.01}
                value={sampler.minP}
                onChange={(e) => set("minP", Number(e.target.value))}
              />
            </div>

            {loopControl && (
              <div className="sampler-field">
                <label title="Amplify or soften the effect of looping">Loop Strength</label>
                <input
                  type="number"
                  min={-1.0}
                  max={1.5}
                  step={0.1}
                  value={sampler.loopAlpha}
                  onChange={(e) => set("loopAlpha", Number(e.target.value))}
                />
              </div>
            )}

            <div className="sampler-field">
              <label>Seed</label>
              <input
                type="number"
                placeholder="random"
                value={sampler.seed ?? ""}
                onChange={(e) =>
                  set("seed", e.target.value === "" ? null : Number(e.target.value))
                }
              />
            </div>

            <div className="sampler-field wide">
              <label>Stop text</label>
              <input
                type="text"
                placeholder="e.g. \n\n---, END"
                value={sampler.stopStrings.join(", ")}
                onChange={(e) =>
                  set(
                    "stopStrings",
                    e.target.value
                      .split(",")
                      .map((s) => s.trim().replace(/\\n/g, "\n"))
                      .filter(Boolean)
                  )
                }
              />
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
