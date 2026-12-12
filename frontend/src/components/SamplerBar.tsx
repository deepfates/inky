import React, { useEffect, useState } from "react";
import { ChevronDown, ChevronUp, GitBranch, Sliders, Square } from "lucide-react";
import type { SamplerConfig } from "../types";
import { modKey } from "../utils/platform";

interface SamplerBarProps {
  sampler: SamplerConfig;
  isGenerating: boolean;
  modelReady?: boolean;
  loopPassControl?: boolean;
  defaultNumPasses?: number;
  onChange: (next: SamplerConfig) => void;
  onSprout: () => void;
  onStop: () => void;
}

const PRESETS: { name: string; patch: Partial<SamplerConfig> }[] = [
  {
    name: "Balanced",
    patch: { n: 4, maxTokens: 72, temperature: 0.85, minP: 0.03, topP: 0.95, topK: 0, repetitionPenalty: 1.0, numPasses: 3, loopAlpha: 0 },
  },
  {
    name: "Exploratory",
    patch: { n: 4, maxTokens: 96, temperature: 1.15, minP: 0.02, topP: 0.98, topK: 0, repetitionPenalty: 1.04, numPasses: 3, loopAlpha: 0 },
  },
  {
    name: "Focused",
    patch: { n: 3, maxTokens: 96, temperature: 0.55, minP: 0.05, topP: 0.9, topK: 0, repetitionPenalty: 1.0, numPasses: 3, loopAlpha: 0 },
  },
  {
    name: "Stronger Loops",
    patch: { n: 4, maxTokens: 72, temperature: 0.85, minP: 0.03, topP: 0.95, numPasses: 3, loopAlpha: 0.6 },
  },
];

export const SamplerBar: React.FC<SamplerBarProps> = ({
  sampler,
  isGenerating,
  modelReady = true,
  loopPassControl = true,
  defaultNumPasses = 3,
  onChange,
  onSprout,
  onStop,
}) => {
  const [expanded, setExpanded] = useState(false);

  const set = <K extends keyof SamplerConfig>(key: K, val: SamplerConfig[K]) => {
    onChange({ ...sampler, [key]: val });
  };

  useEffect(() => {
    if (!loopPassControl && (sampler.loopAlpha !== 0 || sampler.numPasses !== defaultNumPasses)) {
      onChange({ ...sampler, loopAlpha: 0, numPasses: defaultNumPasses });
    }
  }, [defaultNumPasses, loopPassControl, onChange, sampler]);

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
          <span>{sampler.n}×{sampler.maxTokens}</span>
          <span>·</span>
          <span>T {sampler.temperature.toFixed(2)}</span>
          <span>·</span>
          <span>{loopPassControl ? `${sampler.numPasses}×` : `${defaultNumPasses}× fixed`}</span>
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

        <div className="sampler-field sampler-desktop-only">
          <label title="Number of loop passes through the model's middle layers">Passes</label>
          {loopPassControl ? (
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
          ) : (
            <span className="sampler-val">{defaultNumPasses}× fixed</span>
          )}
        </div>

        {loopPassControl && sampler.loopAlpha !== 0 && (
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
              <label>Passes</label>
              {loopPassControl ? (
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
              ) : (
                <span className="sampler-val">{defaultNumPasses}× fixed</span>
              )}
            </div>
          </div>

          <div className="sampler-presets">
            <span className="presets-label">Presets:</span>
            {PRESETS.map((p) => (
              <button
                key={p.name}
                className="preset-chip"
                disabled={!loopPassControl && p.patch.loopAlpha !== undefined && p.patch.loopAlpha !== 0}
                onClick={() =>
                  onChange({
                    ...sampler,
                    ...p.patch,
                    ...(!loopPassControl ? { loopAlpha: 0, numPasses: defaultNumPasses } : {}),
                  })
                }
              >
                {p.name}
              </button>
            ))}
          </div>

          <div className="sampler-adv-grid">
            <div className="sampler-field">
              <label>Min-P</label>
              <input
                type="number"
                min={0}
                max={0.5}
                step={0.01}
                value={sampler.minP}
                onChange={(e) => set("minP", Number(e.target.value))}
              />
            </div>

            <div className="sampler-field">
              <label>Top-P</label>
              <input
                type="number"
                min={0.05}
                max={1}
                step={0.05}
                value={sampler.topP}
                onChange={(e) => set("topP", Number(e.target.value))}
              />
            </div>

            <div className="sampler-field">
              <label>Top-K</label>
              <input
                type="number"
                min={0}
                max={500}
                step={10}
                value={sampler.topK}
                onChange={(e) => set("topK", Number(e.target.value))}
              />
            </div>

            <div className="sampler-field">
              <label>Repetition</label>
              <input
                type="number"
                min={1.0}
                max={1.5}
                step={0.02}
                value={sampler.repetitionPenalty}
                onChange={(e) => set("repetitionPenalty", Number(e.target.value))}
              />
            </div>

            {loopPassControl && (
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

            <label className="bos-toggle">
              <input
                type="checkbox"
                checked={sampler.prependBos}
                onChange={(e) => set("prependBos", e.target.checked)}
              />
              <span>Begin-of-text token</span>
            </label>
          </div>
        </div>
      )}
    </div>
  );
};
