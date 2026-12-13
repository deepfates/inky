import React, { useEffect, useMemo, useState } from "react";
import {
  Activity,
  Command,
  Compass,
  FolderOpen,
  Layers,
  Map as MapIcon,
  PanelLeft,
  PanelRight,
  Search,
} from "lucide-react";
import { HorizonRail } from "../components/HorizonRail";
import { LoomColumn } from "../components/LoomColumn";
import { SamplerBar } from "../components/SamplerBar";
import { ScopeView } from "../components/ScopeView";
import { TokenHeatmapText } from "../components/TokenHeatmapText";
import { VerticalMap } from "../components/VerticalMap";
import {
  DEFAULT_SAMPLER,
  THEMES,
  type LensMode,
  type SamplerConfig,
  type ThemeId,
} from "../types";
import { getLineage } from "../utils/tree";
import {
  FIXTURE_CONE,
  FIXTURE_EMPTY_TREE,
  FIXTURE_HORIZON_LOOPED,
  FIXTURE_HORIZON_STANDARD,
  FIXTURE_TREE,
  FIXTURE_WATERFALL_LOOPED,
  FIXTURE_WATERFALL_STANDARD,
} from "./fixtures";
import "./gallery.css";

type GalleryMode = "matrix" | "stage";
type MatrixSlice =
  | "write"
  | "phone"
  | "lookahead"
  | "sampler"
  | "inspect"
  | "tokens"
  | "banners"
  | "map";
type StageScenario =
  | "write"
  | "streaming"
  | "lookahead"
  | "empty"
  | "inspect"
  | "map"
  | "loading"
  | "error";
type ViewportPreset = "desktop" | "tablet" | "phone";

const SLICES: { id: MatrixSlice; label: string }[] = [
  { id: "write", label: "Write + Branches" },
  { id: "phone", label: "Phone 390px" },
  { id: "lookahead", label: "Lookahead" },
  { id: "sampler", label: "Transport Bar" },
  { id: "inspect", label: "Inspect" },
  { id: "tokens", label: "Highlights & Popover" },
  { id: "banners", label: "Banners & Chrome" },
  { id: "map", label: "Vertical Map" },
];

const noop = () => {};

function readParam<T extends string>(key: string, allowed: readonly T[], fallback: T): T {
  const v = new URLSearchParams(window.location.search).get(key) as T | null;
  return v && allowed.includes(v) ? v : fallback;
}

export default function GalleryApp() {
  const isStageOnly = new URLSearchParams(window.location.search).has("stageOnly");
  const [galleryMode, setGalleryMode] = useState<GalleryMode>(() =>
    readParam("mode", ["matrix", "stage"] as const, "matrix")
  );
  const [slice, setSlice] = useState<MatrixSlice>(() =>
    readParam(
      "slice",
      ["write", "phone", "lookahead", "sampler", "inspect", "tokens", "banners", "map"] as const,
      "write"
    )
  );
  const [capsProfile, setCapsProfile] = useState<"mlx" | "http">(() =>
    readParam("caps", ["mlx", "http"] as const, "mlx")
  );
  const [lens, setLens] = useState<LensMode>(() =>
    readParam("lens", ["clean", "surprise", "loop"] as const, "surprise")
  );
  const [stageTheme, setStageTheme] = useState<ThemeId>(() =>
    readParam(
      "theme",
      ["braun", "paper", "hypercard", "blueprint", "phosphor", "nerv"] as const,
      "braun"
    )
  );
  const [viewport, setViewport] = useState<ViewportPreset>(() =>
    readParam("vp", ["desktop", "tablet", "phone"] as const, "desktop")
  );
  const [scenario, setScenario] = useState<StageScenario>(() =>
    readParam(
      "scenario",
      ["write", "streaming", "lookahead", "empty", "inspect", "map", "loading", "error"] as const,
      "write"
    )
  );
  const [sampler, setSampler] = useState<SamplerConfig>(DEFAULT_SAMPLER);

  const loopControl = capsProfile === "mlx";
  const effectiveLens: LensMode = !loopControl && lens === "loop" ? "surprise" : lens;

  useEffect(() => {
    if (isStageOnly) {
      document.documentElement.dataset.theme = stageTheme;
      return;
    }
    document.documentElement.classList.add("gallery-mode");
    document.body.classList.add("gallery-mode");
    document.title = "Inky — State & Theme Gallery";
    return () => {
      document.documentElement.classList.remove("gallery-mode");
      document.body.classList.remove("gallery-mode");
    };
  }, [isStageOnly, stageTheme]);

  const lineage = useMemo(() => getLineage(FIXTURE_TREE, FIXTURE_TREE.activeNodeId), []);
  const activePathIds = useMemo(() => new Set(lineage.map((n) => n.id)), [lineage]);
  const emptyLineage = useMemo(
    () => getLineage(FIXTURE_EMPTY_TREE, FIXTURE_EMPTY_TREE.activeNodeId),
    []
  );
  const horizonFixture = loopControl ? FIXTURE_HORIZON_LOOPED : FIXTURE_HORIZON_STANDARD;
  const waterfallFixture = loopControl ? FIXTURE_WATERFALL_LOOPED : FIXTURE_WATERFALL_STANDARD;
  const streamingSet = useMemo(() => new Set(["n_t2_3"]), []);
  const emptySet = useMemo(() => new Set<string>(), []);

  const renderMatrixTileBody = (themeId: ThemeId) => {
    const activeNode = FIXTURE_TREE.nodes[FIXTURE_TREE.activeNodeId];

    if (slice === "phone") {
      const phoneSrc = `/?gallery=1&stageOnly=1&mode=stage&theme=${themeId}&vp=phone&caps=${capsProfile}&lens=${effectiveLens}&scenario=write`;
      return (
        <div
          style={{
            display: "flex",
            justifyContent: "center",
            padding: 14,
            background: "#12141a",
          }}
        >
          <iframe
            key={phoneSrc}
            title={`Inky ${themeId} phone`}
            src={phoneSrc}
            style={{
              width: 390,
              height: 680,
              border: "1px solid rgba(255,255,255,0.16)",
              borderRadius: 12,
              display: "block",
            }}
          />
        </div>
      );
    }

    if (slice === "write") {
      return (
        <div className="gallery-theme-scope h-tall" data-theme={themeId}>
          <LoomColumn
            tree={FIXTURE_TREE}
            lineage={lineage}
            lens={effectiveLens}
            loopControl={loopControl}
            defaultNumPasses={loopControl ? 3 : 1}
            loopDiffLoading={false}
            serifFont={true}
            isGenerating={false}
            streamingNodeIds={streamingSet}
            hoveredHorizon={null}
            nextDownTargetId="n_t2_1"
            syncedHoverId={null}
            onHoverNode={noop}
            lastGenStats={{
              parentId: "n_t1_a",
              childIds: ["n_t2_1", "n_t2_2", "n_t2_3", "n_t2_4"],
              tokensPerSec: 78.4,
            }}
            onSelectNode={noop}
            onUpdateNodeText={noop}
            onAppendHumanText={noop}
            onSprout={noop}
            onForkAtToken={noop}
            onToggleBookmark={noop}
            onAnalyzeLoopDiff={noop}
            onPruneEmptyChildren={noop}
          />
        </div>
      );
    }

    if (slice === "lookahead") {
      return (
        <div className="gallery-theme-scope h-med" data-theme={themeId} style={{ flexDirection: "row" }}>
          <div style={{ flex: 1, minWidth: 0, display: "flex", flexDirection: "column" }}>
            <LoomColumn
              tree={FIXTURE_EMPTY_TREE}
              lineage={emptyLineage}
              lens="clean"
              loopControl={loopControl}
              defaultNumPasses={loopControl ? 3 : 1}
              loopDiffLoading={false}
              serifFont={true}
              isGenerating={false}
              streamingNodeIds={emptySet}
              hoveredHorizon={horizonFixture.items[0]}
              nextDownTargetId={null}
              syncedHoverId={null}
              onHoverNode={noop}
              lastGenStats={null}
              onSelectNode={noop}
              onUpdateNodeText={noop}
              onAppendHumanText={noop}
              onSprout={noop}
              onForkAtToken={noop}
              onToggleBookmark={noop}
              onAnalyzeLoopDiff={noop}
              onPruneEmptyChildren={noop}
            />
          </div>
          <HorizonRail
            horizon={horizonFixture}
            loading={false}
            isGenerating={false}
            numPasses={loopControl ? 3 : 1}
            loopControl={loopControl}
            panelWidth={260}
            onRefresh={noop}
            onHoverHorizon={noop}
            onAdoptHorizon={noop}
            onClose={noop}
          />
        </div>
      );
    }

    if (slice === "sampler") {
      return (
        <div className="gallery-theme-scope h-auto" data-theme={themeId}>
          <div className="gallery-stack">
            <div>
              <div className="gallery-sub-label">
                Idle — {loopControl ? "MLX Looped (3× + Strength)" : "HTTP Standard (no loops)"}
              </div>
              <SamplerBar
                sampler={{ ...sampler, loopAlpha: loopControl ? 0.5 : 0 }}
                isGenerating={false}
                modelReady={true}
                loopControl={loopControl}
                onChange={setSampler}
                onSprout={noop}
                onStop={noop}
              />
            </div>
            <div>
              <div className="gallery-sub-label">Generating (Stop button)</div>
              <SamplerBar
                sampler={sampler}
                isGenerating={true}
                modelReady={true}
                loopControl={loopControl}
                onChange={setSampler}
                onSprout={noop}
                onStop={noop}
              />
            </div>
            <div>
              <div className="gallery-sub-label">Model Loading (Disabled)</div>
              <SamplerBar
                sampler={sampler}
                isGenerating={false}
                modelReady={false}
                loopControl={loopControl}
                onChange={setSampler}
                onSprout={noop}
                onStop={noop}
              />
            </div>
          </div>
        </div>
      );
    }

    if (slice === "inspect") {
      return (
        <div className="gallery-theme-scope h-tall" data-theme={themeId}>
          <ScopeView
            promptText={FIXTURE_TREE.nodes.n_root.text + activeNode.text}
            sampler={sampler}
            modelReady={true}
            loopControl={loopControl}
            fixtureCone={FIXTURE_CONE}
            fixtureWaterfall={waterfallFixture}
            onSamplerChange={setSampler}
            onAdoptTextBranch={noop}
            onForkFromTokenId={noop}
            onForkFromConePath={noop}
          />
        </div>
      );
    }

    if (slice === "tokens") {
      return (
        <div className="gallery-theme-scope h-med" data-theme={themeId}>
          <div className="gallery-token-box">
            <div className="gallery-sub-label">Odds Highlight (low-prob underlined, click any word)</div>
            <TokenHeatmapText
              node={activeNode}
              lens="surprise"
              interactive={true}
              onForkAtToken={noop}
              isGenerating={false}
            />
          </div>
          <div className="gallery-token-box">
            <div className="gallery-sub-label">Loops Highlight (Pass 1 → Pass 3 shifts)</div>
            <TokenHeatmapText
              node={activeNode}
              lens="loop"
              interactive={true}
              onForkAtToken={noop}
              isGenerating={false}
            />
          </div>
          <div className="gallery-token-box" style={{ borderBottom: "none" }}>
            <div className="gallery-sub-label">Inline END badge + Clean prose</div>
            <TokenHeatmapText
              node={FIXTURE_TREE.nodes.n_t2_2}
              lens="clean"
              interactive={true}
              trimLeadingSpace={true}
              onForkAtToken={noop}
              isGenerating={false}
            />
          </div>
        </div>
      );
    }

    if (slice === "banners") {
      const themeMeta = THEMES.find((t) => t.id === themeId) ?? THEMES[0];
      return (
        <div className="gallery-theme-scope h-auto" data-theme={themeId}>
          <header className="topbar">
            <div className="topbar-left">
              <div className="brand">
                <span className="status-indicator" style={{ backgroundColor: "var(--focus)" }} />
                <span className="brand-name">Inky</span>
              </div>
              <button className="tree-picker-btn">
                <FolderOpen size={13} />
                <span className="tree-picker-title">The Brass Meridian</span>
              </button>
            </div>
            <div className="topbar-center">
              <div className="synth-modes">
                <button className="synth-mode-btn active"><Layers size={12} /><span>Write</span></button>
                <button className="synth-mode-btn"><MapIcon size={12} /><span>Map</span><kbd>M</kbd></button>
                <button className="synth-mode-btn"><Compass size={12} /><span>Inspect</span><kbd>I</kbd></button>
              </div>
            </div>
            <div className="topbar-right">
              <div className="lens-group">
                <button className="lens-pill">Off</button>
                <button className="lens-pill active">Odds</button>
                {loopControl && <button className="lens-pill is-loop">Loops</button>}
              </div>
              <button className="theme-trigger">
                <span className="theme-swatch-dot" style={{ background: themeMeta.swatchBg, borderColor: themeMeta.swatchAccent }} />
                <span>{themeMeta.name}</span>
              </button>
              <button className="cmdk-btn"><Command size={12} /><span>K</span></button>
            </div>
          </header>

          <div className="system-banner">
            <Activity size={13} className="spin" />
            <span>
              {loopControl
                ? "Loading thinkingmachines/Inkling-2-Mini-Base into unified memory…"
                : "Connecting to http://127.0.0.1:8080/v1…"}
            </span>
          </div>
          <div className="system-banner is-warn">
            <Activity size={13} />
            <span>Model load error: Could not reach http://127.0.0.1:8080/v1/models (connection refused)</span>
            <button className="btn-secondary btn-xs">Retry</button>
          </div>
          <div style={{ padding: 14, display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
            <button className="btn-primary btn-sm">Primary Action</button>
            <button className="btn-secondary btn-sm">Secondary</button>
            <button className="btn-ghost btn-sm">Ghost</button>
            <button className="btn-danger btn-sm">Stop / Danger</button>
            <span className="eos-badge">END</span>
            <span className="whisper-tag">2×</span>
            <span className="alpha-pill">Strength +0.5</span>
          </div>
        </div>
      );
    }

    return (
      <div className="gallery-theme-scope h-med" data-theme={themeId}>
        <VerticalMap
          tree={FIXTURE_TREE}
          activePathIds={activePathIds}
          streamingNodeIds={streamingSet}
          lens={effectiveLens}
          hoistRootId={null}
          nextDownTargetId="n_t2_1"
          compact={false}
          onSelectNode={noop}
          onEnterLoom={noop}
          onToggleBookmark={noop}
          onToggleHoist={noop}
          onDeleteNode={noop}
        />
      </div>
    );
  };

  const stageDims =
    viewport === "desktop"
      ? { width: 1240, height: 760 }
      : viewport === "tablet"
        ? { width: 820, height: 860 }
        : { width: 390, height: 780 };
  const stageIsPhone = viewport === "phone";
  const stageIsCompact = viewport !== "desktop";
  const stageThemeMeta = THEMES.find((t) => t.id === stageTheme) ?? THEMES[0];
  const stageTree = scenario === "empty" ? FIXTURE_EMPTY_TREE : FIXTURE_TREE;
  const stageLineage = scenario === "empty" ? emptyLineage : lineage;
  const stageStreaming = scenario === "streaming" ? streamingSet : emptySet;

  if (isStageOnly) {
    return (
      <div className="loom-shell" data-theme={stageTheme}>
        <header className="topbar">
          <div className="topbar-left">
            <div className="brand">
              <span
                className={`status-indicator ${scenario === "loading" ? "pulsing" : ""}`}
                style={{
                  backgroundColor:
                    scenario === "error"
                      ? "var(--sig-low)"
                      : scenario === "loading"
                        ? "var(--accent)"
                        : "var(--focus)",
                }}
              />
              <span className="brand-name">Inky</span>
            </div>
            <button className="tree-picker-btn">
              <FolderOpen size={13} />
              <span className="tree-picker-title">{stageTree.title}</span>
            </button>
          </div>
          {!stageIsPhone && (
            <div className="topbar-center">
              <div className="synth-modes">
                <button className={`synth-mode-btn ${scenario !== "map" && scenario !== "inspect" ? "active" : ""}`}>
                  <Layers size={12} /><span>Write</span>
                </button>
                <button className={`synth-mode-btn ${scenario === "map" ? "active" : ""}`}>
                  <MapIcon size={12} /><span>Map</span><kbd>M</kbd>
                </button>
                <button className={`synth-mode-btn ${scenario === "inspect" ? "active" : ""}`}>
                  <Compass size={12} /><span>Inspect</span><kbd>I</kbd>
                </button>
              </div>
            </div>
          )}
          <div className="topbar-right">
            <div className="lens-group">
              {(loopControl ? (["clean", "surprise", "loop"] as LensMode[]) : (["clean", "surprise"] as LensMode[])).map((l) => (
                <button key={l} className={`lens-pill ${effectiveLens === l ? "active" : ""} ${l === "loop" ? "is-loop" : ""}`}>
                  {l === "clean" ? "Off" : l === "surprise" ? "Odds" : "Loops"}
                </button>
              ))}
            </div>
            {!stageIsPhone && (
              <div className="rail-toggles">
                <button className="rail-btn active"><PanelLeft size={13} /></button>
                <button className={`rail-btn ${scenario === "lookahead" ? "active" : ""}`}><PanelRight size={13} /></button>
              </div>
            )}
            <button className="theme-trigger">
              <span className="theme-swatch-dot" style={{ background: stageThemeMeta.swatchBg, borderColor: stageThemeMeta.swatchAccent }} />
              {!stageIsPhone && <span>{stageThemeMeta.name}</span>}
            </button>
            <button className="cmdk-btn">
              {stageIsPhone ? <Search size={14} /> : <><Command size={12} /><span>K</span></>}
            </button>
          </div>
        </header>

        {(scenario === "loading" || scenario === "error") && (
          <div className={`system-banner ${scenario === "error" ? "is-warn" : ""}`}>
            <Activity size={13} className={scenario === "loading" ? "spin" : ""} />
            <span>
              {scenario === "loading"
                ? loopControl
                  ? "Loading thinkingmachines/Inkling-2-Mini-Base into unified memory…"
                  : "Connecting to http://127.0.0.1:8080/v1…"
                : "Model load error: Could not reach inference server"}
            </span>
            {scenario === "error" && <button className="btn-secondary btn-xs">Retry</button>}
          </div>
        )}

        <main className="workspace">
          {scenario === "map" ? (
            <VerticalMap
              tree={FIXTURE_TREE}
              activePathIds={activePathIds}
              streamingNodeIds={emptySet}
              lens={effectiveLens}
              hoistRootId={null}
              nextDownTargetId="n_t2_1"
              compact={false}
              onSelectNode={noop}
              onEnterLoom={noop}
              onToggleBookmark={noop}
              onToggleHoist={noop}
              onDeleteNode={noop}
            />
          ) : scenario === "inspect" ? (
            <ScopeView
              promptText={FIXTURE_TREE.nodes.n_root.text + FIXTURE_TREE.nodes.n_t1_a.text}
              sampler={sampler}
              modelReady={true}
              loopControl={loopControl}
              fixtureCone={FIXTURE_CONE}
              fixtureWaterfall={waterfallFixture}
              onSamplerChange={setSampler}
              onAdoptTextBranch={noop}
              onForkFromTokenId={noop}
            onForkFromConePath={noop}
            />
          ) : (
            <div className="loom-stage">
              {!stageIsPhone && (
                <VerticalMap
                  tree={stageTree}
                  activePathIds={activePathIds}
                  streamingNodeIds={stageStreaming}
                  lens={effectiveLens}
                  hoistRootId={null}
                  nextDownTargetId="n_t2_1"
                  compact={true}
                  panelWidth={176}
                  onSelectNode={noop}
                  onExpandFullMap={noop}
                />
              )}
              <LoomColumn
                tree={stageTree}
                lineage={stageLineage}
                lens={effectiveLens}
                loopControl={loopControl}
                defaultNumPasses={loopControl ? 3 : 1}
                loopDiffLoading={false}
                onCycleLens={noop}
                serifFont={true}
                isGenerating={scenario === "streaming"}
                streamingNodeIds={stageStreaming}
                hoveredHorizon={scenario === "lookahead" ? horizonFixture.items[0] : null}
                nextDownTargetId="n_t2_1"
                syncedHoverId={null}
                onHoverNode={noop}
                lastGenStats={{ parentId: "n_t1_a", tokensPerSec: 78.4 }}
                onSelectNode={noop}
                onUpdateNodeText={noop}
                onAppendHumanText={noop}
                onSprout={noop}
                onForkAtToken={noop}
                onToggleBookmark={noop}
                onAnalyzeLoopDiff={noop}
                onPruneEmptyChildren={noop}
              />
              {scenario === "lookahead" && !stageIsCompact && (
                <HorizonRail
                  horizon={horizonFixture}
                  loading={false}
                  isGenerating={false}
                  numPasses={loopControl ? 3 : 1}
                  loopControl={loopControl}
                  panelWidth={290}
                  onRefresh={noop}
                  onHoverHorizon={noop}
                  onAdoptHorizon={noop}
                  onClose={noop}
                />
              )}
            </div>
          )}
        </main>

        {scenario !== "inspect" && (
          <SamplerBar
            sampler={sampler}
            isGenerating={scenario === "streaming"}
            modelReady={scenario !== "loading" && scenario !== "error"}
            loopControl={loopControl}
            onChange={setSampler}
            onSprout={noop}
            onStop={noop}
          />
        )}

        {stageIsPhone && (
          <nav className="mobile-nav-bar" aria-label="Views">
            <button className={`mobile-nav-btn ${scenario !== "map" && scenario !== "inspect" && scenario !== "lookahead" ? "active" : ""}`}>
              <Layers size={15} /><span>Write</span>
            </button>
            <button className={`mobile-nav-btn ${scenario === "map" ? "active" : ""}`}>
              <MapIcon size={15} /><span>Map</span>
            </button>
            <button className={`mobile-nav-btn ${scenario === "lookahead" ? "active" : ""}`}>
              <PanelRight size={15} /><span>Lookahead</span>
            </button>
            <button className={`mobile-nav-btn ${scenario === "inspect" ? "active" : ""}`}>
              <Compass size={15} /><span>Inspect</span>
            </button>
          </nav>
        )}
      </div>
    );
  }

  const stageIframeSrc = `/?gallery=1&stageOnly=1&mode=stage&theme=${stageTheme}&vp=${viewport}&caps=${capsProfile}&lens=${effectiveLens}&scenario=${scenario}`;

  return (
    <div className="gallery-root">
      <div className="gallery-bar">
        <div className="gallery-brand">
          <span>Inky Gallery</span>
          <span className="gallery-badge">Dev Matrix</span>
        </div>

        <div className="gallery-group">
          <button
            className={`gallery-btn ${galleryMode === "matrix" ? "active" : ""}`}
            onClick={() => setGalleryMode("matrix")}
          >
            6-Theme Matrix
          </button>
          <button
            className={`gallery-btn ${galleryMode === "stage" ? "active" : ""}`}
            onClick={() => setGalleryMode("stage")}
          >
            Interactive Stage
          </button>
        </div>

        <div className="gallery-group">
          <span className="gallery-group-label">Backend</span>
          <button
            className={`gallery-btn ${capsProfile === "mlx" ? "active" : ""}`}
            onClick={() => setCapsProfile("mlx")}
          >
            MLX Looped
          </button>
          <button
            className={`gallery-btn ${capsProfile === "http" ? "active" : ""}`}
            onClick={() => setCapsProfile("http")}
          >
            HTTP Standard
          </button>
        </div>

        <div className="gallery-group">
          <span className="gallery-group-label">Lens</span>
          {(["clean", "surprise", ...(loopControl ? ["loop"] : [])] as LensMode[]).map((l) => (
            <button
              key={l}
              className={`gallery-btn ${effectiveLens === l ? "active" : ""}`}
              onClick={() => setLens(l)}
            >
              {l === "clean" ? "Off" : l === "surprise" ? "Odds" : "Loops"}
            </button>
          ))}
        </div>

        {galleryMode === "matrix" ? (
          <div className="gallery-group">
            <span className="gallery-group-label">Slice</span>
            {SLICES.map((s) => (
              <button
                key={s.id}
                className={`gallery-btn ${slice === s.id ? "active" : ""}`}
                onClick={() => setSlice(s.id)}
              >
                {s.label}
              </button>
            ))}
          </div>
        ) : (
          <>
            <div className="gallery-group">
              <span className="gallery-group-label">Theme</span>
              {THEMES.map((t) => (
                <button
                  key={t.id}
                  className={`gallery-btn ${stageTheme === t.id ? "active" : ""}`}
                  onClick={() => setStageTheme(t.id)}
                >
                  {t.name}
                </button>
              ))}
            </div>
            <div className="gallery-group">
              <span className="gallery-group-label">Viewport</span>
              {(["desktop", "tablet", "phone"] as ViewportPreset[]).map((vp) => (
                <button
                  key={vp}
                  className={`gallery-btn ${viewport === vp ? "active" : ""}`}
                  onClick={() => setViewport(vp)}
                >
                  {vp === "desktop" ? "1240px" : vp === "tablet" ? "820px" : "390px"}
                </button>
              ))}
            </div>
            <div className="gallery-group">
              <span className="gallery-group-label">State</span>
              {(
                [
                  ["write", "Write"],
                  ["streaming", "Streaming"],
                  ["lookahead", "Lookahead"],
                  ["empty", "Empty Start"],
                  ["inspect", "Inspect"],
                  ["map", "Map"],
                  ["loading", "Loading"],
                  ["error", "Error"],
                ] as [StageScenario, string][]
              ).map(([id, label]) => (
                <button
                  key={id}
                  className={`gallery-btn ${scenario === id ? "active" : ""}`}
                  onClick={() => setScenario(id)}
                >
                  {label}
                </button>
              ))}
            </div>
          </>
        )}

        <a className="gallery-back" href="/">
          ← Back to Inky
        </a>
      </div>

      <div className="gallery-body">
        {galleryMode === "matrix" ? (
          <div className="gallery-matrix">
            {THEMES.map((t) => (
              <div key={t.id} className="gallery-tile">
                <div className="gallery-tile-head">
                  <div className="gallery-tile-title">
                    <span
                      className="theme-swatch-dot"
                      style={{ background: t.swatchBg, borderColor: t.swatchAccent }}
                    />
                    <span>{t.name}</span>
                    <span style={{ opacity: 0.65, fontWeight: 400 }}>· {t.subtitle}</span>
                  </div>
                  <span className="gallery-tile-meta">
                    {t.kind} · {capsProfile.toUpperCase()} · {slice}
                  </span>
                </div>
                {renderMatrixTileBody(t.id)}
              </div>
            ))}
          </div>
        ) : (
          <div className="gallery-stage-wrap">
            <div
              className="gallery-device-frame"
              style={{ width: stageDims.width, height: stageDims.height }}
            >
              <iframe
                key={stageIframeSrc}
                title={`Inky ${stageTheme} ${viewport}`}
                src={stageIframeSrc}
                style={{ width: "100%", height: "100%", border: "none", display: "block" }}
              />
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
