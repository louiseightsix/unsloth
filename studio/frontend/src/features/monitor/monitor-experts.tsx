// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Checkbox } from "@/components/ui/checkbox";
import { InfoHint } from "@/components/ui/info-hint";
import { PauseIcon } from "@/lib/media-control-icons";
import { cn } from "@/lib/utils";
import { Download01Icon, Refresh01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactElement, useEffect, useMemo, useState } from "react";
import { ExpertHeatmap } from "./expert-heatmap";
import { ExpertHistogram } from "./expert-histogram";
import { GlobalPruneCard } from "./expert-prune-summary";
import {
  type ExpertMetric,
  type ExpertModelInfo,
  type ExpertPhase,
  computeGlobalPrunePreview,
  formatDurationS,
  summarizeExperts,
} from "./experts-metrics";
import { useExpertStatsPolling, useExpertsStore } from "./experts-store";
import { formatTokens } from "./live-history";
import { DIVIDER, LiveDot, MonitorSegmented, SURFACE } from "./monitor-parts";
import { PlayIcon } from "./play-icon";

const PHASE_OPTIONS = [
  { value: "all", label: "All" },
  { value: "decode", label: "Generation" },
  { value: "prefill", label: "Prompt" },
] as const satisfies readonly { value: ExpertPhase; label: string }[];

const METRIC_OPTIONS_WITH_REAP = [
  { value: "reap_saliency", label: "REAP saliency" },
  { value: "weight_sum", label: "Router weight" },
  { value: "activations", label: "Selections" },
  { value: "mean_weight", label: "Mean router weight" },
] as const satisfies readonly { value: ExpertMetric; label: string }[];

const METRIC_OPTIONS_NO_REAP = [
  { value: "weight_sum", label: "Router weight" },
  { value: "activations", label: "Selections" },
  { value: "mean_weight", label: "Mean router weight" },
] as const satisfies readonly { value: ExpertMetric; label: string }[];

const STATUS_TITLES: Record<string, string> = {
  no_model: "No MoE model loaded",
  not_moe: "Dense model loaded",
  unsupported_engine: "llama.cpp backend required",
  unsupported_binary: "llama-server update required",
  unavailable: "Expert telemetry unavailable",
};

function formatGeometry(
  model: ExpertModelInfo | null | undefined,
): string | null {
  if (!model?.n_experts) {
    return null;
  }
  const parts: string[] = [];
  if (model.n_moe_layers && model.n_moe_layers > 0) {
    parts.push(`${model.n_moe_layers} MoE layers`);
  } else if (model.n_layers && model.n_layers > 0) {
    parts.push(`${model.n_layers} layers`);
  }
  parts.push(`${model.n_experts} experts`);
  if (model.n_expert_used) {
    parts.push(`top-${model.n_expert_used}`);
  }
  if (
    model.n_expert_groups &&
    model.n_expert_groups > 1 &&
    model.n_group_used &&
    model.n_group_used > 0
  ) {
    parts.push(`${model.n_group_used}/${model.n_expert_groups} groups`);
  }
  return parts.join(" · ");
}

export function MonitorExperts({
  pagePaused,
}: {
  pagePaused: boolean;
}): ReactElement {
  useExpertStatsPolling(true, pagePaused);

  const snapshot = useExpertsStore((s) => s.snapshot);
  const driftPct = useExpertsStore((s) => s.driftPct);
  const driftConverged = useExpertsStore((s) => s.driftConverged);
  const initialLoaded = useExpertsStore((s) => s.initialLoaded);
  const loading = useExpertsStore((s) => s.loading);
  const controlling = useExpertsStore((s) => s.controlling);
  const exporting = useExpertsStore((s) => s.exporting);
  const pollError = useExpertsStore((s) => s.pollError);
  const actionError = useExpertsStore((s) => s.actionError);
  const phase = useExpertsStore((s) => s.phase);
  const metric = useExpertsStore((s) => s.metric);
  const prunePreviewPct = useExpertsStore((s) => s.prunePreviewPct);
  const selectedLayerIdx = useExpertsStore((s) => s.selectedLayerIdx);
  const sortBySaliency = useExpertsStore((s) => s.sortBySaliency);
  const scale = useExpertsStore((s) => s.scale);

  const setPhase = useExpertsStore((s) => s.setPhase);
  const setMetric = useExpertsStore((s) => s.setMetric);
  const setPrunePreviewPct = useExpertsStore((s) => s.setPrunePreviewPct);
  const setSelectedLayerIdx = useExpertsStore((s) => s.setSelectedLayerIdx);
  const setSortBySaliency = useExpertsStore((s) => s.setSortBySaliency);
  const setScale = useExpertsStore((s) => s.setScale);
  const refresh = useExpertsStore((s) => s.refresh);
  const control = useExpertsStore((s) => s.control);
  const exportProfile = useExpertsStore((s) => s.exportProfile);

  // Router-only (0% overhead) by default; opt-in REAP activation norms (~2-5% decode overhead).
  const [collectNorms, setCollectNorms] = useState(false);
  const [exportedFile, setExportedFile] = useState<string | null>(null);

  const sessionId = snapshot?.session_id ?? null;
  const serverNormsEnabled = Boolean(snapshot?.norms_enabled);

  // Keep the checkbox synchronized with active server norm state across remounts and resets.
  useEffect(() => {
    if (snapshot?.status === "ok" && (snapshot.recording || snapshot.tokens.prefill + snapshot.tokens.decode > 0)) {
      setCollectNorms(Boolean(snapshot.norms_enabled));
    }
  }, [sessionId, serverNormsEnabled, snapshot]);

  const normsEnabled =
    snapshot?.status === "ok" && Boolean(snapshot.norms_enabled);
  const effectiveMetric: ExpertMetric =
    !normsEnabled && metric === "reap_saliency" ? "activations" : metric;

  const summary = useMemo(() => {
    if (!snapshot || snapshot.status !== "ok") {
      return summarizeExperts([], phase, effectiveMetric, {
        prefill: 0,
        decode: 0,
      });
    }
    return summarizeExperts(
      snapshot.layers,
      phase,
      effectiveMetric,
      snapshot.tokens,
    );
  }, [snapshot, phase, effectiveMetric]);

  const globalPreview = useMemo(() => {
    if (!snapshot || snapshot.status !== "ok") {
      return computeGlobalPrunePreview(
        [],
        phase,
        effectiveMetric,
        prunePreviewPct,
        null,
        false,
      );
    }
    return computeGlobalPrunePreview(
      snapshot.layers,
      phase,
      effectiveMetric,
      prunePreviewPct,
      snapshot.model,
      normsEnabled,
    );
  }, [snapshot, phase, effectiveMetric, prunePreviewPct, normsEnabled]);

  const selectedLayer = useMemo(() => {
    if (!snapshot || snapshot.status !== "ok" || snapshot.layers.length === 0) {
      return null;
    }
    if (selectedLayerIdx !== null) {
      const pinned = snapshot.layers.find(
        (layer) => layer.layer_idx === selectedLayerIdx,
      );
      if (pinned) {
        return pinned;
      }
    }
    if (globalPreview.worstLayerIdx !== null) {
      const worst = snapshot.layers.find(
        (layer) => layer.layer_idx === globalPreview.worstLayerIdx,
      );
      if (worst) {
        return worst;
      }
    }
    return snapshot.layers[0] ?? null;
  }, [snapshot, selectedLayerIdx, globalPreview.worstLayerIdx]);

  if ((!initialLoaded || loading) && !snapshot) {
    return (
      <section
        className={cn(
          SURFACE,
          "flex min-h-56 flex-col items-center justify-center gap-2 p-8 text-center",
        )}
      >
        <p className="text-ui-13 font-medium text-foreground">
          Loading expert telemetry…
        </p>
        <p className="text-ui-12 text-muted-foreground">
          Querying active llama-server MoE routing counters.
        </p>
      </section>
    );
  }

  if (!snapshot || snapshot.status !== "ok") {
    const statusKey = snapshot?.status ?? "unavailable";
    const title = STATUS_TITLES[statusKey] ?? "Expert telemetry unavailable";
    const detail =
      snapshot?.reason ??
      pollError ??
      "Load an MoE GGUF model on the llama.cpp backend to inspect live expert routing.";
    return (
      <section
        className={cn(
          SURFACE,
          "flex min-h-60 flex-col items-center justify-center gap-3 p-8 text-center",
        )}
      >
        <div className="flex max-w-md flex-col gap-1.5">
          <h2 className="font-heading text-ui-16 font-semibold text-foreground">
            {title}
          </h2>
          <p className="text-ui-12 leading-relaxed text-muted-foreground">
            {detail}
          </p>
        </div>
        <button
          type="button"
          onClick={() => void refresh()}
          className="inline-flex h-8 items-center gap-1.5 rounded-full border border-border/70 px-3.5 text-ui-12 font-medium text-foreground transition-colors hover:bg-muted/60"
        >
          <HugeiconsIcon icon={Refresh01Icon} size={14} strokeWidth={1.8} />
          Retry
        </button>
      </section>
    );
  }

  const recording = snapshot.recording;
  const model = snapshot.model;
  const geometry = formatGeometry(model);
  const hasRecordedTokens =
    snapshot.tokens.prefill + snapshot.tokens.decode > 0;
  const normsToggleLocked = recording || controlling || hasRecordedTokens;
  const metricOptions = normsEnabled
    ? METRIC_OPTIONS_WITH_REAP
    : METRIC_OPTIONS_NO_REAP;
  const visibleError = actionError ?? pollError;

  const handleToggleRecording = async () => {
    setExportedFile(null);
    if (recording) {
      await control("pause");
    } else {
      await control("start", collectNorms);
    }
  };

  const handleExport = async () => {
    const filename = await exportProfile();
    if (filename) {
      setExportedFile(filename);
    }
  };

  return (
    <div className="flex flex-col gap-4">
      <section
        aria-label="Expert recording controls"
        className={cn(SURFACE, "flex flex-col overflow-hidden")}
      >
        <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3">
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              disabled={controlling}
              onClick={() => void handleToggleRecording()}
              className={cn(
                "inline-flex h-8 items-center gap-1.5 rounded-full px-3.5 text-ui-12 font-medium transition-colors disabled:opacity-50",
                recording
                  ? "border border-amber-500/40 bg-amber-500/15 text-amber-700 hover:bg-amber-500/25 dark:text-amber-300"
                  : "bg-primary text-primary-foreground hover:bg-primary/90",
              )}
            >
              <HugeiconsIcon
                icon={recording ? PauseIcon : PlayIcon}
                size={14}
                strokeWidth={1.9}
              />
              {recording ? "Pause recording" : "Start recording"}
            </button>

            <div
              className={cn(
                "inline-flex h-8 select-none items-center gap-2 rounded-full border border-border/60 px-3 text-ui-11 font-medium transition-colors",
                normsToggleLocked ? "opacity-75" : "hover:bg-muted/50",
              )}
            >
              <Checkbox
                id="experts-compute-reap"
                checked={
                  recording || hasRecordedTokens ? normsEnabled : collectNorms
                }
                disabled={normsToggleLocked}
                onCheckedChange={(checked) => setCollectNorms(checked === true)}
                className="after:hidden"
              />
              <label
                htmlFor="experts-compute-reap"
                className={cn(
                  "text-foreground",
                  normsToggleLocked ? "cursor-not-allowed" : "cursor-pointer",
                )}
              >
                Compute REAP saliency
              </label>
              <InfoHint>
                {hasRecordedTokens && !recording
                  ? "Reset current counts before toggling REAP saliency so per-expert averages stay consistent."
                  : "Scores each expert by router weight × output norm (~2–5% slower generation while recording)."}
              </InfoHint>
            </div>

            <button
              type="button"
              disabled={controlling || !hasRecordedTokens}
              onClick={() => {
                setExportedFile(null);
                void control("reset");
              }}
              className="inline-flex h-8 items-center gap-1.5 rounded-full border border-border/70 px-3 text-ui-12 font-medium text-foreground transition-colors hover:bg-muted/60 disabled:opacity-45"
            >
              <HugeiconsIcon icon={Refresh01Icon} size={14} strokeWidth={1.8} />
              Reset
            </button>

            <button
              type="button"
              disabled={exporting || !hasRecordedTokens}
              title={
                hasRecordedTokens
                  ? "Download portable expert telemetry JSON (schema v1.0)"
                  : "Record expert selections before downloading a profile"
              }
              onClick={() => void handleExport()}
              className="inline-flex h-8 items-center gap-1.5 rounded-full border border-border/70 px-3 text-ui-12 font-medium text-foreground transition-colors hover:bg-muted/60 disabled:opacity-45"
            >
              <HugeiconsIcon
                icon={Download01Icon}
                size={14}
                strokeWidth={1.8}
              />
              {exporting ? "Downloading…" : "Download JSON"}
            </button>
          </div>

          <div className="flex flex-wrap items-center gap-2.5 text-ui-11 text-muted-foreground">
            <span className="inline-flex items-center gap-1.5 rounded-full border border-border/60 px-2.5 py-0.5 font-medium text-foreground">
              <LiveDot
                tone={
                  recording ? (pagePaused ? "warn" : "live") : "idle"
                }
              />
              {recording
                ? pagePaused
                  ? "Recording (display paused)"
                  : "Recording"
                : "Paused (0% overhead)"}
            </span>
            <span className="tabular-nums">
              {formatDurationS(snapshot.recording_duration_s)}
            </span>
            <span className="tabular-nums">
              {formatTokens(snapshot.tokens.decode)} generated ·{" "}
              {formatTokens(snapshot.tokens.prefill)} prompt
            </span>
            {driftPct !== null && (
              <span
                className={cn(
                  "rounded-full border px-2 py-0.5 tabular-nums",
                  driftConverged
                    ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300"
                    : "border-border/60 text-muted-foreground",
                )}
                title="Mean Total Variation Distance between successive phase snapshots"
              >
                {driftConverged
                  ? `Stabilized (${driftPct.toFixed(2)}% drift)`
                  : `Drift ${driftPct.toFixed(2)}%`}
              </span>
            )}
            {model?.model_id && (
              <span className="max-w-72 truncate text-foreground">
                {model.model_id}
              </span>
            )}
          </div>
        </div>

        <div className={cn("border-t", DIVIDER)} />

        <div className="flex flex-wrap items-center justify-between gap-2.5 px-4 py-2.5">
          <div className="flex flex-wrap items-center gap-2">
            <MonitorSegmented
              legend="Phase"
              size="sm"
              value={phase}
              options={PHASE_OPTIONS}
              onChange={setPhase}
            />
            <MonitorSegmented
              legend="Metric"
              size="sm"
              value={effectiveMetric}
              options={metricOptions}
              onChange={setMetric}
            />
            {!normsEnabled && (
              <span className="inline-flex items-center gap-1 text-ui-11 text-muted-foreground">
                No REAP scores
                <InfoHint>
                  Enable &ldquo;Compute REAP saliency&rdquo; before starting a
                  recording to rank experts by router weight × output norm.
                </InfoHint>
              </span>
            )}
          </div>
          {geometry && (
            <span
              className="text-ui-11 tabular-nums text-muted-foreground"
              title={
                model?.architecture
                  ? `GGUF architecture: ${model.architecture}`
                  : undefined
              }
            >
              {geometry}
            </span>
          )}
        </div>

        {(visibleError || exportedFile) && (
          <div
            className={cn(
              "flex flex-wrap items-center justify-between gap-2 border-t px-4 py-2 text-ui-11",
              DIVIDER,
            )}
          >
            {visibleError ? (
              <span className="text-destructive">{visibleError}</span>
            ) : (
              <span className="text-emerald-600 dark:text-emerald-400">
                Downloaded {exportedFile} (schema v{snapshot.schema_version})
              </span>
            )}
          </div>
        )}
      </section>

      <GlobalPruneCard
        layers={snapshot.layers}
        model={model}
        preview={globalPreview}
        summary={summary}
        phase={phase}
        prunePreviewPct={prunePreviewPct}
        normsEnabled={normsEnabled}
        isRecording={recording}
        onPrunePreviewChange={setPrunePreviewPct}
      />

      {selectedLayer && (
        <ExpertHistogram
          layers={snapshot.layers}
          model={model}
          selectedLayer={selectedLayer}
          isPinnedLayer={selectedLayerIdx !== null}
          phase={phase}
          metric={effectiveMetric}
          prunePreviewPct={prunePreviewPct}
          normsEnabled={normsEnabled}
          sortBySaliency={sortBySaliency}
          mostAffectedLayerIdx={globalPreview.worstLayerIdx}
          perLayerTrafficSharePct={globalPreview.perLayerTrafficSharePct}
          onSelectLayer={setSelectedLayerIdx}
          onSortBySaliencyChange={setSortBySaliency}
        />
      )}

      {snapshot.layers.length > 0 && (
        <ExpertHeatmap
          layers={snapshot.layers}
          model={model}
          phase={phase}
          metric={effectiveMetric}
          scale={scale}
          sortBySaliency={sortBySaliency}
          normsEnabled={normsEnabled}
          maxValue={summary.maxValue}
          selectedLayerIdx={selectedLayer?.layer_idx ?? null}
          onSelectLayer={setSelectedLayerIdx}
          onScaleChange={setScale}
          onSortBySaliencyChange={setSortBySaliency}
        />
      )}
    </div>
  );
}
