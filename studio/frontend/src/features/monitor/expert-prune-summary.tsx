// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { InfoHint } from "@/components/ui/info-hint";
import { Slider } from "@/components/ui/slider";
import { cn } from "@/lib/utils";
import type { ReactElement } from "react";
import {
  type ExpertLayerStats,
  type ExpertMetric,
  type ExpertModelInfo,
  type ExpertPhase,
  type GlobalPrunePreview,
  type OverallExpertSummary,
  isPrunePctAllowed,
  phaseSelectionsLabel,
} from "./experts-metrics";
import { DIVIDER, SURFACE } from "./monitor-parts";

const SPARSITY_PRESETS = [10, 20, 25, 35, 50] as const;

const RANKING_METRIC_LABELS: Record<ExpertMetric, string> = {
  reap_saliency: "mean REAP saliency",
  activations: "selection count",
  weight_sum: "router weight sum",
  mean_weight: "mean router weight",
};

export function GlobalPruneCard({
  layers,
  model,
  preview,
  summary,
  phase,
  metric,
  prunePreviewPct,
  normsEnabled,
  isRecording,
  onPrunePreviewChange,
}: {
  layers: readonly ExpertLayerStats[];
  model: ExpertModelInfo | null;
  preview: GlobalPrunePreview;
  summary: OverallExpertSummary;
  phase: ExpertPhase;
  metric: ExpertMetric;
  prunePreviewPct: number;
  normsEnabled: boolean;
  isRecording: boolean;
  onPrunePreviewChange: (pct: number) => void;
}): ReactElement {
  const sliderMax = Math.max(0, Math.min(60, preview.maxAllowedPct));
  const clampedSliderValue = Math.min(prunePreviewPct, sliderMax);
  const keptTrafficPct = Math.max(0, 100 - preview.prunedTrafficSharePct);
  const impactTone =
    !preview.hasData || preview.effectivePrunePct === 0
      ? "text-muted-foreground"
      : preview.prunedTrafficSharePct <= 3
        ? "text-emerald-600 dark:text-emerald-400"
        : preview.prunedTrafficSharePct <= 10
          ? "text-amber-600 dark:text-amber-400"
          : "text-red-500";

  const layerTotal = preview.prunedPerLayer + preview.keptPerLayer;

  return (
    <section
      aria-label="Model-wide pruning impact preview"
      className={cn(SURFACE, "flex min-w-0 flex-col overflow-hidden")}
    >
      <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3.5">
        <div className="flex flex-col gap-0.5">
          <h2 className="text-ui-13 font-medium text-foreground">
            Pruning impact
          </h2>
          <p className="text-ui-11 text-muted-foreground">
            Preview of removing the lowest-scoring {preview.effectivePrunePct}%
            of experts
            {preview.groupRouted ? " (rounded evenly per router group)" : ""} in
            each of the {preview.nMoeLayers} MoE layers. Does not modify the
            model.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <div className="flex flex-wrap items-center gap-1.5">
            {SPARSITY_PRESETS.map((pct) => {
              const allowed = isPrunePctAllowed(layers, model, pct);
              const topK = model?.n_expert_used;
              return (
                <Button
                  key={pct}
                  type="button"
                  size="sm"
                  variant={prunePreviewPct === pct ? "dark" : "outline"}
                  disabled={!allowed}
                  aria-pressed={prunePreviewPct === pct}
                  title={
                    allowed
                      ? undefined
                      : topK
                        ? `Would keep fewer than the ${topK} experts each token is routed to`
                        : "Exceeds router reachability floor"
                  }
                  onClick={() => onPrunePreviewChange(pct)}
                  className="tabular-nums"
                >
                  {pct}%
                </Button>
              );
            })}
          </div>
          <div className="flex items-center gap-2.5 text-ui-11 text-muted-foreground">
            <Slider
              min={0}
              max={sliderMax > 0 ? sliderMax : 50}
              step={5}
              disabled={sliderMax === 0}
              value={[clampedSliderValue]}
              onValueChange={(values) =>
                onPrunePreviewChange(values[0] ?? clampedSliderValue)
              }
              thumbValueText={(val) => `${val}% removed`}
              className="w-28"
              aria-label="Percentage of experts to remove"
            />
            <span className="w-9 text-right font-medium tabular-nums text-foreground">
              {preview.effectivePrunePct}%
            </span>
          </div>
        </div>
      </div>

      <div className={cn("border-t", DIVIDER)} />

      <div className="grid grid-cols-2 gap-px bg-border/60 @sm/page:grid-cols-3 @lg/page:grid-cols-5 dark:bg-background">
        <div className="flex min-w-0 flex-col gap-0.5 bg-card px-5 py-3.5">
          <span className="text-ui-12 text-muted-foreground">
            Experts removed
          </span>
          <span className="font-heading text-ui-20 font-semibold tabular-nums text-foreground">
            {preview.expertsPerLayerVaried ? (
              <>
                {preview.totalPrunedSlots.toLocaleString()}
                <span className="ml-1 font-sans text-ui-11 font-normal text-muted-foreground">
                  total
                </span>
              </>
            ) : (
              <>
                {preview.prunedPerLayer} of {layerTotal}
                <span className="ml-1 font-sans text-ui-11 font-normal text-muted-foreground">
                  per layer
                </span>
              </>
            )}
          </span>
          <span className="text-ui-11 tabular-nums text-muted-foreground">
            {preview.expertsPerLayerVaried
              ? `${preview.totalPrunedSlots.toLocaleString()} total (${preview.coldInPrunedSlots.toLocaleString()} unused)`
              : `${preview.keptPerLayer} of ${layerTotal} kept · ${preview.totalPrunedSlots.toLocaleString()} total (${preview.coldInPrunedSlots.toLocaleString()} unused)`}
          </span>
        </div>

        <div className="flex min-w-0 flex-col gap-0.5 bg-card px-5 py-3.5">
          <span className="text-ui-12 text-muted-foreground">
            {phaseSelectionsLabel(phase)} affected
          </span>
          <span
            className={cn(
              "font-heading text-ui-20 font-semibold tabular-nums",
              preview.hasData ? impactTone : "text-muted-foreground/60",
            )}
          >
            {preview.hasData
              ? `${preview.prunedTrafficSharePct.toFixed(2)}%`
              : "–"}
          </span>
          <span className="text-ui-11 tabular-nums text-muted-foreground">
            {preview.hasData
              ? `${keptTrafficPct.toFixed(2)}% kept`
              : "Send a prompt while recording"}
          </span>
        </div>

        <div className="flex min-w-0 flex-col gap-0.5 bg-card px-5 py-3.5">
          <span className="inline-flex items-center gap-1.5 text-ui-12 text-muted-foreground">
            {preview.prunedReapSharePct !== null
              ? "Weighted output affected"
              : "Router weight affected"}
            <InfoHint>
              {preview.prunedReapSharePct !== null
                ? `Mean per-layer share of router-weighted expert output norm (sum of weight × ||output||) carried by removed experts. Experts are ranked by ${RANKING_METRIC_LABELS[metric]}.`
                : `Share of total router gating weight carried by the removed experts across all MoE layers. Experts are ranked by ${RANKING_METRIC_LABELS[metric]}.`}
            </InfoHint>
          </span>
          <span
            className={cn(
              "font-heading text-ui-20 font-semibold tabular-nums",
              preview.hasData ? "text-foreground" : "text-muted-foreground/60",
            )}
          >
            {preview.hasData
              ? preview.prunedReapSharePct !== null
                ? `${preview.prunedReapSharePct.toFixed(2)}%`
                : `${preview.prunedWeightSharePct.toFixed(2)}%`
              : "–"}
          </span>
          <span className="text-ui-11 tabular-nums text-muted-foreground">
            {preview.prunedReapSharePct !== null
              ? `Router weight: ${preview.prunedWeightSharePct.toFixed(2)}%`
              : normsEnabled
                ? isRecording
                  ? "Computing REAP saliency…"
                  : "No REAP scores recorded yet"
                : "No REAP scores (router-only)"}
          </span>
        </div>

        <div className="flex min-w-0 flex-col gap-0.5 bg-card px-5 py-3.5">
          <span className="inline-flex items-center gap-1.5 text-ui-12 text-muted-foreground">
            Routing skew
            <InfoHint>
              Unused shows experts with 0 selections in this phase. Top-20% and
              Gini (0 = uniform, 1 = concentrated) measure how unevenly
              selections cluster onto hot experts.
            </InfoHint>
          </span>
          <span
            className={cn(
              "font-heading text-ui-20 font-semibold tabular-nums",
              summary.hasData ? "text-foreground" : "text-muted-foreground/60",
            )}
          >
            {summary.hasData ? `${summary.coldPct.toFixed(1)}% unused` : "–"}
          </span>
          <span className="text-ui-11 tabular-nums text-muted-foreground">
            {summary.hasData
              ? `Top-20%: ${summary.top20SharePct.toFixed(1)}% · Gini ${summary.gini.toFixed(2)}`
              : "Unused experts & concentration"}
          </span>
        </div>

        <div className="col-span-2 flex min-w-0 flex-col gap-0.5 bg-card px-5 py-3.5 @sm/page:col-span-2 @lg/page:col-span-1">
          <span className="text-ui-12 text-muted-foreground">
            Most affected layer
          </span>
          {preview.hasData && preview.worstLayerIdx !== null ? (
            <>
              <span className="font-heading text-ui-20 font-semibold tabular-nums text-foreground">
                L{preview.worstLayerIdx}
              </span>
              <span className="text-ui-11 tabular-nums text-muted-foreground">
                {preview.worstLayerTrafficSharePct.toFixed(2)}% in removed{" "}
                {preview.effectivePrunePct}%
              </span>
            </>
          ) : (
            <>
              <span className="font-heading text-ui-20 font-semibold text-muted-foreground/60">
                –
              </span>
              <span className="text-ui-11 text-muted-foreground">
                {preview.hasData && preview.effectivePrunePct > 0
                  ? "0.00% across all layers"
                  : "Highest-impact single layer"}
              </span>
            </>
          )}
        </div>
      </div>

      {preview.hasData && preview.effectivePrunePct > 0 && (
        <>
          <div className={cn("border-t", DIVIDER)} />
          <div className="flex flex-col gap-1.5 px-5 py-3">
            <div className="flex items-center justify-between text-ui-11 tabular-nums text-muted-foreground">
              <span className="inline-flex items-center gap-1.5">
                <span
                  className="inline-block size-2 rounded-full bg-emerald-500/80"
                  aria-hidden={true}
                />
                Kept ({keptTrafficPct.toFixed(2)}%)
              </span>
              <span className="inline-flex items-center gap-1.5">
                Rerouted ({preview.prunedTrafficSharePct.toFixed(2)}%)
                <span
                  className="inline-block size-2 rounded-full bg-red-500/75"
                  aria-hidden={true}
                />
              </span>
            </div>
            <div className="flex h-2 w-full overflow-hidden rounded-full bg-muted">
              <div
                className="h-full bg-emerald-500/80 transition-[width] duration-300"
                style={{ width: `${keptTrafficPct}%` }}
              />
              <div
                className="h-full bg-red-500/75 transition-[width] duration-300"
                style={{ width: `${preview.prunedTrafficSharePct}%` }}
              />
            </div>
          </div>
        </>
      )}
    </section>
  );
}
