// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { cn } from "@/lib/utils";
import {
  type PointerEvent,
  type ReactElement,
  useMemo,
  useState,
} from "react";
import {
  type ExpertLayerStats,
  type ExpertMetric,
  type ExpertModelInfo,
  type ExpertPhase,
  computePrunePreview,
  extractPhaseArrays,
  formatMetricValue,
  layerCells,
  phaseSelectionsLabel,
} from "./experts-metrics";
import { formatTokens } from "./live-history";
import { DIVIDER, MonitorSegmented, SURFACE } from "./monitor-parts";

const VIEW_W = 1000;
const VIEW_H = 160;
const ORDER_OPTIONS = [
  { value: "sorted", label: "Ranked" },
  { value: "id", label: "Expert ID" },
] as const;

export function ExpertHistogram({
  layers,
  model,
  selectedLayer,
  isPinnedLayer,
  phase,
  metric,
  prunePreviewPct,
  normsEnabled,
  sortBySaliency,
  mostAffectedLayerIdx,
  perLayerTrafficSharePct,
  onSelectLayer,
  onSortBySaliencyChange,
}: {
  layers: readonly ExpertLayerStats[];
  model: ExpertModelInfo | null;
  selectedLayer: ExpertLayerStats;
  isPinnedLayer: boolean;
  phase: ExpertPhase;
  metric: ExpertMetric;
  prunePreviewPct: number;
  normsEnabled: boolean;
  sortBySaliency: boolean;
  mostAffectedLayerIdx: number | null;
  perLayerTrafficSharePct: Readonly<Record<number, number>>;
  onSelectLayer: (layerIdx: number | null) => void;
  onSortBySaliencyChange: (sorted: boolean) => void;
}): ReactElement {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const sortedLayers = useMemo(
    () => [...layers].sort((a, b) => a.layer_idx - b.layer_idx),
    [layers],
  );

  const cells = useMemo(
    () => layerCells(selectedLayer, phase, metric, sortBySaliency, model),
    [selectedLayer, phase, metric, sortBySaliency, model],
  );

  const phaseInfo = useMemo(
    () => extractPhaseArrays(selectedLayer, phase),
    [selectedLayer, phase],
  );

  const preview = useMemo(
    () =>
      computePrunePreview(
        selectedLayer,
        phase,
        metric,
        prunePreviewPct,
        model,
        normsEnabled,
      ),
    [selectedLayer, phase, metric, prunePreviewPct, model, normsEnabled],
  );

  const maxVal = useMemo(
    () => cells.reduce((acc, cell) => Math.max(acc, cell.value), 0),
    [cells],
  );

  const n = cells.length;
  const step = n > 0 ? VIEW_W / n : VIEW_W;
  const gap = n <= 96 ? Math.min(1.5, step * 0.16) : 0;
  const barW = Math.max(0.5, step - gap);

  const onPointerMove = (event: PointerEvent<HTMLDivElement>) => {
    if (n === 0) {
      return;
    }
    const rect = event.currentTarget.getBoundingClientRect();
    if (rect.width <= 0) {
      return;
    }
    const rel = Math.max(
      0,
      Math.min(0.999999, (event.clientX - rect.left) / rect.width),
    );
    setHoverIdx(Math.floor(rel * n));
  };

  const hoveredCell =
    hoverIdx !== null && cells[hoverIdx] !== undefined ? cells[hoverIdx] : null;
  const hoveredPruned =
    hoveredCell !== null && preview.prunedExpertIds.has(hoveredCell.expertIdx);
  const hoverRatio =
    hoverIdx !== null && n > 0 ? (hoverIdx + 0.5) / n : null;

  const selectValue = isPinnedLayer
    ? String(selectedLayer.layer_idx)
    : "auto";

  return (
    <section
      aria-label={`Layer L${selectedLayer.layer_idx} expert breakdown`}
      className={cn(SURFACE, "flex min-w-0 flex-col overflow-hidden")}
    >
      <div className="flex flex-wrap items-center justify-between gap-2.5 px-4 py-3">
        <div className="flex flex-wrap items-center gap-2.5">
          <h3 className="text-ui-13 font-medium text-foreground">
            Layer expert breakdown
          </h3>
          <Select
            value={selectValue}
            onValueChange={(val) =>
              onSelectLayer(val === "auto" ? null : Number(val))
            }
          >
            <SelectTrigger
              size="sm"
              className="h-7 min-w-44 rounded-full px-3 text-ui-11 tabular-nums"
              aria-label="Inspected MoE layer"
            >
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="auto" className="text-ui-11 tabular-nums">
                {mostAffectedLayerIdx !== null
                  ? `Auto · Most affected (L${mostAffectedLayerIdx})`
                  : `Auto · L${selectedLayer.layer_idx}`}
              </SelectItem>
              {sortedLayers.map((layer) => {
                const share = perLayerTrafficSharePct[layer.layer_idx];
                const isMostAffected = layer.layer_idx === mostAffectedLayerIdx;
                return (
                  <SelectItem
                    key={layer.layer_idx}
                    value={String(layer.layer_idx)}
                    className="text-ui-11 tabular-nums"
                  >
                    L{layer.layer_idx}
                    {typeof share === "number" && preview.effectivePrunePct > 0
                      ? ` · ${share.toFixed(1)}% rerouted`
                      : ""}
                    {isMostAffected ? " (most affected)" : ""}
                  </SelectItem>
                );
              })}
            </SelectContent>
          </Select>
          <span className="text-ui-11 tabular-nums text-muted-foreground">
            {preview.totalColdCount}/{n} unused ·{" "}
            {formatTokens(Math.round(phaseInfo.effectiveTokens))} tokens
          </span>
        </div>

        <MonitorSegmented
          legend="Bar ordering"
          size="sm"
          value={sortBySaliency ? "sorted" : "id"}
          options={ORDER_OPTIONS}
          onChange={(val) => onSortBySaliencyChange(val === "sorted")}
        />
      </div>

      <div className={cn("border-t", DIVIDER)} />

      <div className="flex min-w-0 items-start gap-2.5 px-4 pt-3.5 pb-2.5">
        <div
          aria-hidden={true}
          className="flex h-40 w-11 shrink-0 flex-col justify-between py-0.5 text-right font-mono text-ui-10 tabular-nums text-muted-foreground"
        >
          <span>{formatMetricValue(maxVal, metric)}</span>
          <span>{formatMetricValue(maxVal * 0.5, metric)}</span>
          <span>0</span>
        </div>

        <div className="flex min-w-0 flex-1 flex-col gap-1.5">
          <div
            role="img"
            aria-label={`Layer L${selectedLayer.layer_idx} expert bars (${n} experts, ${preview.prunedCount} removed in preview)`}
            className="relative h-40 w-full select-none"
            onPointerMove={n > 0 ? onPointerMove : undefined}
            onPointerLeave={() => setHoverIdx(null)}
          >
            <svg
              viewBox={`0 0 ${VIEW_W} ${VIEW_H}`}
              preserveAspectRatio="none"
              className="size-full overflow-visible"
              aria-hidden={true}
            >
              {[0, 0.5, 1].map((frac) => {
                const y = VIEW_H * (1 - frac);
                return (
                  <line
                    key={frac}
                    x1={0}
                    x2={VIEW_W}
                    y1={y}
                    y2={y}
                    className="stroke-border"
                    strokeDasharray={frac === 0 ? undefined : "3 5"}
                    vectorEffect="non-scaling-stroke"
                  />
                );
              })}

              {!sortBySaliency &&
                preview.groupRouted &&
                preview.nGroups > 1 &&
                Array.from({ length: preview.nGroups - 1 }, (_, idx) => {
                  const gx = ((idx + 1) / preview.nGroups) * VIEW_W;
                  return (
                    <line
                      // biome-ignore lint/suspicious/noArrayIndexKey: fixed group boundaries.
                      key={idx}
                      x1={gx}
                      x2={gx}
                      y1={0}
                      y2={VIEW_H}
                      className="stroke-border"
                      strokeDasharray="2 4"
                      vectorEffect="non-scaling-stroke"
                    />
                  );
                })}

              {cells.map((cell, index) => {
                const isPruned = preview.prunedExpertIds.has(cell.expertIdx);
                const frac =
                  maxVal > 0 ? Math.max(0, Math.min(1, cell.value / maxVal)) : 0;
                const barH =
                  cell.count === 0 ? 2 : Math.max(2.5, frac * (VIEW_H - 2));
                const x = index * step;
                const y = VIEW_H - barH;
                const fill =
                  cell.count === 0
                    ? "var(--muted)"
                    : isPruned
                      ? "color-mix(in oklab, var(--destructive) 58%, var(--card))"
                      : "var(--chart-1)";
                return (
                  <rect
                    key={cell.expertIdx}
                    x={x}
                    y={y}
                    width={barW}
                    height={barH}
                    fill={fill}
                  />
                );
              })}

              {sortBySaliency &&
                !preview.groupRouted &&
                preview.prunedCount > 0 &&
                preview.keptCount < n && (
                  <line
                    x1={preview.keptCount * step}
                    x2={preview.keptCount * step}
                    y1={0}
                    y2={VIEW_H}
                    stroke="var(--destructive)"
                    strokeWidth={1.5}
                    strokeDasharray="4 3"
                    vectorEffect="non-scaling-stroke"
                  />
                )}
            </svg>

            {hoverRatio !== null && hoveredCell !== null && hoverIdx !== null && (
              <>
                <div
                  aria-hidden={true}
                  className="pointer-events-none absolute inset-y-0 w-px bg-[color-mix(in_oklab,var(--foreground)_calc(25%*var(--contrast-wash-gain,1)),transparent)]"
                  style={{ left: `${hoverRatio * 100}%` }}
                />
                <div
                  className={cn(
                    "pointer-events-none absolute top-1.5 z-10 flex min-w-48 flex-col gap-1 rounded-md border border-border/60 bg-popover px-3 py-2 text-ui-11 text-popover-foreground shadow-md",
                    hoverRatio > 0.58
                      ? "-translate-x-[calc(100%+10px)]"
                      : "translate-x-2.5",
                  )}
                  style={{ left: `${hoverRatio * 100}%` }}
                >
                  <div className="flex items-center justify-between gap-2 font-medium text-foreground">
                    <span>
                      {sortBySaliency
                        ? `Rank #${hoverIdx + 1} · Expert #${hoveredCell.expertIdx}`
                        : `Expert #${hoveredCell.expertIdx}`}
                      {hoveredCell.groupIdx !== null
                        ? ` · Group ${hoveredCell.groupIdx + 1}`
                        : ""}
                    </span>
                    {hoveredPruned && (
                      <span className="rounded bg-destructive/15 px-1.5 py-0.5 text-ui-10 font-medium text-destructive">
                        Removed
                      </span>
                    )}
                  </div>
                  <div className="grid grid-cols-2 gap-x-4 gap-y-0.5 tabular-nums text-muted-foreground">
                    <span>{phaseSelectionsLabel(phase)}</span>
                    <span className="text-right font-medium text-foreground">
                      {hoveredCell.count.toLocaleString()} (
                      {hoveredCell.sharePct.toFixed(2)}%)
                    </span>
                    <span>Router weight</span>
                    <span className="text-right text-foreground">
                      {hoveredCell.weightSum.toFixed(2)}
                    </span>
                    <span>Mean router weight</span>
                    <span className="text-right text-foreground">
                      {hoveredCell.meanWeight.toFixed(3)}
                    </span>
                    {normsEnabled && hoveredCell.weightedNormSum > 0 && (
                      <>
                        <span>REAP saliency</span>
                        <span className="text-right font-medium text-foreground">
                          {hoveredCell.reapSaliency.toFixed(2)}
                        </span>
                      </>
                    )}
                  </div>
                </div>
              </>
            )}
          </div>
          {n > 0 && (
            <div className="flex items-center justify-between font-mono text-ui-10 tabular-nums text-muted-foreground">
              <span>
                {sortBySaliency
                  ? `Highest (#${cells[0]?.expertIdx ?? 0})`
                  : "Expert #0"}
              </span>
              {sortBySaliency &&
                !preview.groupRouted &&
                preview.prunedCount > 0 && (
                  <span className="text-destructive">
                    Keep {preview.keptCount} · Remove {preview.prunedCount}
                  </span>
                )}
              {preview.groupRouted && preview.prunedCount > 0 && (
                <span className="text-destructive">
                  Remove {preview.prunedPerGroup}/group × {preview.nGroups}{" "}
                  groups ({preview.prunedCount} total)
                </span>
              )}
              <span>
                {sortBySaliency
                  ? `Lowest (#${cells[n - 1]?.expertIdx ?? 0})`
                  : `Expert #${n - 1}`}
              </span>
            </div>
          )}
        </div>
      </div>

      <div
        className={cn(
          "flex flex-wrap items-center justify-between gap-2 border-t px-4 py-2.5 text-ui-11 text-muted-foreground",
          DIVIDER,
        )}
      >
        <span>
          {preview.prunedCount > 0 ? (
            <>
              Removing{" "}
              <strong className="font-medium text-foreground">
                {preview.prunedCount} of {n} experts
              </strong>
              {preview.groupRouted
                ? ` (${preview.prunedPerGroup} per group)`
                : ""}{" "}
              in L{selectedLayer.layer_idx} affects{" "}
              <strong className="font-medium text-foreground">
                {preview.prunedTrafficSharePct.toFixed(2)}%
              </strong>{" "}
              of {phaseSelectionsLabel(phase, false)} and{" "}
              <strong className="font-medium text-foreground">
                {preview.prunedWeightSharePct.toFixed(2)}%
              </strong>{" "}
              of router weight ({preview.coldInPrunedCount} unused).
            </>
          ) : (
            "Adjust the experts-to-remove slider above to preview which experts would be removed in this layer."
          )}
        </span>
      </div>
    </section>
  );
}
