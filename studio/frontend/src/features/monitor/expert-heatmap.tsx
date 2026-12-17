// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { cn } from "@/lib/utils";
import {
  type PointerEvent,
  type ReactElement,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import {
  type ExpertCell,
  type ExpertLayerStats,
  type ExpertMetric,
  type ExpertModelInfo,
  type ExpertPhase,
  type ExpertScale,
  computeHeatmapRowBuckets,
  formatMetricValue,
  layerCells,
  phaseSelectionsLabel,
  scaleIntensity,
} from "./experts-metrics";
import { DIVIDER, MonitorSegmented, SURFACE } from "./monitor-parts";

const LABEL_WIDTH = 44;
const TOP_PAD = 18;
const BOTTOM_PAD = 24;
const RIGHT_PAD = 12;
const MIN_LABEL_CLEARANCE_PX = 13;
const TOOLTIP_ESTIMATED_H = 148;
const TOOLTIP_ESTIMATED_W = 228;

const SCALE_OPTIONS = [
  { value: "log", label: "Log" },
  { value: "linear", label: "Linear" },
] as const satisfies readonly { value: ExpertScale; label: string }[];

const ORDER_OPTIONS = [
  { value: "saliency", label: "Ranked" },
  { value: "id", label: "Expert ID" },
] as const;

interface HoverTarget {
  rowIdx: number;
  colIdx: number;
  layerIdx: number;
  cell: ExpertCell;
  x: number;
  y: number;
}

// Perceptually smooth multi-stop ramp for non-zero cells: deep teal -> emerald -> amber -> coral.
const RAMP: readonly [number, number, number][] = [
  [20, 56, 82],
  [18, 112, 132],
  [24, 170, 134],
  [146, 206, 86],
  [245, 179, 46],
  [239, 83, 62],
];

function colorForPositiveIntensity(t: number): string {
  const scaled = Math.max(0, Math.min(1, t)) * (RAMP.length - 1);
  const idx = Math.min(RAMP.length - 2, Math.floor(scaled));
  const frac = scaled - idx;
  const a = RAMP[idx] ?? RAMP[0];
  const b = RAMP[idx + 1] ?? RAMP[RAMP.length - 1];
  const r = Math.round(a[0] + (b[0] - a[0]) * frac);
  const g = Math.round(a[1] + (b[1] - a[1]) * frac);
  const bl = Math.round(a[2] + (b[2] - a[2]) * frac);
  return `rgb(${r}, ${g}, ${bl})`;
}

/** Re-triggers canvas repaint whenever <html> theme, flavor palette, or contrast slider updates. */
function useDocumentThemeRevision(): number {
  const [rev, setRev] = useState(0);
  useEffect(() => {
    if (typeof MutationObserver === "undefined") {
      return;
    }
    const observer = new MutationObserver(() => setRev((n) => n + 1));
    observer.observe(document.documentElement, {
      attributes: true,
      attributeFilter: [
        "class",
        "style",
        "data-palette",
        "data-contrast-adjust",
      ],
    });
    return () => observer.disconnect();
  }, []);
  return rev;
}

export function ExpertHeatmap({
  layers,
  model,
  phase,
  metric,
  scale,
  sortBySaliency,
  normsEnabled,
  maxValue,
  selectedLayerIdx,
  onSelectLayer,
  onScaleChange,
  onSortBySaliencyChange,
}: {
  layers: readonly ExpertLayerStats[];
  model: ExpertModelInfo | null;
  phase: ExpertPhase;
  metric: ExpertMetric;
  scale: ExpertScale;
  sortBySaliency: boolean;
  normsEnabled: boolean;
  maxValue: number;
  selectedLayerIdx: number | null;
  onSelectLayer: (layerIdx: number) => void;
  onScaleChange: (scale: ExpertScale) => void;
  onSortBySaliencyChange: (sort: boolean) => void;
}): ReactElement {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const coldSwatchRef = useRef<HTMLSpanElement | null>(null);
  const [width, setWidth] = useState(720);
  const [hover, setHover] = useState<HoverTarget | null>(null);
  const themeRevision = useDocumentThemeRevision();

  const rows = useMemo(
    () =>
      [...layers]
        .sort((a, b) => a.layer_idx - b.layer_idx)
        .map((layer) => ({
          layerIdx: layer.layer_idx,
          cells: layerCells(layer, phase, metric, sortBySaliency, model),
        })),
    [layers, phase, metric, sortBySaliency, model],
  );

  const maxCols = useMemo(
    () => rows.reduce((acc, row) => Math.max(acc, row.cells.length), 0),
    [rows],
  );

  const rowHeight = useMemo(() => {
    if (rows.length <= 16) {
      return 18;
    }
    if (rows.length <= 32) {
      return 12;
    }
    if (rows.length <= 48) {
      return 9;
    }
    return 7;
  }, [rows.length]);

  const height = Math.max(
    180,
    TOP_PAD + rows.length * rowHeight + BOTTOM_PAD,
  );

  useEffect(() => {
    const el = containerRef.current;
    if (!el || typeof ResizeObserver === "undefined") {
      return;
    }
    const update = (entries?: ResizeObserverEntry[]) => {
      const measured = entries?.[0]?.contentRect.width ?? el.clientWidth;
      if (measured <= 0) {
        return;
      }
      const next = Math.max(280, Math.floor(measured));
      setWidth((prev) => (prev === next ? prev : next));
    };
    update();
    const observer = new ResizeObserver((entries) => update(entries));
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) {
      return;
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) {
      return;
    }

    // Read resolved CSS tokens directly from the live DOM swatch so all 24 flavor palettes,
    // light/dark transitions, and the contrast slider match the surrounding card surfaces.
    void themeRevision;
    const swatchStyles = coldSwatchRef.current
      ? window.getComputedStyle(coldSwatchRef.current)
      : null;
    const canvasStyles = window.getComputedStyle(canvas);
    const coldFill = swatchStyles?.backgroundColor || "rgb(128, 128, 128)";
    const labelColor = swatchStyles?.color || "rgb(148, 163, 184)";
    const activeRowStroke = labelColor;
    const fontFamily =
      canvasStyles.fontFamily || "ui-monospace, SFMono-Regular, Menlo, monospace";

    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    if (rows.length === 0 || maxCols === 0) {
      return;
    }

    const plotWidth = Math.max(1, width - LABEL_WIDTH - RIGHT_PAD);
    const colWidth = plotWidth / maxCols;
    const gapY = rowHeight >= 10 ? 1 : 0;

    ctx.font = `10px ${fontFamily}`;
    ctx.textBaseline = "middle";

    const labelStep =
      rows.length <= 24 ? 1 : rows.length <= 48 ? 2 : 4;
    const lastRowCenterY = TOP_PAD + (rows.length - 1) * rowHeight + rowHeight / 2;

    const maxDeviceBuckets = Math.max(1, Math.floor(plotWidth * dpr));
    const useDeviceBuckets = maxCols > maxDeviceBuckets;

    for (let r = 0; r < rows.length; r++) {
      const row = rows[r];
      if (!row) {
        continue;
      }
      const y = TOP_PAD + r * rowHeight;
      const cellH = Math.max(1, rowHeight - gapY);
      const centerY = y + cellH / 2;
      const isSelected = selectedLayerIdx === row.layerIdx;

      const isLast = r === rows.length - 1;
      const onStep = r % labelStep === 0;
      const clearsLast =
        isLast || lastRowCenterY - centerY >= MIN_LABEL_CLEARANCE_PX;
      if ((isLast || (onStep && clearsLast)) || isSelected) {
        ctx.fillStyle = labelColor;
        ctx.textAlign = "right";
        ctx.fillText(`L${row.layerIdx}`, LABEL_WIDTH - 8, centerY);
      }

      if (useDeviceBuckets) {
        const rowBucketTarget = Math.max(
          1,
          Math.floor((row.cells.length / maxCols) * maxDeviceBuckets),
        );
        const bucketed = computeHeatmapRowBuckets(
          row.cells,
          maxValue,
          scale,
          rowBucketTarget,
        );
        const rowPlotW = (row.cells.length / maxCols) * plotWidth;
        for (let b = 0; b < bucketed.length; b++) {
          const intensity = bucketed[b] ?? 0;
          const x0 =
            Math.round((LABEL_WIDTH + (b * rowPlotW) / bucketed.length) * dpr) /
            dpr;
          const x1 =
            Math.round(
              (LABEL_WIDTH + ((b + 1) * rowPlotW) / bucketed.length) * dpr,
            ) / dpr;
          const cellW = Math.max(1 / dpr, x1 - x0);
          ctx.fillStyle =
            intensity <= 0 ? coldFill : colorForPositiveIntensity(intensity);
          ctx.fillRect(x0, y, cellW, cellH);
        }
      } else {
        const gapPx = colWidth >= 6 ? 1 : 0;
        for (let c = 0; c < row.cells.length; c++) {
          const cell = row.cells[c];
          if (!cell) {
            continue;
          }
          const intensity =
            cell.count === 0 ? 0 : scaleIntensity(cell.value, maxValue, scale);
          const x0 =
            Math.round((LABEL_WIDTH + c * colWidth) * dpr) / dpr;
          const x1 =
            Math.round((LABEL_WIDTH + (c + 1) * colWidth - gapPx) * dpr) / dpr;
          const cellW = Math.max(1 / dpr, x1 - x0);
          ctx.fillStyle =
            intensity <= 0 ? coldFill : colorForPositiveIntensity(intensity);
          ctx.fillRect(x0, y, cellW, cellH);
        }
      }

      if (isSelected) {
        const rowPlotW = (row.cells.length / maxCols) * plotWidth;
        ctx.strokeStyle = activeRowStroke;
        ctx.lineWidth = 1;
        ctx.strokeRect(LABEL_WIDTH - 0.5, y - 0.5, rowPlotW + 1, cellH + 1);
      }
    }

    // X-axis labels
    const axisY = TOP_PAD + rows.length * rowHeight + 12;
    ctx.fillStyle = labelColor;
    if (sortBySaliency) {
      ctx.textAlign = "left";
      ctx.fillText("Highest (#1)", LABEL_WIDTH, axisY);
      ctx.textAlign = "right";
      ctx.fillText(`Lowest (#${maxCols})`, LABEL_WIDTH + plotWidth, axisY);
    } else {
      const tickCount = Math.min(8, maxCols);
      for (let i = 0; i < tickCount; i++) {
        const col =
          i === tickCount - 1
            ? maxCols - 1
            : Math.round((i * (maxCols - 1)) / Math.max(1, tickCount - 1));
        const tx = LABEL_WIDTH + (col + 0.5) * colWidth;
        ctx.textAlign =
          i === 0 ? "left" : i === tickCount - 1 ? "right" : "center";
        ctx.fillText(`#${col}`, tx, axisY);
      }
    }
  }, [
    rows,
    maxCols,
    rowHeight,
    width,
    height,
    maxValue,
    scale,
    sortBySaliency,
    selectedLayerIdx,
    themeRevision,
  ]);

  const locateCell = (
    event: PointerEvent<HTMLCanvasElement>,
  ): HoverTarget | null => {
    const canvas = canvasRef.current;
    if (!canvas || rows.length === 0 || maxCols === 0) {
      return null;
    }
    const rect = canvas.getBoundingClientRect();
    const x = event.clientX - rect.left;
    const y = event.clientY - rect.top;
    const plotWidth = Math.max(1, width - LABEL_WIDTH - RIGHT_PAD);
    if (
      x < LABEL_WIDTH ||
      x > LABEL_WIDTH + plotWidth ||
      y < TOP_PAD ||
      y > TOP_PAD + rows.length * rowHeight
    ) {
      return null;
    }
    const rowIdx = Math.floor((y - TOP_PAD) / rowHeight);
    if (rowIdx < 0 || rowIdx >= rows.length) {
      return null;
    }
    const row = rows[rowIdx];
    if (!row || row.cells.length === 0) {
      return null;
    }
    const colWidth = plotWidth / maxCols;
    const rawCol = Math.floor((x - LABEL_WIDTH) / colWidth);
    if (rawCol < 0 || rawCol >= row.cells.length) {
      return null;
    }
    const cell = row.cells[rawCol];
    if (!cell) {
      return null;
    }
    return {
      rowIdx,
      colIdx: rawCol,
      layerIdx: row.layerIdx,
      cell,
      x,
      y,
    };
  };

  const tooltipLeft = hover
    ? hover.x + 16 + TOOLTIP_ESTIMATED_W > width
      ? Math.max(8, hover.x - TOOLTIP_ESTIMATED_W - 12)
      : Math.max(8, hover.x + 16)
    : 8;
  const tooltipTop = hover
    ? Math.min(
        Math.max(8, hover.y - 12),
        Math.max(8, height - TOOLTIP_ESTIMATED_H),
      )
    : 8;

  return (
    <section
      aria-label="Per-layer expert routing heatmap"
      className={cn(SURFACE, "flex min-w-0 flex-col overflow-hidden")}
    >
      <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3.5">
        <div className="flex flex-col gap-0.5">
          <h2 className="text-ui-13 font-medium text-foreground">
            Per-layer expert heatmap
          </h2>
          <p className="text-ui-11 text-muted-foreground">
            {normsEnabled
              ? "Hover any cell to inspect selections, router weights, and REAP saliency; click a row to pin that layer above."
              : "Hover any cell to inspect selections and router weights; click a row to pin that layer above."}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <div className="flex flex-wrap items-center gap-2">
            <MonitorSegmented
              legend="Color scale"
              size="sm"
              value={scale}
              options={SCALE_OPTIONS}
              onChange={onScaleChange}
            />
            <MonitorSegmented
              legend="Expert ordering"
              size="sm"
              value={sortBySaliency ? "saliency" : "id"}
              options={ORDER_OPTIONS}
              onChange={(next) => onSortBySaliencyChange(next === "saliency")}
            />
          </div>

          <div className="flex items-center gap-2 text-ui-11 text-muted-foreground">
            <span>Unused (0)</span>
            <span
              ref={coldSwatchRef}
              className="inline-block h-2.5 w-3 rounded-xs border border-border/60 bg-muted text-muted-foreground"
              aria-hidden={true}
            />
            <span
              className="inline-block h-2.5 w-20 rounded-full"
              style={{
                background:
                  "linear-gradient(90deg, rgb(20,56,82) 0%, rgb(18,112,132) 20%, rgb(24,170,134) 40%, rgb(146,206,86) 60%, rgb(245,179,46) 80%, rgb(239,83,62) 100%)",
              }}
              aria-hidden={true}
            />
            <span className="tabular-nums">
              Max {formatMetricValue(maxValue, metric)}
            </span>
          </div>
        </div>
      </div>

      <div className={cn("border-t", DIVIDER)} />

      <div className="px-4 py-3">
        <div ref={containerRef} className="relative w-full">
          <canvas
            ref={canvasRef}
            role="img"
            aria-label={`Per-layer MoE expert heatmap across ${rows.length} layers and ${maxCols} experts`}
            style={{ width, height }}
            className="block cursor-pointer select-none font-mono"
            onPointerMove={(event) => setHover(locateCell(event))}
            onPointerLeave={() => setHover(null)}
            onClick={(event) => {
              const hit = locateCell(
                event as unknown as PointerEvent<HTMLCanvasElement>,
              );
              if (hit) {
                onSelectLayer(hit.layerIdx);
              }
            }}
          />
          {hover && (
            <div
              className="pointer-events-none absolute z-20 min-w-52 rounded-md border border-border/60 bg-popover px-3 py-2 text-ui-11 text-popover-foreground shadow-md"
              style={{
                left: tooltipLeft,
                top: tooltipTop,
              }}
            >
              <div className="flex items-center justify-between gap-3 font-medium text-foreground">
                <span>
                  Layer {hover.layerIdx} · Expert #{hover.cell.expertIdx}
                  {hover.cell.groupIdx !== null
                    ? ` · G${hover.cell.groupIdx + 1}`
                    : ""}
                </span>
                {sortBySaliency && (
                  <span className="text-muted-foreground">
                    Rank #{hover.colIdx + 1}
                  </span>
                )}
              </div>
              <div className="mt-1.5 grid grid-cols-2 gap-x-4 gap-y-0.5 tabular-nums text-muted-foreground">
                <span>{phaseSelectionsLabel(phase)}</span>
                <span className="text-right font-medium text-foreground">
                  {hover.cell.count.toLocaleString()} (
                  {hover.cell.sharePct.toFixed(2)}%)
                </span>
                <span>Router weight</span>
                <span className="text-right text-foreground">
                  {hover.cell.weightSum.toFixed(2)}
                </span>
                <span>Mean router weight</span>
                <span className="text-right text-foreground">
                  {hover.cell.meanWeight.toFixed(3)}
                </span>
                {normsEnabled && hover.cell.weightedNormSum > 0 && (
                  <>
                    <span>REAP saliency</span>
                    <span className="text-right font-medium text-foreground">
                      {hover.cell.reapSaliency.toFixed(2)}
                    </span>
                  </>
                )}
                <span>Generation / Prompt</span>
                <span className="text-right text-foreground">
                  {hover.cell.decodeCount.toLocaleString()} /{" "}
                  {hover.cell.prefillCount.toLocaleString()}
                </span>
              </div>
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
