// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Pure module: uses relative .ts imports so `node --experimental-strip-types --test` runs it directly.

import { reapPlan } from "../export/lib/reap.ts";
import { formatTokens } from "./live-history.ts";

export type ExpertStatsStatus =
  | "ok"
  | "no_model"
  | "not_moe"
  | "unsupported_engine"
  | "unsupported_binary"
  | "unavailable";

export type ExpertControlAction = "start" | "pause" | "reset";
export type ExpertPhase = "decode" | "prefill" | "all";
export type ExpertMetric =
  | "activations"
  | "weight_sum"
  | "mean_weight"
  | "reap_saliency";
export type ExpertsViewMode = "live" | "profiles";

const MAX_IMPORT_JSON_CHARS = 16 * 1024 * 1024;
const MAX_IMPORT_LAYERS = 256;
const MAX_IMPORT_EXPERTS = 4096;

export const PHASE_LABELS: Record<ExpertPhase, string> = {
  all: "All",
  decode: "Generation",
  prefill: "Prompt",
};

export function phaseSelectionsLabel(
  phase: ExpertPhase,
  capitalize = true,
): string {
  if (phase === "all") {
    return capitalize ? "Selections" : "selections";
  }
  const prefix = PHASE_LABELS[phase];
  return capitalize
    ? `${prefix} selections`
    : `${prefix.toLowerCase()} selections`;
}

export interface ExpertPhaseBucket {
  counts: number[];
  weight_sum: number[];
  weighted_norm_sum?: number[];
}

export interface ExpertLayerStats {
  layer_idx: number;
  n_experts: number;
  n_expert_used: number;
  prefill: ExpertPhaseBucket;
  decode: ExpertPhaseBucket;
}

export interface ExpertModelInfo {
  name?: string;
  model_id?: string;
  architecture?: string;
  n_layers?: number;
  n_moe_layers?: number;
  n_experts?: number;
  n_expert_used?: number;
  n_expert_groups?: number;
  n_group_used?: number;
}

export interface ExpertStatsResponse {
  schema_version: string;
  status: ExpertStatsStatus;
  reason: string | null;
  session_id: string | null;
  recording: boolean;
  norms_enabled?: boolean;
  recording_started_at: string | null;
  recording_duration_s: number;
  model: ExpertModelInfo | null;
  tokens: {
    prefill: number;
    decode: number;
  };
  layers: ExpertLayerStats[];
}

export interface ExpertLiveHeader {
  status: ExpertStatsStatus;
  reason: string | null;
  recording: boolean;
  norms_enabled: boolean;
  recording_started_at: string | null;
  recording_duration_s: number;
  active_profile_id: string | null;
  active_profile_name: string | null;
  model: ExpertModelInfo | null;
  tokens: {
    prefill: number;
    decode: number;
  };
}

export interface ExpertProfileSummary {
  id: string;
  name: string;
  created_at: string | null;
  updated_at: string | null;
  norms_enabled: boolean;
  recording_started_at?: string | null;
  recording_duration_s: number;
  model: ExpertModelInfo | null;
  tokens: {
    prefill: number;
    decode: number;
  };
  is_recording: boolean;
  compatible_with_active_model: boolean;
}

export interface ExpertProfileDetail extends ExpertStatsResponse {
  id: string;
  name: string;
  created_at: string | null;
  updated_at: string | null;
  is_recording: boolean;
  compatible_with_active_model: boolean;
}

export interface ExpertProfilesBundleResponse {
  live: ExpertLiveHeader;
  profiles: ExpertProfileSummary[];
  selected: ExpertProfileDetail | null;
}

export interface ExpertCell {
  expertIdx: number;
  groupIdx: number | null;
  count: number;
  weightSum: number;
  meanWeight: number;
  weightedNormSum: number;
  reapSaliency: number;
  sharePct: number;
  value: number;
  prefillCount: number;
  decodeCount: number;
}

export interface PhaseArrays {
  counts: number[];
  weightSum: number[];
  weightedNormSum: number[];
  totalSelections: number;
  totalWeight: number;
  effectiveTokens: number;
}

export interface OverallExpertSummary {
  nMoeLayers: number;
  nExpertsPerLayer: number;
  totalSlots: number;
  coldSlots: number;
  coldPct: number;
  top20SharePct: number;
  gini: number;
  maxValue: number;
  phaseTokens: number;
  hasData: boolean;
}

export interface PrunePreview {
  prunePct: number;
  effectivePrunePct: number;
  allowed: boolean;
  groupRouted: boolean;
  nGroups: number;
  prunedPerGroup: number;
  prunedCount: number;
  keptCount: number;
  prunedExpertIds: ReadonlySet<number>;
  prunedTrafficSharePct: number;
  prunedWeightSharePct: number;
  prunedReapSharePct: number | null;
  coldInPrunedCount: number;
  totalColdCount: number;
}

export interface GlobalPrunePreview {
  prunePct: number;
  effectivePrunePct: number;
  allowed: boolean;
  maxAllowedPct: number;
  groupRouted: boolean;
  nMoeLayers: number;
  prunedPerLayer: number;
  keptPerLayer: number;
  expertsPerLayerVaried: boolean;
  totalPrunedSlots: number;
  totalSlots: number;
  prunedTrafficSharePct: number;
  prunedWeightSharePct: number;
  prunedReapSharePct: number | null;
  coldInPrunedSlots: number;
  totalColdSlots: number;
  worstLayerIdx: number | null;
  worstLayerTrafficSharePct: number;
  perLayerTrafficSharePct: Record<number, number>;
  hasData: boolean;
}

export function phaseTokenCount(
  tokens: { prefill: number; decode: number } | null | undefined,
  phase: ExpertPhase,
): number {
  if (!tokens) {
    return 0;
  }
  if (phase === "decode") {
    return tokens.decode;
  }
  if (phase === "prefill") {
    return tokens.prefill;
  }
  return tokens.prefill + tokens.decode;
}

export function layerExpertCount(layer: ExpertLayerStats): number {
  return Math.max(
    layer.n_experts || 0,
    layer.prefill.counts.length,
    layer.decode.counts.length,
  );
}

function layerMoeShape(
  layer: ExpertLayerStats,
  model: ExpertModelInfo | null | undefined,
): {
  num_experts: number;
  top_k: number;
  n_group: number;
  topk_group: number;
} {
  const numExperts = layerExpertCount(layer);
  const topK = Math.max(1, layer.n_expert_used || model?.n_expert_used || 1);
  const nGroup = model?.n_expert_groups ?? 0;
  const topkGroup = model?.n_group_used ?? 0;
  return {
    num_experts: numExperts,
    top_k: topK,
    n_group: nGroup > 1 && topkGroup > 0 ? nGroup : 0,
    topk_group: nGroup > 1 && topkGroup > 0 ? topkGroup : 0,
  };
}

export function isPrunePctAllowed(
  layers: readonly ExpertLayerStats[],
  model: ExpertModelInfo | null | undefined,
  pct: number,
): boolean {
  if (pct <= 0) {
    return true;
  }
  if (pct > 90) {
    return false;
  }
  const sparsity = pct / 100;
  if (layers.length === 0) {
    const n = model?.n_experts ?? 0;
    if (n <= 1) {
      return false;
    }
    return reapPlan(
      {
        num_experts: n,
        top_k: Math.max(1, model?.n_expert_used || 1),
        n_group: model?.n_expert_groups ?? 0,
        topk_group: model?.n_group_used ?? 0,
      },
      sparsity,
    ).allowed;
  }
  return layers.every((layer) => {
    const moe = layerMoeShape(layer, model);
    return moe.num_experts > 1 && reapPlan(moe, sparsity).allowed;
  });
}

export function maxAllowedPrunePct(
  layers: readonly ExpertLayerStats[],
  model: ExpertModelInfo | null | undefined,
): number {
  for (let pct = 90; pct >= 1; pct -= 1) {
    if (isPrunePctAllowed(layers, model, pct)) {
      return pct;
    }
  }
  return 0;
}

export function extractPhaseArrays(
  layer: ExpertLayerStats,
  phase: ExpertPhase,
): PhaseArrays {
  const n = layerExpertCount(layer);
  const counts = new Array<number>(n);
  const weightSum = new Array<number>(n);
  const weightedNormSum = new Array<number>(n);
  let totalSelections = 0;
  let totalWeight = 0;

  for (let i = 0; i < n; i++) {
    const pc = layer.prefill.counts[i] ?? 0;
    const pw = layer.prefill.weight_sum[i] ?? 0;
    const pn = layer.prefill.weighted_norm_sum?.[i] ?? 0;
    const dc = layer.decode.counts[i] ?? 0;
    const dw = layer.decode.weight_sum[i] ?? 0;
    const dn = layer.decode.weighted_norm_sum?.[i] ?? 0;

    let c = 0;
    let w = 0;
    let wn = 0;
    if (phase === "prefill") {
      c = pc;
      w = pw;
      wn = pn;
    } else if (phase === "decode") {
      c = dc;
      w = dw;
      wn = dn;
    } else {
      c = pc + dc;
      w = pw + dw;
      wn = pn + dn;
    }
    counts[i] = c;
    weightSum[i] = w;
    weightedNormSum[i] = wn;
    totalSelections += c;
    totalWeight += w;
  }

  const topK = Math.max(1, layer.n_expert_used || 1);
  return {
    counts,
    weightSum,
    weightedNormSum,
    totalSelections,
    totalWeight,
    effectiveTokens: totalSelections / topK,
  };
}

function metricValue(
  metric: ExpertMetric,
  count: number,
  weightSum: number,
  meanWeight: number,
  reapSaliency: number,
): number {
  switch (metric) {
    case "activations":
      return count;
    case "weight_sum":
      return weightSum;
    case "mean_weight":
      return meanWeight;
    case "reap_saliency":
      return reapSaliency;
  }
}

export function compareCellsBySaliency(a: ExpertCell, b: ExpertCell): number {
  // Active experts always rank above never-fired (0-hit) experts.
  const aFired = a.count > 0 ? 1 : 0;
  const bFired = b.count > 0 ? 1 : 0;
  if (bFired !== aFired) {
    return bFired - aFired;
  }
  return (
    b.value - a.value ||
    b.weightSum - a.weightSum ||
    b.count - a.count ||
    a.expertIdx - b.expertIdx
  );
}

export function layerCells(
  layer: ExpertLayerStats,
  phase: ExpertPhase,
  metric: ExpertMetric,
  sortBySaliency = false,
  model: ExpertModelInfo | null = null,
): ExpertCell[] {
  const { counts, weightSum, weightedNormSum, totalSelections } =
    extractPhaseArrays(layer, phase);
  const n = counts.length;
  const moe = layerMoeShape(layer, model);
  const hasGroups =
    moe.n_group > 1 && moe.topk_group > 0 && n > 0 && n % moe.n_group === 0;
  const groupSize = hasGroups ? n / moe.n_group : 0;

  const cells: ExpertCell[] = new Array<ExpertCell>(n);
  for (let i = 0; i < n; i++) {
    const count = counts[i] ?? 0;
    const w = weightSum[i] ?? 0;
    const wn = weightedNormSum[i] ?? 0;
    const meanWeight = count > 0 ? w / count : 0;
    const reapSaliency = count > 0 ? wn / count : 0;
    const sharePct = totalSelections > 0 ? (count / totalSelections) * 100 : 0;
    cells[i] = {
      expertIdx: i,
      groupIdx: hasGroups ? Math.floor(i / groupSize) : null,
      count,
      weightSum: w,
      meanWeight,
      weightedNormSum: wn,
      reapSaliency,
      sharePct,
      value: metricValue(metric, count, w, meanWeight, reapSaliency),
      prefillCount: layer.prefill.counts[i] ?? 0,
      decodeCount: layer.decode.counts[i] ?? 0,
    };
  }

  if (sortBySaliency) {
    cells.sort(compareCellsBySaliency);
  }
  return cells;
}

export function giniCoefficient(values: readonly number[]): number {
  const n = values.length;
  if (n <= 1) {
    return 0;
  }
  const sorted = [...values].map((v) => Math.max(0, v)).sort((a, b) => a - b);
  let sum = 0;
  let weighted = 0;
  for (let i = 0; i < n; i++) {
    const val = sorted[i] ?? 0;
    sum += val;
    weighted += (i + 1) * val;
  }
  if (sum <= 0) {
    return 0;
  }
  return Math.max(0, Math.min(1, (2 * weighted) / (n * sum) - (n + 1) / n));
}

export function summarizeExperts(
  layers: readonly ExpertLayerStats[],
  phase: ExpertPhase,
  metric: ExpertMetric,
  tokens: { prefill: number; decode: number },
): OverallExpertSummary {
  const phaseTokens = phaseTokenCount(tokens, phase);

  if (layers.length === 0) {
    return {
      nMoeLayers: 0,
      nExpertsPerLayer: 0,
      totalSlots: 0,
      coldSlots: 0,
      coldPct: 0,
      top20SharePct: 0,
      gini: 0,
      maxValue: 0,
      phaseTokens,
      hasData: false,
    };
  }

  let totalSlots = 0;
  let coldSlots = 0;
  let maxValue = 0;
  let totalTraffic = 0;
  let top20Traffic = 0;
  let giniSum = 0;
  let activeLayers = 0;

  for (const layer of layers) {
    const cells = layerCells(layer, phase, metric, false);
    const n = cells.length;
    totalSlots += n;

    const countsForGini: number[] = new Array<number>(n);
    let layerSum = 0;
    for (let i = 0; i < n; i++) {
      const cell = cells[i];
      if (!cell) {
        countsForGini[i] = 0;
        continue;
      }
      countsForGini[i] = cell.count;
      layerSum += cell.count;
      if (cell.count === 0) {
        coldSlots += 1;
      }
      if (cell.value > maxValue) {
        maxValue = cell.value;
      }
    }

    if (layerSum > 0 && n > 0) {
      activeLayers += 1;
      totalTraffic += layerSum;
      giniSum += giniCoefficient(countsForGini);
      const sortedCounts = [...countsForGini].sort((a, b) => b - a);
      const k20 = Math.max(1, Math.ceil(n * 0.2));
      for (let j = 0; j < k20; j++) {
        top20Traffic += sortedCounts[j] ?? 0;
      }
    }
  }

  return {
    nMoeLayers: layers.length,
    nExpertsPerLayer: layers[0] ? layerExpertCount(layers[0]) : 0,
    totalSlots,
    coldSlots,
    coldPct: totalSlots > 0 ? (coldSlots / totalSlots) * 100 : 0,
    top20SharePct: totalTraffic > 0 ? (top20Traffic / totalTraffic) * 100 : 0,
    gini: activeLayers > 0 ? giniSum / activeLayers : 0,
    maxValue,
    phaseTokens,
    hasData: totalTraffic > 0,
  };
}

export function computePrunePreview(
  layer: ExpertLayerStats,
  phase: ExpertPhase,
  metric: ExpertMetric,
  prunePct: number,
  model: ExpertModelInfo | null = null,
  normsEnabled = false,
): PrunePreview {
  const clampedPct = Math.max(0, Math.min(90, prunePct));
  const unsorted = layerCells(layer, phase, metric, false, model);
  const n = unsorted.length;
  const moe = layerMoeShape(layer, model);
  const groupRouted =
    moe.n_group > 1 && moe.topk_group > 0 && n > 0 && n % moe.n_group === 0;

  let allowed = true;
  let dropped = 0;
  let prunedPerGroup = 0;

  if (clampedPct > 0 && n > 1) {
    const requested = reapPlan(moe, clampedPct / 100);
    allowed = requested.allowed;
    if (requested.allowed) {
      dropped = requested.dropped;
    } else {
      const fallbackPct = maxAllowedPrunePct([layer], model);
      if (fallbackPct > 0) {
        dropped = reapPlan(moe, fallbackPct / 100).dropped;
      }
    }
    if (groupRouted && dropped > 0) {
      prunedPerGroup = dropped / moe.n_group;
    }
  }

  const prunedIds = new Set<number>();
  if (dropped > 0) {
    if (groupRouted) {
      const groupSize = n / moe.n_group;
      for (let g = 0; g < moe.n_group; g++) {
        const groupSlice = unsorted
          .slice(g * groupSize, (g + 1) * groupSize)
          .sort(compareCellsBySaliency);
        const keepInGroup = Math.max(0, groupSlice.length - prunedPerGroup);
        for (let i = keepInGroup; i < groupSlice.length; i++) {
          const c = groupSlice[i];
          if (c) {
            prunedIds.add(c.expertIdx);
          }
        }
      }
    } else {
      const sorted = [...unsorted].sort(compareCellsBySaliency);
      const keep = Math.max(0, n - dropped);
      for (let i = keep; i < n; i++) {
        const c = sorted[i];
        if (c) {
          prunedIds.add(c.expertIdx);
        }
      }
    }
  }

  let totalCount = 0;
  let prunedCountSum = 0;
  let totalWeight = 0;
  let prunedWeightSum = 0;
  let totalReap = 0;
  let prunedReapSum = 0;
  let totalColdCount = 0;
  let coldInPrunedCount = 0;

  for (const cell of unsorted) {
    totalCount += cell.count;
    totalWeight += cell.weightSum;
    totalReap += cell.weightedNormSum;
    if (cell.count === 0) {
      totalColdCount += 1;
    }
    if (prunedIds.has(cell.expertIdx)) {
      prunedCountSum += cell.count;
      prunedWeightSum += cell.weightSum;
      prunedReapSum += cell.weightedNormSum;
      if (cell.count === 0) {
        coldInPrunedCount += 1;
      }
    }
  }

  const prunedCount = prunedIds.size;
  const keptCount = Math.max(0, n - prunedCount);
  const effectivePrunePct = n > 0 ? Math.round((prunedCount / n) * 100) : 0;

  return {
    prunePct: clampedPct,
    effectivePrunePct,
    allowed,
    groupRouted,
    nGroups: groupRouted ? moe.n_group : 0,
    prunedPerGroup,
    prunedCount,
    keptCount,
    prunedExpertIds: prunedIds,
    prunedTrafficSharePct:
      totalCount > 0 ? (prunedCountSum / totalCount) * 100 : 0,
    prunedWeightSharePct:
      totalWeight > 0 ? (prunedWeightSum / totalWeight) * 100 : 0,
    prunedReapSharePct:
      normsEnabled && totalReap > 0 ? (prunedReapSum / totalReap) * 100 : null,
    coldInPrunedCount,
    totalColdCount,
  };
}

export function computeGlobalPrunePreview(
  layers: readonly ExpertLayerStats[],
  phase: ExpertPhase,
  metric: ExpertMetric,
  prunePct: number,
  model: ExpertModelInfo | null = null,
  normsEnabled = false,
): GlobalPrunePreview {
  const clampedPct = Math.max(0, Math.min(90, prunePct));
  const maxAllowedPct = maxAllowedPrunePct(layers, model);
  const allowed = isPrunePctAllowed(layers, model, clampedPct);

  let totalSlots = 0;
  let totalPrunedSlots = 0;
  let totalColdSlots = 0;
  let coldInPrunedSlots = 0;

  let totalCount = 0;
  let prunedCountSum = 0;
  let totalWeight = 0;
  let prunedWeightSum = 0;

  // Normalize REAP saliency share per layer so deep layers with larger FFN L2 norms do not
  // drown out earlier layers.
  let reapLayerShareSum = 0;
  let reapActiveLayers = 0;

  let worstLayerIdx: number | null = null;
  let worstLayerTrafficSharePct = 0;
  const perLayerTrafficSharePct: Record<number, number> = {};

  let minExperts = Number.POSITIVE_INFINITY;
  let maxExperts = 0;
  let firstPruned = 0;
  let firstKept = 0;
  let anyGroupRouted = false;

  for (let idx = 0; idx < layers.length; idx++) {
    const layer = layers[idx];
    if (!layer) {
      continue;
    }
    const layerPreview = computePrunePreview(
      layer,
      phase,
      metric,
      clampedPct,
      model,
      normsEnabled,
    );
    const n = layerPreview.prunedCount + layerPreview.keptCount;
    if (idx === 0) {
      firstPruned = layerPreview.prunedCount;
      firstKept = layerPreview.keptCount;
    }
    if (n < minExperts) {
      minExperts = n;
    }
    if (n > maxExperts) {
      maxExperts = n;
    }
    if (layerPreview.groupRouted) {
      anyGroupRouted = true;
    }

    totalSlots += n;
    totalPrunedSlots += layerPreview.prunedCount;
    totalColdSlots += layerPreview.totalColdCount;
    coldInPrunedSlots += layerPreview.coldInPrunedCount;

    const unsorted = layerCells(layer, phase, metric, false, model);
    let layerCount = 0;
    let layerPrunedCount = 0;
    for (const cell of unsorted) {
      layerCount += cell.count;
      totalCount += cell.count;
      totalWeight += cell.weightSum;
      if (layerPreview.prunedExpertIds.has(cell.expertIdx)) {
        layerPrunedCount += cell.count;
        prunedCountSum += cell.count;
        prunedWeightSum += cell.weightSum;
      }
    }

    if (layerPreview.prunedReapSharePct !== null) {
      reapLayerShareSum += layerPreview.prunedReapSharePct;
      reapActiveLayers += 1;
    }

    const layerTrafficShare =
      layerCount > 0 ? (layerPrunedCount / layerCount) * 100 : 0;
    perLayerTrafficSharePct[layer.layer_idx] = layerTrafficShare;

    if (layerCount > 0 && layerTrafficShare > worstLayerTrafficSharePct) {
      worstLayerTrafficSharePct = layerTrafficShare;
      worstLayerIdx = layer.layer_idx;
    }
  }

  const expertsPerLayerVaried =
    layers.length > 1 && Number.isFinite(minExperts) && minExperts !== maxExperts;
  const effectivePrunePct =
    totalSlots > 0 ? Math.round((totalPrunedSlots / totalSlots) * 100) : 0;

  return {
    prunePct: clampedPct,
    effectivePrunePct,
    allowed,
    maxAllowedPct,
    groupRouted: anyGroupRouted,
    nMoeLayers: layers.length,
    prunedPerLayer: firstPruned,
    keptPerLayer: firstKept,
    expertsPerLayerVaried,
    totalPrunedSlots,
    totalSlots,
    prunedTrafficSharePct:
      totalCount > 0 ? (prunedCountSum / totalCount) * 100 : 0,
    prunedWeightSharePct:
      totalWeight > 0 ? (prunedWeightSum / totalWeight) * 100 : 0,
    prunedReapSharePct:
      normsEnabled && reapActiveLayers > 0
        ? reapLayerShareSum / reapActiveLayers
        : null,
    coldInPrunedSlots,
    totalColdSlots,
    worstLayerIdx,
    worstLayerTrafficSharePct,
    perLayerTrafficSharePct,
    hasData: totalCount > 0,
  };
}

/**
 * Mean Total Variation Distance (0..100%) between two snapshots' normalized expert distributions
 * across all MoE layers for the selected phase. Returns null when the selected phase did not
 * advance between the two snapshots.
 */
export function computeDistributionDriftPct(
  prev: ExpertStatsResponse | null,
  next: ExpertStatsResponse | null,
  phase: ExpertPhase,
): number | null {
  if (
    !prev ||
    !next ||
    prev.status !== "ok" ||
    next.status !== "ok" ||
    prev.session_id !== next.session_id ||
    prev.layers.length === 0 ||
    prev.layers.length !== next.layers.length
  ) {
    return null;
  }

  if (phaseTokenCount(next.tokens, phase) <= phaseTokenCount(prev.tokens, phase)) {
    return null;
  }

  let tvdSum = 0;
  let compared = 0;

  for (let i = 0; i < next.layers.length; i++) {
    const a = prev.layers[i];
    const b = next.layers[i];
    if (!a || !b || a.layer_idx !== b.layer_idx) {
      continue;
    }
    const pa = extractPhaseArrays(a, phase);
    const pb = extractPhaseArrays(b, phase);
    if (pa.totalSelections <= 0 || pb.totalSelections <= pa.totalSelections) {
      continue;
    }
    const n = Math.min(pa.counts.length, pb.counts.length);
    let l1 = 0;
    for (let e = 0; e < n; e++) {
      const p0 = (pa.counts[e] ?? 0) / pa.totalSelections;
      const p1 = (pb.counts[e] ?? 0) / pb.totalSelections;
      l1 += Math.abs(p1 - p0);
    }
    tvdSum += 0.5 * l1;
    compared += 1;
  }

  return compared > 0 ? (tvdSum / compared) * 100 : null;
}

export function formatDurationS(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds <= 0) {
    return "0s";
  }
  const whole = Math.floor(seconds);
  if (whole < 60) {
    return `${whole}s`;
  }
  const mins = Math.floor(whole / 60);
  const remS = whole % 60;
  if (mins < 60) {
    return `${mins}m ${remS}s`;
  }
  const hrs = Math.floor(mins / 60);
  const remM = mins % 60;
  return `${hrs}h ${remM}m`;
}

export function formatMetricValue(value: number, metric: ExpertMetric): string {
  if (!Number.isFinite(value) || value <= 0) {
    return "0";
  }
  if (metric === "activations") {
    return formatTokens(Math.round(value));
  }
  if (metric === "mean_weight") {
    return value.toFixed(3);
  }
  if (value >= 10_000) {
    return formatTokens(Math.round(value));
  }
  return value >= 100 ? value.toFixed(1) : value.toFixed(2);
}

function isFiniteNonNeg(val: unknown): val is number {
  return typeof val === "number" && Number.isFinite(val) && val >= 0;
}

/**
 * Strictly validates an exported JSON Profile v1.0 string on the client before sending it to the
 * backend import/merge route, bounding file size and array dimensions.
 */
export function parseExpertProfileJson(rawText: string): Record<string, unknown> {
  if (typeof rawText !== "string" || rawText.trim().length === 0) {
    throw new Error("Profile JSON file is empty.");
  }
  if (rawText.length > MAX_IMPORT_JSON_CHARS) {
    throw new Error("Profile JSON exceeds the 16 MiB size limit.");
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(rawText);
  } catch {
    throw new Error("Invalid JSON syntax in profile file.");
  }
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    throw new Error("Profile JSON root must be an object.");
  }
  const doc = parsed as Record<string, unknown>;
  if (doc.schema_version !== "1.0") {
    throw new Error(
      `Unsupported profile schema_version '${String(doc.schema_version ?? "")}' (expected '1.0').`,
    );
  }
  const model = doc.model;
  if (!model || typeof model !== "object" || Array.isArray(model)) {
    throw new Error("Profile JSON is missing 'model' metadata.");
  }
  const modelObj = model as Record<string, unknown>;
  const nExperts = Number(modelObj.n_experts ?? 0);
  if (!Number.isInteger(nExperts) || nExperts <= 1 || nExperts > MAX_IMPORT_EXPERTS) {
    throw new Error("Profile JSON has an invalid MoE 'model.n_experts' count.");
  }
  const tokens = doc.tokens;
  if (!tokens || typeof tokens !== "object" || Array.isArray(tokens)) {
    throw new Error("Profile JSON is missing 'tokens' counts.");
  }
  const tokObj = tokens as Record<string, unknown>;
  if (!isFiniteNonNeg(tokObj.prefill) || !isFiniteNonNeg(tokObj.decode)) {
    throw new Error("Profile JSON 'tokens.prefill' and 'tokens.decode' must be non-negative numbers.");
  }
  const layers = doc.layers;
  if (!Array.isArray(layers) || layers.length === 0) {
    throw new Error("Profile JSON contains no MoE layers.");
  }
  if (layers.length > MAX_IMPORT_LAYERS) {
    throw new Error(`Profile JSON exceeds ${MAX_IMPORT_LAYERS} MoE layers.`);
  }
  for (const entry of layers) {
    if (!entry || typeof entry !== "object" || Array.isArray(entry)) {
      throw new Error("Invalid layer entry in profile JSON.");
    }
    const layer = entry as Record<string, unknown>;
    if (!isFiniteNonNeg(layer.layer_idx)) {
      throw new Error("Invalid 'layer_idx' in profile JSON.");
    }
    for (const phaseKey of ["prefill", "decode"] as const) {
      const bucket = layer[phaseKey];
      if (!bucket || typeof bucket !== "object" || Array.isArray(bucket)) {
        throw new Error(`Layer ${String(layer.layer_idx)} is missing '${phaseKey}' data.`);
      }
      const b = bucket as Record<string, unknown>;
      if (!Array.isArray(b.counts) || !Array.isArray(b.weight_sum)) {
        throw new Error(`Layer ${String(layer.layer_idx)} '${phaseKey}' is missing counts or weight_sum.`);
      }
      if (b.counts.length > MAX_IMPORT_EXPERTS || b.weight_sum.length > MAX_IMPORT_EXPERTS) {
        throw new Error(`Layer ${String(layer.layer_idx)} exceeds ${MAX_IMPORT_EXPERTS} experts.`);
      }
      if (!b.counts.every(isFiniteNonNeg) || !b.weight_sum.every(isFiniteNonNeg)) {
        throw new Error(`Layer ${String(layer.layer_idx)} '${phaseKey}' contains negative or non-finite values.`);
      }
      if (b.weighted_norm_sum !== undefined) {
        if (
          !Array.isArray(b.weighted_norm_sum) ||
          b.weighted_norm_sum.length > MAX_IMPORT_EXPERTS ||
          !b.weighted_norm_sum.every(isFiniteNonNeg)
        ) {
          throw new Error(`Layer ${String(layer.layer_idx)} '${phaseKey}.weighted_norm_sum' is invalid.`);
        }
      }
    }
  }
  return doc;
}
