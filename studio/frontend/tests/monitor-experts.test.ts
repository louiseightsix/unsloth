// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  type ExpertLayerStats,
  type ExpertModelInfo,
  type ExpertStatsResponse,
  computeDistributionDriftPct,
  computeGlobalPrunePreview,
  computePrunePreview,
  extractPhaseArrays,
  formatDurationS,
  formatMetricValue,
  giniCoefficient,
  isPrunePctAllowed,
  layerCells,
  maxAllowedPrunePct,
  phaseSelectionsLabel,
  phaseTokenCount,
  summarizeExperts,
} from "../src/features/monitor/experts-metrics.ts";

const LAYER_0: ExpertLayerStats = {
  layer_idx: 0,
  n_experts: 4,
  n_expert_used: 2,
  prefill: {
    counts: [10, 6, 4, 0],
    weight_sum: [4.0, 2.4, 1.2, 0.0],
    weighted_norm_sum: [8.0, 4.8, 2.4, 0.0],
  },
  decode: {
    counts: [50, 20, 10, 0],
    weight_sum: [25.0, 8.0, 3.0, 0.0],
    weighted_norm_sum: [50.0, 16.0, 6.0, 0.0],
  },
};

const LAYER_15: ExpertLayerStats = {
  layer_idx: 15,
  n_experts: 4,
  n_expert_used: 2,
  prefill: {
    counts: [4, 4, 4, 4],
    weight_sum: [2.0, 2.0, 2.0, 2.0],
    // 100x larger raw FFN L2 norm scale in deep layer to test per-layer REAP normalization
    weighted_norm_sum: [200.0, 200.0, 200.0, 200.0],
  },
  decode: {
    counts: [60, 25, 10, 5],
    weight_sum: [30.0, 10.0, 3.0, 1.0],
    weighted_norm_sum: [6000.0, 2000.0, 600.0, 200.0],
  },
};

const UNGROUPED_MODEL: ExpertModelInfo = {
  name: "OLMoE-1B-7B-Q4_K_M.gguf",
  model_id: "unsloth/OLMoE-1B-7B-GGUF",
  architecture: "olmoe",
  n_layers: 16,
  n_moe_layers: 2,
  n_experts: 4,
  n_expert_used: 2,
  n_expert_groups: 0,
  n_group_used: 0,
};

test("extractPhaseArrays and phaseTokenCount separate prefill, decode, and all", () => {
  const pre = extractPhaseArrays(LAYER_0, "prefill");
  assert.deepEqual(pre.counts, [10, 6, 4, 0]);
  assert.equal(pre.totalSelections, 20);
  assert.equal(pre.effectiveTokens, 10);

  const dec = extractPhaseArrays(LAYER_0, "decode");
  assert.deepEqual(dec.counts, [50, 20, 10, 0]);
  assert.equal(dec.totalSelections, 80);
  assert.equal(dec.effectiveTokens, 40);

  const all = extractPhaseArrays(LAYER_0, "all");
  assert.deepEqual(all.counts, [60, 26, 14, 0]);
  assert.equal(all.effectiveTokens, 50);

  assert.equal(phaseTokenCount({ prefill: 12, decode: 40 }, "decode"), 40);
  assert.equal(phaseTokenCount({ prefill: 12, decode: 40 }, "prefill"), 12);
  assert.equal(phaseTokenCount({ prefill: 12, decode: 40 }, "all"), 52);
});

test("layerCells tie-breaks equal activation counts by weightSum and keeps 0-hit experts last", () => {
  const tiedLayer: ExpertLayerStats = {
    layer_idx: 2,
    n_experts: 4,
    n_expert_used: 2,
    prefill: { counts: [0, 0, 0, 0], weight_sum: [0, 0, 0, 0] },
    decode: {
      counts: [1, 0, 1, 0],
      weight_sum: [0.05, 0, 0.95, 0],
    },
  };

  const sorted = layerCells(tiedLayer, "decode", "activations", true);
  // Expert #2 (count 1, weight 0.95) outranks Expert #0 (count 1, weight 0.05); cold #1, #3 trail.
  assert.deepEqual(
    sorted.map((c) => c.expertIdx),
    [2, 0, 1, 3],
  );
});

test("summarizeExperts reports cold expert ratio, top-20% share, and Gini", () => {
  const summary = summarizeExperts(
    [LAYER_0, LAYER_15],
    "decode",
    "activations",
    { prefill: 18, decode: 90 },
  );
  assert.equal(summary.nMoeLayers, 2);
  assert.equal(summary.totalSlots, 8);
  assert.equal(summary.coldSlots, 1);
  assert.equal(summary.coldPct, 12.5);
  assert.equal(summary.phaseTokens, 90);
  assert.ok(summary.gini > 0.25 && summary.gini < 0.75);
});

test("computePrunePreview respects Core REAP group-limited routing and top-k reachability", () => {
  // 12 experts in 4 groups (3 per group), top-k=4, topk_group=2.
  // Group 0 is very hot [100, 90, 80]; Groups 1..3 are cold/low.
  // At 25% sparsity, floor(12 * 0.25) = 3 -> roundHalfEven(3 / 4) = 1 dropped per group (4 total = 33%).
  // Core REAP MUST drop Expert #2 (80 hits) from Group 0 rather than taking 3 cold experts from Group 3!
  const groupedModel: ExpertModelInfo = {
    n_experts: 12,
    n_expert_used: 4,
    n_expert_groups: 4,
    n_group_used: 2,
  };
  const groupedLayer: ExpertLayerStats = {
    layer_idx: 3,
    n_experts: 12,
    n_expert_used: 4,
    prefill: {
      counts: new Array<number>(12).fill(0),
      weight_sum: new Array<number>(12).fill(0),
    },
    decode: {
      counts: [100, 90, 80, 10, 5, 0, 8, 4, 0, 0, 0, 0],
      weight_sum: [50, 45, 40, 5, 2, 0, 4, 2, 0, 0, 0, 0],
    },
  };

  const preview = computePrunePreview(
    groupedLayer,
    "decode",
    "activations",
    25,
    groupedModel,
    false,
  );
  assert.equal(preview.groupRouted, true);
  assert.equal(preview.prunedPerGroup, 1);
  assert.equal(preview.prunedCount, 4);
  assert.equal(preview.effectivePrunePct, 33);
  // Dropped 1 from each group: #2 (from G0), #5 (from G1), #8 (from G2), #11 (from G3)
  assert.deepEqual([...preview.prunedExpertIds].sort((a, b) => a - b), [
    2,
    5,
    8,
    11,
  ]);
  assert.ok(preview.prunedTrafficSharePct > 25); // 80 / 297 = 26.9% affected!

  // Top-k starvation check: 16 experts, top-8 -> 60% drops 9 (7 kept < top-8) -> disallowed!
  const top8Model: ExpertModelInfo = { n_experts: 16, n_expert_used: 8 };
  assert.equal(isPrunePctAllowed([], top8Model, 50), true);
  assert.equal(isPrunePctAllowed([], top8Model, 60), false);
  assert.equal(maxAllowedPrunePct([], top8Model), 56);
});

test("computeGlobalPrunePreview normalizes REAP share per layer and gates on normsEnabled", () => {
  // With normsEnabled = true, LAYER_0 drops 0% of REAP in bottom 25% (expert #3 is 0),
  // while LAYER_15 drops 200 / 8800 = 2.2727% in bottom 25% (expert #3).
  // Per-layer mean is (0 + 2.2727) / 2 = 1.136%, NOT raw sum 200 / 8872 = 2.254%!
  const withNorms = computeGlobalPrunePreview(
    [LAYER_0, LAYER_15],
    "decode",
    "reap_saliency",
    25,
    UNGROUPED_MODEL,
    true,
  );
  assert.equal(withNorms.prunedPerLayer, 1);
  assert.equal(withNorms.keptPerLayer, 3);
  assert.equal(withNorms.worstLayerIdx, 15);
  assert.ok(
    withNorms.prunedReapSharePct !== null &&
      Math.abs(withNorms.prunedReapSharePct - (200 / 8800) * 50) < 1e-6,
  );

  // When normsEnabled = false, frozen weighted_norm_sum arrays do not report a stale REAP share.
  const withoutNorms = computeGlobalPrunePreview(
    [LAYER_0, LAYER_15],
    "decode",
    "activations",
    25,
    UNGROUPED_MODEL,
    false,
  );
  assert.equal(withoutNorms.prunedReapSharePct, null);

  // When every layer has 0.00% impact (only unused experts removed), worstLayerIdx must stay null
  // rather than falsely tagging L0 as the most affected layer.
  const allZeroImpact = computeGlobalPrunePreview(
    [LAYER_0, { ...LAYER_0, layer_idx: 1 }],
    "all",
    "activations",
    25,
    UNGROUPED_MODEL,
    false,
  );
  assert.equal(allZeroImpact.hasData, true);
  assert.equal(allZeroImpact.worstLayerIdx, null);
  assert.equal(allZeroImpact.worstLayerTrafficSharePct, 0);
});

test("computeDistributionDriftPct ignores cross-phase token growth", () => {
  const base: ExpertStatsResponse = {
    schema_version: "1.0",
    status: "ok",
    reason: null,
    session_id: "s1",
    recording: true,
    norms_enabled: false,
    recording_started_at: "2026-12-16T00:00:00Z",
    recording_duration_s: 10,
    model: UNGROUPED_MODEL,
    tokens: { prefill: 10, decode: 40 },
    layers: [LAYER_0, LAYER_15],
  };

  // Only prefill tokens increased while decode counts stayed identical -> decode drift MUST be null, not 0%!
  const prefillOnlyAdvance: ExpertStatsResponse = {
    ...base,
    tokens: { prefill: 120, decode: 40 },
  };
  assert.equal(
    computeDistributionDriftPct(base, prefillOnlyAdvance, "decode"),
    null,
  );

  // Decode tokens actually advance with identical distribution -> 0% drift.
  const decodeAdvanceSameDist: ExpertStatsResponse = {
    ...base,
    tokens: { prefill: 120, decode: 80 },
    layers: [
      {
        ...LAYER_0,
        decode: {
          ...LAYER_0.decode,
          counts: [100, 40, 20, 0],
        },
      },
      {
        ...LAYER_15,
        decode: {
          ...LAYER_15.decode,
          counts: [120, 50, 20, 10],
        },
      },
    ],
  };
  assert.equal(
    computeDistributionDriftPct(base, decodeAdvanceSameDist, "decode"),
    0,
  );
});

test("layerCells uses norm_counts as denominator for reapSaliency and falls back to counts when omitted", () => {
  // Mid-session norms toggle: norm_counts < counts so weighted_norm_sum must divide by norm_counts.
  const midSessionLayer: ExpertLayerStats = {
    layer_idx: 4,
    n_experts: 4,
    n_expert_used: 2,
    prefill: {
      tokens: 20,
      counts: [10, 8, 2, 0],
      weight_sum: [5.0, 4.0, 1.0, 0.0],
      norm_tokens: 5,
      norm_counts: [2, 4, 0, 0],
      weighted_norm_sum: [12.0, 8.0, 0.0, 0.0],
    },
    decode: {
      tokens: 100,
      counts: [100, 50, 20, 0],
      weight_sum: [50.0, 20.0, 6.0, 0.0],
      norm_tokens: 15,
      norm_counts: [10, 5, 0, 0],
      weighted_norm_sum: [30.0, 25.0, 0.0, 0.0],
    },
  };

  const decodeCells = layerCells(midSessionLayer, "decode", "reap_saliency");
  assert.equal(decodeCells[0]?.reapSaliency, 3.0); // 30 / 10, not 30 / 100
  assert.equal(decodeCells[1]?.reapSaliency, 5.0); // 25 / 5, not 25 / 50
  assert.equal(decodeCells[2]?.reapSaliency, 0); // normCount === 0 -> 0 (no NaN)
  assert.equal(decodeCells[3]?.reapSaliency, 0);
  assert.equal(decodeCells[1]?.value, 5.0);

  const allCells = layerCells(midSessionLayer, "all", "reap_saliency");
  assert.equal(allCells[0]?.reapSaliency, 42.0 / 12); // (12 + 30) / (2 + 10)
  assert.equal(allCells[1]?.reapSaliency, 33.0 / 9); // (8 + 25) / (4 + 5)
  assert.equal(allCells[2]?.reapSaliency, 0);

  // Older server omitting norm_counts falls back to counts per phase.
  const legacyCells = layerCells(LAYER_0, "decode", "reap_saliency");
  assert.equal(legacyCells[0]?.reapSaliency, 50.0 / 50);
  assert.equal(legacyCells[1]?.reapSaliency, 16.0 / 20);
  assert.equal(legacyCells[2]?.reapSaliency, 6.0 / 10);
  assert.equal(legacyCells[3]?.reapSaliency, 0);
});

test("giniCoefficient, formatDurationS, and formatMetricValue handle edge cases", () => {
  assert.equal(giniCoefficient([0, 0, 0, 0]), 0);
  assert.equal(giniCoefficient([10, 10, 10, 10]), 0);
  assert.equal(formatDurationS(0), "0s");
  assert.equal(formatDurationS(125.4), "2m 5s");
  assert.equal(formatDurationS(3665), "1h 1m");
  assert.equal(formatMetricValue(1_250_000, "activations"), "1.3M");
  assert.equal(formatMetricValue(0.3256, "mean_weight"), "0.326");
  assert.equal(phaseSelectionsLabel("all"), "Selections");
  assert.equal(phaseSelectionsLabel("all", false), "selections");
  assert.equal(phaseSelectionsLabel("decode"), "Generation selections");
  assert.equal(phaseSelectionsLabel("prefill", false), "prompt selections");
});
