// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect } from "react";
import { toast } from "sonner";
import { create } from "zustand";
import {
  controlExpertStats,
  downloadExpertProfile,
  fetchExpertStats,
} from "./experts-api";
import {
  type ExpertControlAction,
  type ExpertMetric,
  type ExpertPhase,
  type ExpertScale,
  type ExpertStatsResponse,
  computeDistributionDriftPct,
  phaseTokenCount,
} from "./experts-metrics";

const RECORDING_POLL_MS = 2000;
const IDLE_POLL_MS = 5000;
const MIN_CONVERGED_TOKENS = 128;
const MIN_CONVERGED_DELTA = 16;

// Monotonic epoch prevents an in-flight background poll from overwriting a newer control action.
let requestEpoch = 0;

interface ExpertsState {
  snapshot: ExpertStatsResponse | null;
  prevSnapshot: ExpertStatsResponse | null;
  driftPct: number | null;
  driftConverged: boolean;
  initialLoaded: boolean;
  loading: boolean;
  controlling: boolean;
  exporting: boolean;
  pollError: string | null;
  actionError: string | null;
  phase: ExpertPhase;
  metric: ExpertMetric;
  prunePreviewPct: number;
  selectedLayerIdx: number | null;
  sortBySaliency: boolean;
  scale: ExpertScale;
  setPhase: (phase: ExpertPhase) => void;
  setMetric: (metric: ExpertMetric) => void;
  setPrunePreviewPct: (pct: number) => void;
  setSelectedLayerIdx: (layerIdx: number | null) => void;
  setSortBySaliency: (sorted: boolean) => void;
  setScale: (scale: ExpertScale) => void;
  clearError: () => void;
  resetStore: () => void;
  refresh: () => Promise<void>;
  control: (action: ExpertControlAction, norms?: boolean) => Promise<void>;
  exportProfile: () => Promise<string | null>;
}

function resolveMetricForSnapshot(
  next: ExpertStatsResponse | null,
  current: ExpertMetric,
  prevSessionId: string | null,
): ExpertMetric {
  if (!next || next.status !== "ok") {
    return current;
  }
  const hasReap = Boolean(next.norms_enabled);
  const switchedSession = next.session_id !== prevSessionId;
  if (switchedSession && hasReap) {
    return "reap_saliency";
  }
  if (!hasReap && current === "reap_saliency") {
    return "activations";
  }
  return current;
}

function resolveSelectedLayerIdx(
  next: ExpertStatsResponse | null,
  currentLayerIdx: number | null,
  prevSessionId: string | null,
): number | null {
  if (!next || next.status !== "ok" || next.layers.length === 0) {
    return null;
  }
  if (next.session_id !== prevSessionId || currentLayerIdx === null) {
    return null;
  }
  return next.layers.some((layer) => layer.layer_idx === currentLayerIdx)
    ? currentLayerIdx
    : null;
}

function evaluateDrift(
  prev: ExpertStatsResponse | null,
  next: ExpertStatsResponse | null,
  phase: ExpertPhase,
): { driftPct: number | null; driftConverged: boolean } {
  const driftPct = computeDistributionDriftPct(prev, next, phase);
  if (driftPct === null || !prev || !next) {
    return { driftPct: null, driftConverged: false };
  }
  const nextCount = phaseTokenCount(next.tokens, phase);
  const delta = nextCount - phaseTokenCount(prev.tokens, phase);
  const driftConverged =
    driftPct < 1.0 &&
    nextCount >= MIN_CONVERGED_TOKENS &&
    delta >= MIN_CONVERGED_DELTA;
  return { driftPct, driftConverged };
}

export const useExpertsStore = create<ExpertsState>((set, get) => ({
  snapshot: null,
  prevSnapshot: null,
  driftPct: null,
  driftConverged: false,
  initialLoaded: false,
  loading: false,
  controlling: false,
  exporting: false,
  pollError: null,
  actionError: null,
  phase: "all",
  metric: "activations",
  prunePreviewPct: 25,
  selectedLayerIdx: null,
  sortBySaliency: true,
  scale: "log",

  setPhase: (phase) =>
    set((state) => {
      const { driftPct, driftConverged } =
        state.snapshot?.status === "ok" && state.snapshot.recording
          ? evaluateDrift(state.prevSnapshot, state.snapshot, phase)
          : { driftPct: null, driftConverged: false };
      return { phase, driftPct, driftConverged };
    }),
  setMetric: (metric) => set({ metric }),
  setPrunePreviewPct: (prunePreviewPct) => set({ prunePreviewPct }),
  setSelectedLayerIdx: (selectedLayerIdx) => set({ selectedLayerIdx }),
  setSortBySaliency: (sortBySaliency) => set({ sortBySaliency }),
  setScale: (scale) => set({ scale }),
  clearError: () => set({ pollError: null, actionError: null }),
  resetStore: () => {
    requestEpoch += 1;
    set({
      snapshot: null,
      prevSnapshot: null,
      driftPct: null,
      driftConverged: false,
      initialLoaded: false,
      loading: false,
      controlling: false,
      exporting: false,
      pollError: null,
      actionError: null,
      selectedLayerIdx: null,
    });
  },

  refresh: async () => {
    const epochAtStart = requestEpoch;
    const firstLoad = !get().initialLoaded;
    if (firstLoad) {
      set({ loading: true });
    }
    try {
      const next = await fetchExpertStats();
      if (epochAtStart !== requestEpoch) {
        return;
      }
      set((state) => {
        const prev = state.snapshot;
        const prevSessionId = prev?.session_id ?? null;
        let nextPrevSnapshot = state.prevSnapshot;
        let nextDriftPct = state.driftPct;
        let nextDriftConverged = state.driftConverged;

        if (
          next.status !== "ok" ||
          !next.recording ||
          !prev ||
          prev.status !== "ok" ||
          prev.session_id !== next.session_id
        ) {
          nextPrevSnapshot = null;
          nextDriftPct = null;
          nextDriftConverged = false;
        } else {
          const prevPhaseTokens = phaseTokenCount(prev.tokens, state.phase);
          const nextPhaseTokens = phaseTokenCount(next.tokens, state.phase);
          if (nextPhaseTokens === 0) {
            nextPrevSnapshot = null;
            nextDriftPct = null;
            nextDriftConverged = false;
          } else if (nextPhaseTokens > prevPhaseTokens) {
            const evaluated = evaluateDrift(prev, next, state.phase);
            nextPrevSnapshot = prev;
            nextDriftPct = evaluated.driftPct;
            nextDriftConverged = evaluated.driftConverged;
          }
        }

        return {
          snapshot: next,
          prevSnapshot: nextPrevSnapshot,
          driftPct: nextDriftPct,
          driftConverged: nextDriftConverged,
          metric: resolveMetricForSnapshot(next, state.metric, prevSessionId),
          selectedLayerIdx: resolveSelectedLayerIdx(
            next,
            state.selectedLayerIdx,
            prevSessionId,
          ),
          initialLoaded: true,
          loading: false,
          pollError: null,
        };
      });
    } catch (err) {
      if (epochAtStart !== requestEpoch) {
        return;
      }
      set({
        initialLoaded: true,
        loading: false,
        pollError:
          err instanceof Error ? err.message : "Failed to load expert stats",
      });
    }
  },

  control: async (action, norms) => {
    requestEpoch += 1;
    const myEpoch = requestEpoch;
    set({ controlling: true, actionError: null });
    try {
      const next = await controlExpertStats(action, norms);
      if (myEpoch !== requestEpoch) {
        return;
      }
      set((state) => {
        const prevSessionId = state.snapshot?.session_id ?? null;
        const clearDrift = action === "reset" || action === "pause";
        return {
          snapshot: next,
          prevSnapshot: clearDrift ? null : state.prevSnapshot,
          driftPct: clearDrift ? null : state.driftPct,
          driftConverged: clearDrift ? false : state.driftConverged,
          metric:
            action === "start" && next.norms_enabled
              ? "reap_saliency"
              : resolveMetricForSnapshot(next, state.metric, prevSessionId),
          selectedLayerIdx:
            action === "reset"
              ? null
              : resolveSelectedLayerIdx(
                  next,
                  state.selectedLayerIdx,
                  prevSessionId,
                ),
          initialLoaded: true,
          controlling: false,
          actionError: null,
          pollError: null,
        };
      });
    } catch (err) {
      if (myEpoch !== requestEpoch) {
        return;
      }
      const message =
        err instanceof Error
          ? err.message
          : "Failed to update expert recording";
      toast.error(message);
      set({
        controlling: false,
        actionError: message,
      });
    }
  },

  exportProfile: async () => {
    set({ exporting: true, actionError: null });
    try {
      const filename = await downloadExpertProfile();
      set({ exporting: false });
      return filename;
    } catch (err) {
      const message =
        err instanceof Error
          ? err.message
          : "Failed to download expert profile";
      toast.error(message);
      set({
        exporting: false,
        actionError: message,
      });
      return null;
    }
  },
}));

export function useExpertStatsPolling(active: boolean, paused: boolean): void {
  useEffect(() => {
    if (!active) {
      return;
    }
    if (paused) {
      // Still load an initial snapshot once if the user navigated to Experts while paused.
      if (!useExpertsStore.getState().initialLoaded) {
        void useExpertsStore.getState().refresh();
      }
      return;
    }
    let cancelled = false;
    let timer: number | null = null;
    let inFlight = false;

    const scheduleNext = () => {
      if (cancelled || document.hidden) {
        return;
      }
      const snap = useExpertsStore.getState().snapshot;
      const delay =
        snap?.status === "ok" && snap.recording
          ? RECORDING_POLL_MS
          : IDLE_POLL_MS;
      timer = window.setTimeout(tick, delay);
    };

    const tick = () => {
      timer = null;
      if (cancelled || document.hidden) {
        return;
      }
      inFlight = true;
      void useExpertsStore
        .getState()
        .refresh()
        .finally(() => {
          inFlight = false;
          scheduleNext();
        });
    };

    const onVisibility = () => {
      if (document.hidden) {
        if (timer !== null) {
          window.clearTimeout(timer);
          timer = null;
        }
      } else if (!inFlight && timer === null) {
        tick();
      }
    };

    tick();
    document.addEventListener("visibilitychange", onVisibility);

    return () => {
      cancelled = true;
      if (timer !== null) {
        window.clearTimeout(timer);
      }
      document.removeEventListener("visibilitychange", onVisibility);
    };
  }, [active, paused]);
}
