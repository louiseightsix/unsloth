// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect } from "react";
import { toast } from "sonner";
import { create } from "zustand";
import {
  controlExpertStats,
  deleteExpertProfile,
  downloadExpertProfile,
  fetchExpertProfileDetail,
  fetchExpertProfilesBundle,
  fetchExpertStats,
  importExpertProfile,
  renameExpertProfile,
  resumeExpertProfile,
  startExpertProfile,
  stopExpertProfile,
} from "./experts-api";
import {
  type ExpertControlAction,
  type ExpertLiveHeader,
  type ExpertMetric,
  type ExpertPhase,
  type ExpertProfileDetail,
  type ExpertProfileSummary,
  type ExpertStatsResponse,
  type ExpertsViewMode,
  computeDistributionDriftPct,
  phaseTokenCount,
} from "./experts-metrics";

const RECORDING_POLL_MS = 2000;
const IDLE_POLL_MS = 5000;
const MIN_CONVERGED_TOKENS = 128;
const MIN_CONVERGED_DELTA = 16;

// Monotonic epoch prevents stale background polls from overwriting concurrent user actions.
let requestEpoch = 0;

interface ExpertsState {
  mode: ExpertsViewMode;
  snapshot: ExpertStatsResponse | null;
  prevSnapshot: ExpertStatsResponse | null;
  liveHeader: ExpertLiveHeader | null;
  profiles: ExpertProfileSummary[];
  selectedProfileId: string | null;
  selectedProfile: ExpertProfileDetail | null;
  prevSelectedProfile: ExpertProfileDetail | null;
  driftPct: number | null;
  driftConverged: boolean;
  initialLoaded: boolean;
  loading: boolean;
  loadingProfile: boolean;
  controlling: boolean;
  exporting: boolean;
  pollError: string | null;
  actionError: string | null;
  phase: ExpertPhase;
  metric: ExpertMetric;
  prunePreviewPct: number;
  selectedLayerIdx: number | null;
  sortBySaliency: boolean;
  setMode: (mode: ExpertsViewMode) => void;
  setPhase: (phase: ExpertPhase) => void;
  setMetric: (metric: ExpertMetric) => void;
  setPrunePreviewPct: (pct: number) => void;
  setSelectedLayerIdx: (layerIdx: number | null) => void;
  setSortBySaliency: (sorted: boolean) => void;
  clearError: () => void;
  resetStore: () => void;
  refresh: () => Promise<void>;
  control: (action: ExpertControlAction, norms?: boolean) => Promise<void>;
  selectProfile: (profileId: string) => Promise<void>;
  startNewProfile: (name: string | null, norms: boolean) => Promise<boolean>;
  resumeProfile: (profileId: string) => Promise<boolean>;
  stopProfileRecording: () => Promise<void>;
  renameProfile: (profileId: string, name: string) => Promise<boolean>;
  deleteProfile: (profileId: string) => Promise<boolean>;
  importProfile: (
    doc: Record<string, unknown>,
    options?: { name?: string | null; mergeIntoId?: string | null },
  ) => Promise<ExpertProfileDetail | null>;
  exportProfile: (profileId?: string) => Promise<string | null>;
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
  mode: "live",
  snapshot: null,
  prevSnapshot: null,
  liveHeader: null,
  profiles: [],
  selectedProfileId: null,
  selectedProfile: null,
  prevSelectedProfile: null,
  driftPct: null,
  driftConverged: false,
  initialLoaded: false,
  loading: false,
  loadingProfile: false,
  controlling: false,
  exporting: false,
  pollError: null,
  actionError: null,
  phase: "all",
  metric: "activations",
  prunePreviewPct: 25,
  selectedLayerIdx: null,
  sortBySaliency: true,

  setMode: (mode) => {
    set({ mode, actionError: null, driftPct: null, driftConverged: false });
    void get().refresh();
  },
  setPhase: (phase) =>
    set((state) => {
      const activeSnap =
        state.mode === "profiles" ? state.selectedProfile : state.snapshot;
      const prevSnap =
        state.mode === "profiles"
          ? state.prevSelectedProfile
          : state.prevSnapshot;
      const { driftPct, driftConverged } =
        activeSnap?.status === "ok" && activeSnap.recording
          ? evaluateDrift(prevSnap, activeSnap, phase)
          : { driftPct: null, driftConverged: false };
      return { phase, driftPct, driftConverged };
    }),
  setMetric: (metric) => set({ metric }),
  setPrunePreviewPct: (prunePreviewPct) => set({ prunePreviewPct }),
  setSelectedLayerIdx: (selectedLayerIdx) => set({ selectedLayerIdx }),
  setSortBySaliency: (sortBySaliency) => set({ sortBySaliency }),
  clearError: () => set({ pollError: null, actionError: null }),
  resetStore: () => {
    requestEpoch += 1;
    set({
      mode: "live",
      snapshot: null,
      prevSnapshot: null,
      liveHeader: null,
      profiles: [],
      selectedProfileId: null,
      selectedProfile: null,
      prevSelectedProfile: null,
      driftPct: null,
      driftConverged: false,
      initialLoaded: false,
      loading: false,
      loadingProfile: false,
      controlling: false,
      exporting: false,
      pollError: null,
      actionError: null,
      selectedLayerIdx: null,
    });
  },

  refresh: async () => {
    const epochAtStart = requestEpoch;
    const stateBefore = get();
    const firstLoad = !stateBefore.initialLoaded;
    if (firstLoad) {
      set({ loading: true });
    }
    try {
      // On first load or while in profiles mode, fetch the atomic bundle `{ live, profiles, selected }`.
      // While in live mode after initial load, fetch live snapshot + lightweight bundle header when needed.
      if (firstLoad || stateBefore.mode === "profiles") {
        const bundle = await fetchExpertProfilesBundle(
          stateBefore.selectedProfileId,
        );
        let liveSnap: ExpertStatsResponse | null = stateBefore.snapshot;
        if (firstLoad && bundle.live.status === "ok") {
          liveSnap = await fetchExpertStats();
        }
        if (epochAtStart !== requestEpoch) {
          return;
        }
        set((state) => {
          const autoSwitchToProfiles =
            firstLoad &&
            (bundle.live.active_profile_id !== null ||
              (bundle.live.status !== "ok" && bundle.profiles.length > 0));
          const nextMode = autoSwitchToProfiles ? "profiles" : state.mode;
          const nextSelected = bundle.selected;
          const prevProf = state.selectedProfile;
          let nextPrevProf = state.prevSelectedProfile;
          let nextDriftPct = state.driftPct;
          let nextDriftConverged = state.driftConverged;

          if (nextMode === "profiles") {
            if (
              !nextSelected ||
              !nextSelected.is_recording ||
              !prevProf ||
              prevProf.id !== nextSelected.id
            ) {
              nextPrevProf = null;
              nextDriftPct = null;
              nextDriftConverged = false;
            } else {
              const prevTokens = phaseTokenCount(prevProf.tokens, state.phase);
              const nextTokens = phaseTokenCount(
                nextSelected.tokens,
                state.phase,
              );
              if (nextTokens > prevTokens) {
                const ev = evaluateDrift(prevProf, nextSelected, state.phase);
                nextPrevProf = prevProf;
                nextDriftPct = ev.driftPct;
                nextDriftConverged = ev.driftConverged;
              }
            }
          }

          const activeForMetric =
            nextMode === "profiles" ? nextSelected : (liveSnap ?? state.snapshot);
          const prevSessionId =
            nextMode === "profiles"
              ? (prevProf?.id ?? null)
              : (state.snapshot?.session_id ?? null);

          return {
            mode: nextMode,
            liveHeader: bundle.live,
            profiles: bundle.profiles,
            selectedProfileId: nextSelected?.id ?? null,
            selectedProfile: nextSelected,
            prevSelectedProfile: nextPrevProf,
            snapshot: liveSnap ?? state.snapshot,
            driftPct: nextDriftPct,
            driftConverged: nextDriftConverged,
            metric: resolveMetricForSnapshot(
              activeForMetric,
              state.metric,
              prevSessionId,
            ),
            selectedLayerIdx: resolveSelectedLayerIdx(
              activeForMetric,
              state.selectedLayerIdx,
              prevSessionId,
            ),
            initialLoaded: true,
            loading: false,
            pollError: null,
          };
        });
        return;
      }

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
      set({ controlling: false, actionError: message });
    }
  },

  selectProfile: async (profileId) => {
    requestEpoch += 1;
    const myEpoch = requestEpoch;
    const prevId = get().selectedProfileId;
    set({ loadingProfile: true, actionError: null });
    try {
      const detail = await fetchExpertProfileDetail(profileId);
      if (myEpoch !== requestEpoch) {
        return;
      }
      set((state) => ({
        selectedProfileId: detail.id,
        selectedProfile: detail,
        prevSelectedProfile: null,
        driftPct: null,
        driftConverged: false,
        metric: resolveMetricForSnapshot(detail, state.metric, prevId),
        selectedLayerIdx: resolveSelectedLayerIdx(
          detail,
          state.selectedLayerIdx,
          prevId,
        ),
        loadingProfile: false,
        actionError: null,
      }));
    } catch (err) {
      if (myEpoch !== requestEpoch) {
        return;
      }
      const message =
        err instanceof Error ? err.message : "Failed to load saved profile";
      toast.error(message);
      set({
        selectedProfileId: prevId,
        loadingProfile: false,
        actionError: message,
      });
    }
  },

  startNewProfile: async (name, norms) => {
    requestEpoch += 1;
    const myEpoch = requestEpoch;
    set({ controlling: true, actionError: null });
    try {
      const created = await startExpertProfile(name, norms);
      const bundle = await fetchExpertProfilesBundle(created.id);
      if (myEpoch !== requestEpoch) {
        return true;
      }
      set((state) => ({
        mode: "profiles",
        liveHeader: bundle.live,
        profiles: bundle.profiles,
        selectedProfileId: created.id,
        selectedProfile: bundle.selected ?? created,
        prevSelectedProfile: null,
        driftPct: null,
        driftConverged: false,
        metric: created.norms_enabled ? "reap_saliency" : state.metric,
        selectedLayerIdx: null,
        controlling: false,
        actionError: null,
        pollError: null,
      }));
      return true;
    } catch (err) {
      if (myEpoch !== requestEpoch) {
        return false;
      }
      const message =
        err instanceof Error
          ? err.message
          : "Failed to start profile recording";
      toast.error(message);
      set({ controlling: false, actionError: message });
      return false;
    }
  },

  resumeProfile: async (profileId) => {
    requestEpoch += 1;
    const myEpoch = requestEpoch;
    set({ controlling: true, actionError: null });
    try {
      const resumed = await resumeExpertProfile(profileId);
      const bundle = await fetchExpertProfilesBundle(resumed.id);
      if (myEpoch !== requestEpoch) {
        return true;
      }
      set((state) => ({
        mode: "profiles",
        liveHeader: bundle.live,
        profiles: bundle.profiles,
        selectedProfileId: resumed.id,
        selectedProfile: bundle.selected ?? resumed,
        prevSelectedProfile: null,
        driftPct: null,
        driftConverged: false,
        metric: resolveMetricForSnapshot(
          resumed,
          state.metric,
          state.selectedProfileId,
        ),
        controlling: false,
        actionError: null,
        pollError: null,
      }));
      return true;
    } catch (err) {
      if (myEpoch !== requestEpoch) {
        return false;
      }
      const message =
        err instanceof Error ? err.message : "Failed to resume profile";
      toast.error(message);
      set({ controlling: false, actionError: message });
      return false;
    }
  },

  stopProfileRecording: async () => {
    requestEpoch += 1;
    const myEpoch = requestEpoch;
    set({ controlling: true, actionError: null });
    try {
      const res = await stopExpertProfile();
      const targetId = res.profile?.id ?? get().selectedProfileId;
      const bundle = await fetchExpertProfilesBundle(targetId);
      if (myEpoch !== requestEpoch) {
        return;
      }
      set({
        liveHeader: bundle.live,
        profiles: bundle.profiles,
        selectedProfileId: bundle.selected?.id ?? null,
        selectedProfile: bundle.selected,
        prevSelectedProfile: null,
        driftPct: null,
        driftConverged: false,
        controlling: false,
        actionError: null,
      });
    } catch (err) {
      if (myEpoch !== requestEpoch) {
        return;
      }
      const message =
        err instanceof Error ? err.message : "Failed to stop recording";
      toast.error(message);
      set({ controlling: false, actionError: message });
    }
  },

  renameProfile: async (profileId, name) => {
    requestEpoch += 1;
    const myEpoch = requestEpoch;
    set({ controlling: true, actionError: null });
    try {
      const updated = await renameExpertProfile(profileId, name);
      const bundle = await fetchExpertProfilesBundle(
        get().selectedProfileId ?? updated.id,
      );
      if (myEpoch !== requestEpoch) {
        return true;
      }
      set({
        liveHeader: bundle.live,
        profiles: bundle.profiles,
        selectedProfileId: bundle.selected?.id ?? updated.id,
        selectedProfile:
          bundle.selected?.id === updated.id ? updated : bundle.selected,
        controlling: false,
        actionError: null,
      });
      return true;
    } catch (err) {
      if (myEpoch !== requestEpoch) {
        return false;
      }
      const message =
        err instanceof Error ? err.message : "Failed to rename profile";
      toast.error(message);
      set({ controlling: false, actionError: message });
      return false;
    }
  },

  deleteProfile: async (profileId) => {
    requestEpoch += 1;
    const myEpoch = requestEpoch;
    set({ controlling: true, actionError: null });
    try {
      await deleteExpertProfile(profileId);
      const prevSelected = get().selectedProfileId;
      const nextHint = prevSelected === profileId ? null : prevSelected;
      const bundle = await fetchExpertProfilesBundle(nextHint);
      if (myEpoch !== requestEpoch) {
        return true;
      }
      set({
        liveHeader: bundle.live,
        profiles: bundle.profiles,
        selectedProfileId: bundle.selected?.id ?? null,
        selectedProfile: bundle.selected,
        prevSelectedProfile: null,
        driftPct: null,
        driftConverged: false,
        selectedLayerIdx:
          prevSelected === profileId ? null : get().selectedLayerIdx,
        controlling: false,
        actionError: null,
      });
      return true;
    } catch (err) {
      if (myEpoch !== requestEpoch) {
        return false;
      }
      const message =
        err instanceof Error ? err.message : "Failed to delete profile";
      toast.error(message);
      set({ controlling: false, actionError: message });
      return false;
    }
  },

  importProfile: async (doc, options) => {
    requestEpoch += 1;
    const myEpoch = requestEpoch;
    set({ controlling: true, actionError: null });
    try {
      const imported = await importExpertProfile(doc, options);
      const bundle = await fetchExpertProfilesBundle(imported.id);
      if (myEpoch !== requestEpoch) {
        return imported;
      }
      set((state) => ({
        mode: "profiles",
        liveHeader: bundle.live,
        profiles: bundle.profiles,
        selectedProfileId: imported.id,
        selectedProfile: bundle.selected ?? imported,
        prevSelectedProfile: null,
        driftPct: null,
        driftConverged: false,
        metric: resolveMetricForSnapshot(
          imported,
          state.metric,
          state.selectedProfileId,
        ),
        selectedLayerIdx: null,
        controlling: false,
        actionError: null,
      }));
      toast.success(
        options?.mergeIntoId
          ? `Merged into "${imported.name}"`
          : `Imported "${imported.name}"`,
      );
      return imported;
    } catch (err) {
      if (myEpoch !== requestEpoch) {
        return null;
      }
      const message =
        err instanceof Error ? err.message : "Failed to import profile JSON";
      toast.error(message);
      set({ controlling: false, actionError: message });
      return null;
    }
  },

  exportProfile: async (profileId) => {
    set({ exporting: true, actionError: null });
    try {
      const filename = await downloadExpertProfile(profileId);
      set({ exporting: false });
      return filename;
    } catch (err) {
      const message =
        err instanceof Error
          ? err.message
          : "Failed to download expert profile";
      toast.error(message);
      set({ exporting: false, actionError: message });
      return null;
    }
  },
}));

export function useExpertStatsPolling(active: boolean, paused: boolean): void {
  const mode = useExpertsStore((s) => s.mode);
  useEffect(() => {
    if (!active) {
      return;
    }
    if (paused) {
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
      const st = useExpertsStore.getState();
      const isRec =
        st.mode === "profiles"
          ? Boolean(st.liveHeader?.recording)
          : Boolean(st.snapshot?.status === "ok" && st.snapshot.recording);
      const delay = isRec ? RECORDING_POLL_MS : IDLE_POLL_MS;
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
  }, [active, paused, mode]);
}
