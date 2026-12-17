// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import { Checkbox } from "@/components/ui/checkbox";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { InfoHint } from "@/components/ui/info-hint";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { PauseIcon } from "@/lib/media-control-icons";
import { useTimeFormat, withTimeFormat } from "@/lib/time-format";
import { cn } from "@/lib/utils";
import {
  Delete02Icon,
  Download01Icon,
  MoreHorizontalIcon,
  PencilEdit02Icon,
  PlusSignIcon,
  Refresh01Icon,
  Upload01Icon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  type ChangeEvent,
  type ReactElement,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { toast } from "sonner";
import { ExpertHistogram } from "./expert-histogram";
import { GlobalPruneCard } from "./expert-prune-summary";
import {
  type ExpertMetric,
  type ExpertModelInfo,
  type ExpertPhase,
  type ExpertsViewMode,
  computeGlobalPrunePreview,
  formatDurationS,
  parseExpertProfileJson,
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

function formatProfileTimestamp(iso: string | null | undefined): string | null {
  if (!iso) {
    return null;
  }
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) {
    return null;
  }
  return d.toLocaleString(
    [],
    withTimeFormat({
      month: "short",
      day: "numeric",
      hour: "numeric",
      minute: "2-digit",
    }),
  );
}

export function MonitorExperts({
  pagePaused,
}: {
  pagePaused: boolean;
}): ReactElement {
  useExpertStatsPolling(true, pagePaused);
  useTimeFormat();

  const mode = useExpertsStore((s) => s.mode);
  const snapshot = useExpertsStore((s) => s.snapshot);
  const liveHeader = useExpertsStore((s) => s.liveHeader);
  const profiles = useExpertsStore((s) => s.profiles);
  const selectedProfileId = useExpertsStore((s) => s.selectedProfileId);
  const selectedProfile = useExpertsStore((s) => s.selectedProfile);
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

  const setMode = useExpertsStore((s) => s.setMode);
  const setPhase = useExpertsStore((s) => s.setPhase);
  const setMetric = useExpertsStore((s) => s.setMetric);
  const setPrunePreviewPct = useExpertsStore((s) => s.setPrunePreviewPct);
  const setSelectedLayerIdx = useExpertsStore((s) => s.setSelectedLayerIdx);
  const setSortBySaliency = useExpertsStore((s) => s.setSortBySaliency);
  const refresh = useExpertsStore((s) => s.refresh);
  const control = useExpertsStore((s) => s.control);
  const selectProfile = useExpertsStore((s) => s.selectProfile);
  const startNewProfile = useExpertsStore((s) => s.startNewProfile);
  const resumeProfile = useExpertsStore((s) => s.resumeProfile);
  const stopProfileRecording = useExpertsStore((s) => s.stopProfileRecording);
  const renameProfile = useExpertsStore((s) => s.renameProfile);
  const deleteProfile = useExpertsStore((s) => s.deleteProfile);
  const importProfile = useExpertsStore((s) => s.importProfile);
  const exportProfile = useExpertsStore((s) => s.exportProfile);

  const [collectNorms, setCollectNorms] = useState(false);
  const [newProfileName, setNewProfileName] = useState("");
  const [newProfileNorms, setNewProfileNorms] = useState(false);
  const [creatingNew, setCreatingNew] = useState(false);
  const [renamingId, setRenamingId] = useState<string | null>(null);
  const [renameDraft, setRenameDraft] = useState("");
  const [deleteTarget, setDeleteTarget] = useState<{
    id: string;
    name: string;
  } | null>(null);
  const [exportedFile, setExportedFile] = useState<string | null>(null);
  const [mergeTargetId, setMergeTargetId] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const sessionId = snapshot?.session_id ?? null;
  const serverNormsEnabled = Boolean(snapshot?.norms_enabled);

  useEffect(() => {
    if (
      snapshot?.status === "ok" &&
      (snapshot.recording ||
        snapshot.tokens.prefill + snapshot.tokens.decode > 0)
    ) {
      setCollectNorms(Boolean(snapshot.norms_enabled));
    }
  }, [sessionId, serverNormsEnabled, snapshot]);

  // Clear ephemeral banners/edit state whenever inspected profile or mode switches.
  useEffect(() => {
    setExportedFile(null);
    setRenamingId(null);
  }, [mode, selectedProfileId]);

  const activeData: typeof snapshot =
    mode === "profiles" ? selectedProfile : snapshot;

  const normsEnabled =
    activeData?.status === "ok" && Boolean(activeData.norms_enabled);
  const effectiveMetric: ExpertMetric =
    !normsEnabled && metric === "reap_saliency" ? "activations" : metric;

  const summary = useMemo(() => {
    if (!activeData || activeData.status !== "ok") {
      return summarizeExperts([], phase, effectiveMetric, {
        prefill: 0,
        decode: 0,
      });
    }
    return summarizeExperts(
      activeData.layers,
      phase,
      effectiveMetric,
      activeData.tokens,
    );
  }, [activeData, phase, effectiveMetric]);

  const globalPreview = useMemo(() => {
    if (!activeData || activeData.status !== "ok") {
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
      activeData.layers,
      phase,
      effectiveMetric,
      prunePreviewPct,
      activeData.model,
      normsEnabled,
    );
  }, [activeData, phase, effectiveMetric, prunePreviewPct, normsEnabled]);

  const selectedLayer = useMemo(() => {
    if (
      !activeData ||
      activeData.status !== "ok" ||
      activeData.layers.length === 0
    ) {
      return null;
    }
    if (selectedLayerIdx !== null) {
      const pinned = activeData.layers.find(
        (layer) => layer.layer_idx === selectedLayerIdx,
      );
      if (pinned) {
        return pinned;
      }
    }
    if (globalPreview.worstLayerIdx !== null) {
      const worst = activeData.layers.find(
        (layer) => layer.layer_idx === globalPreview.worstLayerIdx,
      );
      if (worst) {
        return worst;
      }
    }
    return activeData.layers[0] ?? null;
  }, [activeData, selectedLayerIdx, globalPreview.worstLayerIdx]);

  const modeOptions = useMemo(
    () => [
      {
        value: "live" as const,
        label: "Live session",
        badge:
          snapshot?.status === "ok" &&
          snapshot.recording &&
          !liveHeader?.active_profile_id ? (
            <LiveDot tone="live" />
          ) : undefined,
      },
      {
        value: "profiles" as const,
        label:
          profiles.length > 0
            ? `Saved profiles (${profiles.length})`
            : "Saved profiles",
        badge: liveHeader?.active_profile_id ? (
          <LiveDot tone="live" />
        ) : undefined,
      },
    ],
    [snapshot, liveHeader?.active_profile_id, profiles.length],
  );

  const triggerJsonPicker = (targetProfileId: string | null) => {
    setMergeTargetId(targetProfileId);
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
      fileInputRef.current.click();
    }
  };

  const handleFileChange = async (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (!file) {
      return;
    }
    try {
      const text = await file.text();
      const doc = parseExpertProfileJson(text);
      const baseName = file.name.replace(/\.json$/i, "");
      await importProfile(doc, {
        name: mergeTargetId ? null : baseName,
        mergeIntoId: mergeTargetId,
      });
    } catch (err) {
      toast.error(
        err instanceof Error ? err.message : "Could not read profile JSON file",
      );
    } finally {
      setMergeTargetId(null);
    }
  };

  if (!initialLoaded && loading) {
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
          Querying active llama-server counters and saved profiles.
        </p>
      </section>
    );
  }

  const metricOptions = normsEnabled
    ? METRIC_OPTIONS_WITH_REAP
    : METRIC_OPTIONS_NO_REAP;
  const visibleError = actionError ?? pollError;
  const liveReady =
    mode === "profiles"
      ? liveHeader?.status === "ok"
      : snapshot?.status === "ok";
  const liveHasTokens =
    snapshot?.status === "ok" &&
    snapshot.tokens.prefill + snapshot.tokens.decode > 0;
  const liveNormsLocked =
    Boolean(snapshot?.recording) || controlling || liveHasTokens;

  const handleCommitRename = async () => {
    if (!renamingId) {
      return;
    }
    const trimmed = renameDraft.trim();
    if (!trimmed) {
      setRenamingId(null);
      return;
    }
    const ok = await renameProfile(renamingId, trimmed);
    if (ok) {
      setRenamingId(null);
    }
  };

  return (
    <div className="flex flex-col gap-4">
      <input
        ref={fileInputRef}
        type="file"
        accept=".json,application/json"
        className="hidden"
        onChange={(e) => void handleFileChange(e)}
      />

      <section
        aria-label="Expert telemetry controls"
        className={cn(SURFACE, "flex flex-col overflow-hidden")}
      >
        <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3">
          <MonitorSegmented
            legend="Telemetry source"
            size="sm"
            value={mode}
            options={modeOptions}
            onChange={(next: ExpertsViewMode) => setMode(next)}
          />

          <div className="flex flex-wrap items-center gap-2">
            {mode === "profiles" && (
              <>
                <button
                  type="button"
                  disabled={controlling}
                  onClick={() => triggerJsonPicker(null)}
                  className="inline-flex h-8 items-center gap-1.5 rounded-full border border-border/70 px-3 text-ui-12 font-medium text-foreground transition-colors hover:bg-muted/60 disabled:opacity-45"
                >
                  <HugeiconsIcon
                    icon={Upload01Icon}
                    size={14}
                    strokeWidth={1.8}
                  />
                  Import JSON
                </button>
                {liveReady && !liveHeader?.active_profile_id && (
                  <button
                    type="button"
                    disabled={controlling}
                    onClick={() => setCreatingNew((v) => !v)}
                    className="inline-flex h-8 items-center gap-1.5 rounded-full bg-primary px-3.5 text-ui-12 font-medium text-primary-foreground transition-colors hover:bg-primary/90 disabled:opacity-50"
                  >
                    <HugeiconsIcon
                      icon={PlusSignIcon}
                      size={14}
                      strokeWidth={1.9}
                    />
                    New profile
                  </button>
                )}
                {liveHeader?.active_profile_id && (
                  <button
                    type="button"
                    disabled={controlling}
                    onClick={() => void stopProfileRecording()}
                    className="inline-flex h-8 items-center gap-1.5 rounded-full border border-amber-500/40 bg-amber-500/15 px-3.5 text-ui-12 font-medium text-amber-700 transition-colors hover:bg-amber-500/25 disabled:opacity-50 dark:text-amber-300"
                  >
                    <HugeiconsIcon
                      icon={PauseIcon}
                      size={14}
                      strokeWidth={1.9}
                    />
                    Stop & save
                  </button>
                )}
              </>
            )}

            {mode === "live" && snapshot?.status === "ok" && (
              <>
                <button
                  type="button"
                  disabled={controlling}
                  onClick={() => {
                    setExportedFile(null);
                    if (snapshot.recording) {
                      void control("pause");
                    } else {
                      void control("start", collectNorms);
                    }
                  }}
                  className={cn(
                    "inline-flex h-8 items-center gap-1.5 rounded-full px-3.5 text-ui-12 font-medium transition-colors disabled:opacity-50",
                    snapshot.recording
                      ? "border border-amber-500/40 bg-amber-500/15 text-amber-700 hover:bg-amber-500/25 dark:text-amber-300"
                      : "bg-primary text-primary-foreground hover:bg-primary/90",
                  )}
                >
                  <HugeiconsIcon
                    icon={snapshot.recording ? PauseIcon : PlayIcon}
                    size={14}
                    strokeWidth={1.9}
                  />
                  {snapshot.recording ? "Pause recording" : "Start recording"}
                </button>

                <div
                  className={cn(
                    "inline-flex h-8 select-none items-center gap-2 rounded-full border border-border/60 px-3 text-ui-11 font-medium transition-colors",
                    liveNormsLocked ? "opacity-75" : "hover:bg-muted/50",
                  )}
                >
                  <Checkbox
                    id="experts-compute-reap"
                    checked={
                      snapshot.recording || liveHasTokens
                        ? Boolean(snapshot.norms_enabled)
                        : collectNorms
                    }
                    disabled={liveNormsLocked}
                    onCheckedChange={(checked) =>
                      setCollectNorms(checked === true)
                    }
                    className="after:hidden"
                  />
                  <label
                    htmlFor="experts-compute-reap"
                    className={cn(
                      "text-foreground",
                      liveNormsLocked ? "cursor-not-allowed" : "cursor-pointer",
                    )}
                  >
                    Compute REAP saliency
                  </label>
                  <InfoHint>
                    {liveHasTokens && !snapshot.recording
                      ? "Reset current counts before toggling REAP saliency so per-expert averages stay consistent."
                      : "Scores each expert by router weight × output norm (~2–5% slower generation while recording)."}
                  </InfoHint>
                </div>

                <button
                  type="button"
                  disabled={controlling || !liveHasTokens}
                  onClick={() => {
                    setExportedFile(null);
                    void control("reset");
                  }}
                  className="inline-flex h-8 items-center gap-1.5 rounded-full border border-border/70 px-3 text-ui-12 font-medium text-foreground transition-colors hover:bg-muted/60 disabled:opacity-45"
                >
                  <HugeiconsIcon
                    icon={Refresh01Icon}
                    size={14}
                    strokeWidth={1.8}
                  />
                  Reset
                </button>

                <button
                  type="button"
                  disabled={exporting || !liveHasTokens}
                  title={
                    liveHasTokens
                      ? "Download portable expert telemetry JSON (schema v1.0)"
                      : "Record expert selections before downloading a profile"
                  }
                  onClick={async () => {
                    const name = await exportProfile();
                    if (name) {
                      setExportedFile(name);
                    }
                  }}
                  className="inline-flex h-8 items-center gap-1.5 rounded-full border border-border/70 px-3 text-ui-12 font-medium text-foreground transition-colors hover:bg-muted/60 disabled:opacity-45"
                >
                  <HugeiconsIcon
                    icon={Download01Icon}
                    size={14}
                    strokeWidth={1.8}
                  />
                  {exporting ? "Downloading…" : "Download JSON"}
                </button>
              </>
            )}
          </div>
        </div>

        {mode === "profiles" && creatingNew && liveReady && (
          <div
            className={cn(
              "flex flex-wrap items-center gap-2.5 border-t px-4 py-2.5",
              DIVIDER,
            )}
          >
            <input
              type="text"
              value={newProfileName}
              onChange={(e) => setNewProfileName(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Escape") {
                  setCreatingNew(false);
                } else if (e.key === "Enter") {
                  void startNewProfile(
                    newProfileName || null,
                    newProfileNorms,
                  ).then((ok) => {
                    if (ok) {
                      setNewProfileName("");
                      setCreatingNew(false);
                    }
                  });
                }
              }}
              placeholder="Profile name (e.g. Coding & tool use)"
              maxLength={120}
              className="h-8 min-w-0 flex-1 rounded-full border border-border/70 bg-transparent px-3 text-ui-12 text-foreground outline-none focus-visible:ring-1 focus-visible:ring-ring"
            />
            <div className="inline-flex h-8 select-none items-center gap-2 rounded-full border border-border/60 px-3 text-ui-11 font-medium text-foreground hover:bg-muted/50">
              <Checkbox
                id="experts-new-profile-reap"
                checked={newProfileNorms}
                onCheckedChange={(checked) =>
                  setNewProfileNorms(checked === true)
                }
                className="after:hidden"
              />
              <label
                htmlFor="experts-new-profile-reap"
                className="cursor-pointer text-foreground"
              >
                Compute REAP saliency
              </label>
              <InfoHint>
                Scores each expert by router weight × output norm (~2–5% slower
                generation while recording; fixed when the profile is created).
              </InfoHint>
            </div>
            <button
              type="button"
              disabled={controlling}
              onClick={() => {
                void startNewProfile(
                  newProfileName || null,
                  newProfileNorms,
                ).then((ok) => {
                  if (ok) {
                    setNewProfileName("");
                    setCreatingNew(false);
                  }
                });
              }}
              className="inline-flex h-8 items-center gap-1.5 rounded-full bg-primary px-3.5 text-ui-12 font-medium text-primary-foreground transition-colors hover:bg-primary/90 disabled:opacity-50"
            >
              <HugeiconsIcon icon={PlayIcon} size={13} strokeWidth={1.9} />
              Start recording
            </button>
            <button
              type="button"
              onClick={() => setCreatingNew(false)}
              className="inline-flex h-8 items-center rounded-full border border-border/60 px-3 text-ui-12 text-muted-foreground hover:text-foreground"
            >
              Cancel
            </button>
          </div>
        )}

        {mode === "profiles" && profiles.length > 0 && selectedProfile && (
          <div
            className={cn(
              "flex flex-wrap items-center justify-between gap-2.5 border-t px-4 py-2.5",
              DIVIDER,
            )}
          >
            <div className="flex min-w-0 flex-1 flex-wrap items-center gap-2">
              {renamingId === selectedProfile.id ? (
                <form
                  className="flex min-w-0 flex-1 items-center gap-2"
                  onSubmit={(e) => {
                    e.preventDefault();
                    void handleCommitRename();
                  }}
                >
                  <input
                    type="text"
                    value={renameDraft}
                    onChange={(e) => setRenameDraft(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Escape") {
                        setRenamingId(null);
                      }
                    }}
                    maxLength={120}
                    className="h-8 min-w-0 flex-1 max-w-64 rounded-full border border-border/70 bg-transparent px-3 text-ui-12 text-foreground outline-none focus-visible:ring-1 focus-visible:ring-ring"
                  />
                  <button
                    type="submit"
                    disabled={controlling}
                    className="inline-flex h-7 items-center rounded-full bg-primary px-3 text-ui-11 font-medium text-primary-foreground"
                  >
                    Save
                  </button>
                  <button
                    type="button"
                    onClick={() => setRenamingId(null)}
                    className="inline-flex h-7 items-center rounded-full border border-border/60 px-2.5 text-ui-11 text-muted-foreground"
                  >
                    Cancel
                  </button>
                </form>
              ) : (
                <Select
                  value={selectedProfile.id}
                  onValueChange={(id) => void selectProfile(id)}
                >
                  <SelectTrigger
                    size="sm"
                    className="h-8 max-w-80 min-w-44 rounded-full px-3 text-ui-12 font-medium"
                    aria-label="Selected saved expert profile"
                  >
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {profiles.map((prof) => (
                      <SelectItem
                        key={prof.id}
                        value={prof.id}
                        className="text-ui-12"
                      >
                        {prof.name}
                        {prof.is_recording ? " · Recording" : ""} (
                        {formatTokens(
                          prof.tokens.prefill + prof.tokens.decode,
                        )}{" "}
                        tok)
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              )}

              {!selectedProfile.is_recording &&
                selectedProfile.compatible_with_active_model &&
                liveReady && (
                  <button
                    type="button"
                    disabled={controlling}
                    onClick={() => void resumeProfile(selectedProfile.id)}
                    className="inline-flex h-8 items-center gap-1.5 rounded-full border border-border/70 px-3 text-ui-12 font-medium text-foreground transition-colors hover:bg-muted/60 disabled:opacity-45"
                  >
                    <HugeiconsIcon
                      icon={PlayIcon}
                      size={13}
                      strokeWidth={1.9}
                    />
                    Resume
                  </button>
                )}

              <DropdownMenu>
                <DropdownMenuTrigger asChild>
                  <button
                    type="button"
                    aria-label="Profile actions"
                    className="inline-flex size-8 items-center justify-center rounded-full border border-border/60 text-muted-foreground transition-colors hover:bg-muted/60 hover:text-foreground"
                  >
                    <HugeiconsIcon
                      icon={MoreHorizontalIcon}
                      size={16}
                      strokeWidth={1.8}
                    />
                  </button>
                </DropdownMenuTrigger>
                <DropdownMenuContent align="start">
                  <DropdownMenuItem
                    onSelect={() => {
                      setRenameDraft(selectedProfile.name);
                      setRenamingId(selectedProfile.id);
                    }}
                  >
                    <HugeiconsIcon icon={PencilEdit02Icon} size={14} />
                    Rename profile
                  </DropdownMenuItem>
                  <DropdownMenuItem
                    disabled={selectedProfile.is_recording}
                    onSelect={() => triggerJsonPicker(selectedProfile.id)}
                  >
                    <HugeiconsIcon icon={Upload01Icon} size={14} />
                    Merge JSON into profile…
                  </DropdownMenuItem>
                  <DropdownMenuItem
                    onSelect={() => {
                      void exportProfile(selectedProfile.id).then((name) => {
                        if (name) {
                          setExportedFile(name);
                        }
                      });
                    }}
                  >
                    <HugeiconsIcon icon={Download01Icon} size={14} />
                    Download JSON
                  </DropdownMenuItem>
                  <DropdownMenuSeparator />
                  <DropdownMenuItem
                    className="text-destructive focus:text-destructive"
                    onSelect={() =>
                      setDeleteTarget({
                        id: selectedProfile.id,
                        name: selectedProfile.name,
                      })
                    }
                  >
                    <HugeiconsIcon icon={Delete02Icon} size={14} />
                    Delete profile
                  </DropdownMenuItem>
                </DropdownMenuContent>
              </DropdownMenu>
            </div>

            <div className="flex flex-wrap items-center gap-2.5 text-ui-11 text-muted-foreground">
              {!selectedProfile.compatible_with_active_model &&
                (selectedProfile.model?.model_id ||
                  selectedProfile.model?.name) && (
                  <span
                    className="inline-flex max-w-72 items-center truncate rounded-full border border-amber-500/40 bg-amber-500/10 px-2.5 py-0.5 text-amber-700 dark:text-amber-300"
                    title="Load this MoE model on llama.cpp to resume recording into this profile"
                  >
                    Recorded on{" "}
                    {selectedProfile.model?.model_id ??
                      selectedProfile.model?.name}
                  </span>
                )}
              {selectedProfile.compatible_with_active_model &&
                selectedProfile.model?.model_id && (
                  <span className="max-w-72 truncate text-foreground">
                    {selectedProfile.model.model_id}
                  </span>
                )}
              <span className="inline-flex items-center gap-1.5 rounded-full border border-border/60 px-2.5 py-0.5 font-medium text-foreground">
                <LiveDot
                  tone={
                    selectedProfile.is_recording
                      ? pagePaused
                        ? "warn"
                        : "live"
                      : "idle"
                  }
                />
                {selectedProfile.is_recording ? "Recording" : "Saved"}
              </span>
              <span className="tabular-nums">
                {formatDurationS(selectedProfile.recording_duration_s)}
              </span>
              <span className="tabular-nums">
                {formatTokens(selectedProfile.tokens.decode)} generated ·{" "}
                {formatTokens(selectedProfile.tokens.prefill)} prompt
              </span>
              {formatProfileTimestamp(selectedProfile.updated_at) && (
                <span className="tabular-nums">
                  {formatProfileTimestamp(selectedProfile.updated_at)}
                </span>
              )}
            </div>
          </div>
        )}

        {activeData?.status === "ok" && (
          <>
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
                      Enable &ldquo;Compute REAP saliency&rdquo; before starting
                      a recording to rank experts by router weight × output
                      norm.
                    </InfoHint>
                  </span>
                )}
              </div>

              <div className="flex flex-wrap items-center gap-2.5 text-ui-11 text-muted-foreground">
                {mode === "live" && (
                  <>
                    <span className="inline-flex items-center gap-1.5 rounded-full border border-border/60 px-2.5 py-0.5 font-medium text-foreground">
                      <LiveDot
                        tone={
                          activeData.recording
                            ? pagePaused
                              ? "warn"
                              : "live"
                            : "idle"
                        }
                      />
                      {activeData.recording
                        ? pagePaused
                          ? "Recording (display paused)"
                          : "Recording"
                        : "Paused (0% overhead)"}
                    </span>
                    <span className="tabular-nums">
                      {formatDurationS(activeData.recording_duration_s)}
                    </span>
                    <span className="tabular-nums">
                      {formatTokens(activeData.tokens.decode)} generated ·{" "}
                      {formatTokens(activeData.tokens.prefill)} prompt
                    </span>
                    {activeData.model?.model_id && (
                      <span className="max-w-72 truncate text-foreground">
                        {activeData.model.model_id}
                      </span>
                    )}
                  </>
                )}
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
                {formatGeometry(activeData.model) && (
                  <span
                    className="tabular-nums"
                    title={
                      activeData.model?.architecture
                        ? `GGUF architecture: ${activeData.model.architecture}`
                        : undefined
                    }
                  >
                    {formatGeometry(activeData.model)}
                  </span>
                )}
              </div>
            </div>
          </>
        )}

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
                Downloaded {exportedFile}
              </span>
            )}
          </div>
        )}
      </section>

      {mode === "profiles" && profiles.length === 0 ? (
        <section
          className={cn(
            SURFACE,
            "flex min-h-56 flex-col items-center justify-center gap-3 p-8 text-center",
          )}
        >
          <div className="flex max-w-md flex-col gap-1.5">
            <h2 className="font-heading text-ui-16 font-semibold text-foreground">
              No saved expert profiles yet
            </h2>
            <p className="text-ui-12 leading-relaxed text-muted-foreground">
              {liveReady
                ? "Start a named profile recording above to accumulate MoE routing selections across sessions, or import a portable Profile v1.0 JSON file."
                : "Import a portable Profile v1.0 JSON file to inspect MoE expert distributions and REAP pruning impact offline."}
            </p>
          </div>
        </section>
      ) : !activeData || activeData.status !== "ok" ? (
        <section
          className={cn(
            SURFACE,
            "flex min-h-60 flex-col items-center justify-center gap-3 p-8 text-center",
          )}
        >
          <div className="flex max-w-md flex-col gap-1.5">
            <h2 className="font-heading text-ui-16 font-semibold text-foreground">
              {STATUS_TITLES[activeData?.status ?? "unavailable"] ??
                "Expert telemetry unavailable"}
            </h2>
            <p className="text-ui-12 leading-relaxed text-muted-foreground">
              {activeData?.reason ??
                pollError ??
                "Load an MoE GGUF model on the llama.cpp backend to inspect live expert routing."}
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
      ) : (
        <>
          <GlobalPruneCard
            layers={activeData.layers}
            model={activeData.model}
            preview={globalPreview}
            summary={summary}
            phase={phase}
            prunePreviewPct={prunePreviewPct}
            normsEnabled={normsEnabled}
            isRecording={activeData.recording}
            onPrunePreviewChange={setPrunePreviewPct}
          />

          {selectedLayer && (
            <ExpertHistogram
              layers={activeData.layers}
              model={activeData.model}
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
        </>
      )}

      <AlertDialog
        open={deleteTarget !== null}
        onOpenChange={(open) => {
          if (!open) {
            setDeleteTarget(null);
          }
        }}
      >
        <AlertDialogContent size="sm">
          <AlertDialogHeader>
            <AlertDialogTitle>Delete expert profile?</AlertDialogTitle>
            <AlertDialogDescription>
              &ldquo;{deleteTarget?.name}&rdquo; and its recorded expert routing
              counts will be permanently removed from your account.
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>Cancel</AlertDialogCancel>
            <AlertDialogAction
              onClick={() => {
                if (deleteTarget) {
                  const id = deleteTarget.id;
                  setDeleteTarget(null);
                  void deleteProfile(id);
                }
              }}
            >
              Delete
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </div>
  );
}
