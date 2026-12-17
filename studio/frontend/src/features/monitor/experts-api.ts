// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { downloadFile, isDownloadCancelled } from "@/lib/native-files";
import type {
  ExpertControlAction,
  ExpertProfileDetail,
  ExpertProfilesBundleResponse,
  ExpertStatsResponse,
} from "./experts-metrics";

const REQUEST_TIMEOUT_MS = 10_000;

async function readErrorDetail(response: Response): Promise<string> {
  try {
    const body = (await response.json()) as { detail?: unknown };
    if (typeof body.detail === "string" && body.detail.trim()) {
      return body.detail;
    }
  } catch {
    // Fall back to HTTP status string.
  }
  return `HTTP ${response.status}`;
}

export async function fetchExpertStats(): Promise<ExpertStatsResponse> {
  const response = await authFetch("/api/inference/experts", {
    signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
  });
  if (!response.ok) {
    throw new Error(await readErrorDetail(response));
  }
  return (await response.json()) as ExpertStatsResponse;
}

export async function controlExpertStats(
  action: ExpertControlAction,
  norms?: boolean,
): Promise<ExpertStatsResponse> {
  const payload: { action: ExpertControlAction; norms?: boolean } = { action };
  if (typeof norms === "boolean") {
    payload.norms = norms;
  }
  const response = await authFetch("/api/inference/experts/control", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
  });
  if (!response.ok) {
    throw new Error(await readErrorDetail(response));
  }
  return (await response.json()) as ExpertStatsResponse;
}

export async function fetchExpertProfilesBundle(
  selectedId?: string | null,
): Promise<ExpertProfilesBundleResponse> {
  const query = selectedId
    ? `?selected_id=${encodeURIComponent(selectedId)}`
    : "";
  const response = await authFetch(`/api/inference/experts/profiles${query}`, {
    signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
  });
  if (!response.ok) {
    throw new Error(await readErrorDetail(response));
  }
  return (await response.json()) as ExpertProfilesBundleResponse;
}

export async function fetchExpertProfileDetail(
  profileId: string,
): Promise<ExpertProfileDetail> {
  const response = await authFetch(
    `/api/inference/experts/profiles/${encodeURIComponent(profileId)}`,
    {
      signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
    },
  );
  if (!response.ok) {
    throw new Error(await readErrorDetail(response));
  }
  return (await response.json()) as ExpertProfileDetail;
}

export async function startExpertProfile(
  name: string | null,
  norms: boolean,
): Promise<ExpertProfileDetail> {
  const response = await authFetch("/api/inference/experts/profiles/start", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name: name?.trim() || null, norms }),
    signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
  });
  if (!response.ok) {
    throw new Error(await readErrorDetail(response));
  }
  return (await response.json()) as ExpertProfileDetail;
}

export async function stopExpertProfile(): Promise<{
  stopped: boolean;
  profile: ExpertProfileDetail | null;
}> {
  const response = await authFetch("/api/inference/experts/profiles/stop", {
    method: "POST",
    signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
  });
  if (!response.ok) {
    throw new Error(await readErrorDetail(response));
  }
  return (await response.json()) as {
    stopped: boolean;
    profile: ExpertProfileDetail | null;
  };
}

export async function resumeExpertProfile(
  profileId: string,
): Promise<ExpertProfileDetail> {
  const response = await authFetch(
    `/api/inference/experts/profiles/${encodeURIComponent(profileId)}/resume`,
    {
      method: "POST",
      signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
    },
  );
  if (!response.ok) {
    throw new Error(await readErrorDetail(response));
  }
  return (await response.json()) as ExpertProfileDetail;
}

export async function renameExpertProfile(
  profileId: string,
  name: string,
): Promise<ExpertProfileDetail> {
  const response = await authFetch(
    `/api/inference/experts/profiles/${encodeURIComponent(profileId)}`,
    {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name }),
      signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
    },
  );
  if (!response.ok) {
    throw new Error(await readErrorDetail(response));
  }
  return (await response.json()) as ExpertProfileDetail;
}

export async function deleteExpertProfile(profileId: string): Promise<void> {
  const response = await authFetch(
    `/api/inference/experts/profiles/${encodeURIComponent(profileId)}`,
    {
      method: "DELETE",
      signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
    },
  );
  if (!response.ok) {
    throw new Error(await readErrorDetail(response));
  }
}

export async function importExpertProfile(
  profile: Record<string, unknown>,
  options?: { name?: string | null; mergeIntoId?: string | null },
): Promise<ExpertProfileDetail> {
  const response = await authFetch("/api/inference/experts/profiles/import", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      profile,
      name: options?.name?.trim() || null,
      merge_into_id: options?.mergeIntoId ?? null,
    }),
    signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
  });
  if (!response.ok) {
    throw new Error(await readErrorDetail(response));
  }
  return (await response.json()) as ExpertProfileDetail;
}

function filenameFromDisposition(header: string | null): string {
  if (header) {
    const match = /filename="([^"]+)"/i.exec(header);
    if (match?.[1]) {
      return match[1];
    }
  }
  return "expert-profile.json";
}

/** Downloads a JSON Profile v1.0 via native-files (Tauri save dialog or browser download). Returns null if cancelled. */
export async function downloadExpertProfile(
  profileId?: string,
): Promise<string | null> {
  const endpoint = profileId
    ? `/api/inference/experts/profiles/${encodeURIComponent(profileId)}/export`
    : "/api/inference/experts/export";
  const response = await authFetch(endpoint, {
    signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
  });
  if (!response.ok) {
    throw new Error(await readErrorDetail(response));
  }
  const defaultName = filenameFromDisposition(
    response.headers.get("content-disposition"),
  );
  const blob = await response.blob();
  try {
    const chosen = await downloadFile(blob, defaultName, "application/json");
    return chosen ?? defaultName;
  } catch (error) {
    if (isDownloadCancelled(error)) {
      return null;
    }
    throw error;
  }
}
