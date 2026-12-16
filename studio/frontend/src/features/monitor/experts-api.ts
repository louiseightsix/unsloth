// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { downloadFile, isDownloadCancelled } from "@/lib/native-files";
import type {
  ExpertControlAction,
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
export async function downloadExpertProfile(): Promise<string | null> {
  const response = await authFetch("/api/inference/experts/export", {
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
