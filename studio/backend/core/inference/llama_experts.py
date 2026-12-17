# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MoE expert activation telemetry client, session clock, and portable JSON Profile v1.0 export."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from dataclasses import dataclass
import datetime as _dt
import os
import re
import threading
import time
from typing import Any, Literal, Optional
import uuid

import httpx

from core.inference import llama_http
from core.inference.model_ids import display_model_name, public_model_id as clean_public_model_id
from loggers import get_logger

logger = get_logger(__name__)

SCHEMA_VERSION = "1.0"
REQUEST_TIMEOUT_S = 5.0
SNAPSHOT_TTL_S = 0.5
_MAX_TRACKED_SESSIONS = 32
_ENGINE_VERSION_TTL_S = 300.0

ExpertControlAction = Literal["start", "pause", "reset"]
ExpertStatus = Literal[
    "ok",
    "no_model",
    "not_moe",
    "unsupported_engine",
    "unsupported_binary",
    "unavailable",
]

_SAFE_SLUG_RE = re.compile(r"[^a-zA-Z0-9._-]+")
_HEX_BLOB_RE = re.compile(r"^[0-9a-f]{40,64}$")


@dataclass
class _ExpertSessionState:
    session_id: str
    started_at: Optional[str] = None
    accumulated_s: float = 0.0
    active_since: Optional[float] = None


_sessions_lock = threading.Lock()
_sessions: OrderedDict[tuple[int, int], _ExpertSessionState] = OrderedDict()

_cache_guard = threading.Lock()
_snapshot_cache: OrderedDict[tuple[int, int], tuple[float, dict[str, Any]]] = OrderedDict()
_inflight_locks: OrderedDict[tuple[int, int], asyncio.Lock] = OrderedDict()

_version_lock = threading.Lock()
_cached_engine_version: tuple[float, Optional[str]] = (0.0, None)


def _utc_now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sanitize_slug(raw: str) -> str:
    slug = _SAFE_SLUG_RE.sub("-", (raw or "").strip()).strip("-._")
    return slug[:80] or "moe-model"


def _backend_session_key(llama_backend: Any) -> tuple[int, int]:
    proc = getattr(llama_backend, "_process", None)
    proc_token = getattr(proc, "pid", None) or (id(proc) if proc is not None else 0)
    return (id(llama_backend), int(proc_token))


def _get_or_create_session(llama_backend: Any) -> _ExpertSessionState:
    key = _backend_session_key(llama_backend)
    with _sessions_lock:
        state = _sessions.get(key)
        if state is not None:
            _sessions.move_to_end(key)
            return state
        starts_recording = bool(getattr(llama_backend, "_expert_stats_record_on_start", False))
        state = _ExpertSessionState(
            session_id = uuid.uuid4().hex,
            started_at = _utc_now_iso() if starts_recording else None,
            accumulated_s = 0.0,
            active_since = time.monotonic() if starts_recording else None,
        )
        _sessions[key] = state
        while len(_sessions) > _MAX_TRACKED_SESSIONS:
            _sessions.popitem(last = False)
        return state


def reset_session_cache() -> None:
    """Clear tracked session clocks and cached snapshots (primarily for deterministic tests)."""
    global _cached_engine_version
    with _sessions_lock:
        _sessions.clear()
    with _cache_guard:
        _snapshot_cache.clear()
        _inflight_locks.clear()
    with _version_lock:
        _cached_engine_version = (0.0, None)


def invalidate_snapshot_cache(llama_backend: Any) -> None:
    key = _backend_session_key(llama_backend)
    with _cache_guard:
        _snapshot_cache.pop(key, None)


def _inflight_lock_for(key: tuple[int, int]) -> asyncio.Lock:
    with _cache_guard:
        lock = _inflight_locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            _inflight_locks[key] = lock
            while len(_inflight_locks) > _MAX_TRACKED_SESSIONS:
                _inflight_locks.popitem(last = False)
        else:
            _inflight_locks.move_to_end(key)
        return lock


def _sync_recording_clock(llama_backend: Any, recording: bool) -> tuple[str, Optional[str], float]:
    """Reconcile Studio's elapsed-recording timer with llama-server's live recording flag."""
    now = time.monotonic()
    state = _get_or_create_session(llama_backend)
    with _sessions_lock:
        if recording:
            if state.started_at is None:
                state.started_at = _utc_now_iso()
            if state.active_since is None:
                state.active_since = now
        elif state.active_since is not None:
            state.accumulated_s += max(0.0, now - state.active_since)
            state.active_since = None

        elapsed = state.accumulated_s
        if state.active_since is not None:
            elapsed += max(0.0, now - state.active_since)
        return state.session_id, state.started_at, round(elapsed, 2)


def _apply_control_clock(llama_backend: Any, action: ExpertControlAction, recording: bool) -> None:
    now = time.monotonic()
    state = _get_or_create_session(llama_backend)
    if action == "reset":
        with _sessions_lock:
            state.session_id = uuid.uuid4().hex
            state.accumulated_s = 0.0
            state.started_at = _utc_now_iso() if recording else None
            state.active_since = now if recording else None
        return
    _sync_recording_clock(llama_backend, recording)


def _basename_cross_platform(raw_path: str) -> str:
    return os.path.basename(raw_path.replace("\\", "/").rstrip("/"))


def _public_model_name(
    llama_backend: Any,
    public_model_id: Optional[str],
    raw_server_name: Optional[str] = None,
) -> str:
    """Return a path-free model display name (GGUF filename or public id, never an on-disk path)."""
    gguf_path = getattr(llama_backend, "_gguf_path", None)
    if isinstance(gguf_path, str) and gguf_path.strip():
        base = _basename_cross_platform(gguf_path.strip())
        # Resolved HF cache symlinks point at blobs/<sha256>; prefer the repo/variant identity instead.
        if base and not _HEX_BLOB_RE.match(base.lower()):
            return base
    if raw_server_name and "/" not in raw_server_name and "\\" not in raw_server_name and ":" not in raw_server_name:
        if not _HEX_BLOB_RE.match(raw_server_name.lower()):
            return raw_server_name
    if public_model_id:
        cleaned = clean_public_model_id(public_model_id)
        if cleaned:
            return cleaned
    if raw_server_name:
        base = _basename_cross_platform(raw_server_name)
        if base and not _HEX_BLOB_RE.match(base.lower()):
            return base
        shown = display_model_name(raw_server_name)
        if shown:
            return shown
    return "model"


def get_llama_engine_version() -> Optional[str]:
    """Read the installed llama.cpp version tag with a 5-minute TTL (safe off the event loop)."""
    global _cached_engine_version
    now = time.monotonic()
    with _version_lock:
        expires_at, cached = _cached_engine_version
        if now < expires_at:
            return cached
    try:
        from utils.llama_cpp_update import get_installed_llama_version  # noqa: WPS433

        ver = get_installed_llama_version()
        resolved = str(ver) if ver else None
    except Exception:
        resolved = None
    with _version_lock:
        _cached_engine_version = (time.monotonic() + _ENGINE_VERSION_TTL_S, resolved)
    return resolved


def _degraded_response(
    status: ExpertStatus,
    reason: str,
    *,
    model_id: Optional[str] = None,
    session_id: Optional[str] = None,
) -> dict[str, Any]:
    safe_model_id = clean_public_model_id(model_id) if model_id else None
    return {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "reason": reason,
        "session_id": session_id,
        "recording": False,
        "norms_enabled": False,
        "recording_started_at": None,
        "recording_duration_s": 0.0,
        "model": {"model_id": safe_model_id} if safe_model_id else None,
        "tokens": {"prefill": 0, "decode": 0},
        "layers": [],
    }


def resolve_llama_availability(
    *,
    llama_backend: Any,
    active_model: Optional[str],
    hidden: bool,
    other_engine_active: bool,
    shared_blocked: bool = False,
) -> Optional[dict[str, Any]]:
    """Return a degraded payload if live expert telemetry cannot be queried, else None."""
    if hidden:
        return _degraded_response("no_model", "No model is currently loaded.")

    if shared_blocked:
        return _degraded_response(
            "unavailable",
            "Expert telemetry is disabled while a model is shared across accounts.",
            model_id = active_model,
        )

    is_loaded = bool(getattr(llama_backend, "is_loaded", False))
    is_diffusion = bool(
        getattr(llama_backend, "is_diffusion", False)
        or getattr(llama_backend, "_is_diffusion", False)
    )

    if is_loaded and is_diffusion:
        return _degraded_response(
            "unsupported_engine",
            "Live expert inspection is supported for chat MoE GGUF models on llama.cpp.",
            model_id = active_model,
        )

    if not is_loaded and not other_engine_active:
        return _degraded_response("no_model", "No model is currently loaded.")

    if not is_loaded and other_engine_active:
        return _degraded_response(
            "unsupported_engine",
            "Live expert inspection is currently supported on the llama.cpp GGUF backend.",
            model_id = active_model,
        )

    n_experts = getattr(llama_backend, "_n_experts", None)
    if n_experts is not None and n_experts <= 1:
        shown = clean_public_model_id(active_model) or "model"
        return _degraded_response(
            "not_moe",
            f"Loaded model '{shown}' is a dense model (no MoE experts).",
            model_id = active_model,
        )

    supported = bool(getattr(llama_backend, "_expert_stats_supported", False))
    enabled = bool(getattr(llama_backend, "_expert_stats_enabled", False))
    if not supported:
        return _degraded_response(
            "unsupported_binary",
            "Installed llama-server build does not support --expert-stats. Update the llama.cpp runtime in Settings > Inference engines.",
            model_id = active_model,
        )

    if not enabled:
        return _degraded_response(
            "unavailable",
            "Expert telemetry was disabled for this launch (e.g. via UNSLOTH_EXPERT_STATS=0).",
            model_id = active_model,
        )

    return None


def normalize_server_snapshot(
    raw: dict[str, Any],
    *,
    llama_backend: Any,
    public_model_id: Optional[str],
) -> dict[str, Any]:
    """Normalize llama-server GET /experts JSON into Studio's stable API shape."""
    is_moe = bool(raw.get("is_moe"))
    raw_model = raw.get("model") if isinstance(raw.get("model"), dict) else {}
    raw_tokens = raw.get("tokens") if isinstance(raw.get("tokens"), dict) else {}
    raw_layers = raw.get("layers") if isinstance(raw.get("layers"), list) else []

    safe_public_id = clean_public_model_id(public_model_id) if public_model_id else None

    if not is_moe and not raw_layers:
        return _degraded_response(
            "not_moe",
            f"Loaded model '{safe_public_id or 'model'}' has no MoE expert layers.",
            model_id = safe_public_id,
        )

    recording = bool(raw.get("recording", False))
    norms_enabled = bool(raw.get("norms_enabled", False))
    session_id, started_at, duration_s = _sync_recording_clock(llama_backend, recording)

    model_name = _public_model_name(
        llama_backend,
        safe_public_id,
        raw_model.get("name") if isinstance(raw_model.get("name"), str) else None,
    )

    model_info: dict[str, Any] = {
        "name": model_name,
        "model_id": safe_public_id or model_name,
        "architecture": str(raw_model.get("architecture") or ""),
        "n_layers": int(raw_model.get("n_layers") or 0),
        "n_moe_layers": int(raw_model.get("n_moe_layers") or len(raw_layers)),
        "n_experts": int(raw_model.get("n_experts") or 0),
        "n_expert_used": int(raw_model.get("n_expert_used") or 0),
        "n_expert_groups": int(raw_model.get("n_expert_groups") or 0),
        "n_group_used": int(raw_model.get("n_group_used") or 0),
    }

    layers: list[dict[str, Any]] = []
    for item in raw_layers:
        if not isinstance(item, dict):
            continue
        prefill = item.get("prefill") if isinstance(item.get("prefill"), dict) else {}
        decode = item.get("decode") if isinstance(item.get("decode"), dict) else {}
        prefill_bucket: dict[str, Any] = {
            "counts": list(prefill.get("counts") or []),
            "weight_sum": list(prefill.get("weight_sum") or []),
        }
        # Only expose weighted_norm_sum when norms collection is active; llama-server emits
        # zero-filled norm arrays when norms_enabled is false.
        if norms_enabled and isinstance(prefill.get("weighted_norm_sum"), list):
            prefill_bucket["weighted_norm_sum"] = list(prefill["weighted_norm_sum"])

        decode_bucket: dict[str, Any] = {
            "counts": list(decode.get("counts") or []),
            "weight_sum": list(decode.get("weight_sum") or []),
        }
        if norms_enabled and isinstance(decode.get("weighted_norm_sum"), list):
            decode_bucket["weighted_norm_sum"] = list(decode["weighted_norm_sum"])

        layers.append(
            {
                "layer_idx": int(item.get("layer_idx", 0)),
                "n_experts": int(item.get("n_experts") or model_info["n_experts"]),
                "n_expert_used": int(item.get("n_expert_used") or model_info["n_expert_used"]),
                "prefill": prefill_bucket,
                "decode": decode_bucket,
            }
        )

    layers.sort(key = lambda layer: layer["layer_idx"])

    return {
        "schema_version": str(raw.get("schema_version") or SCHEMA_VERSION),
        "status": "ok",
        "reason": None,
        "session_id": session_id,
        "recording": recording,
        "norms_enabled": norms_enabled,
        "recording_started_at": started_at,
        "recording_duration_s": duration_s,
        "model": model_info,
        "tokens": {
            "prefill": int(raw_tokens.get("prefill") or 0),
            "decode": int(raw_tokens.get("decode") or 0),
        },
        "layers": layers,
    }


def build_expert_profile_export(
    snapshot: dict[str, Any],
    *,
    profile_name: Optional[str] = None,
    engine_version: Optional[str] = None,
) -> tuple[dict[str, Any], str]:
    """Build portable JSON Profile v1.0 document and a safe download filename."""
    exported_at = _utc_now_iso()
    stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%d-%H%M%S")
    model = snapshot.get("model") if isinstance(snapshot.get("model"), dict) else {}
    slug_source = str(profile_name or model.get("name") or model.get("model_id") or "moe-model")
    if slug_source.lower().endswith(".gguf"):
        slug_source = slug_source[:-5]
    filename = f"{_sanitize_slug(slug_source)}-expert-profile-{stamp}.json"

    resolved_version = (
        engine_version if engine_version is not None else get_llama_engine_version()
    )
    source: dict[str, Any] = {
        "app": "unsloth-studio",
        "engine": "llama.cpp",
        "engine_version": resolved_version,
        "session_id": snapshot.get("session_id"),
        "norms_enabled": bool(snapshot.get("norms_enabled", False)),
        "recording_started_at": snapshot.get("recording_started_at"),
        "recording_duration_s": float(snapshot.get("recording_duration_s") or 0.0),
    }
    if profile_name:
        source["profile_name"] = profile_name

    profile: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "exported_at": exported_at,
        "source": source,
        "model": dict(model),
        "tokens": dict(snapshot.get("tokens") or {"prefill": 0, "decode": 0}),
        "layers": list(snapshot.get("layers") or []),
    }
    return profile, filename


async def _fetch_expert_stats_uncached(
    llama_backend: Any,
    *,
    public_model_id: Optional[str],
    client: Optional[httpx.AsyncClient] = None,
) -> dict[str, Any]:
    key_before = _backend_session_key(llama_backend)
    http = client or llama_http.nonstreaming_client()
    url = f"{llama_backend.base_url.rstrip('/')}/experts"
    headers = getattr(llama_backend, "_auth_headers", None)
    try:
        resp = await http.get(url, headers = headers, timeout = REQUEST_TIMEOUT_S)
    except Exception as exc:
        logger.debug("llama-server /experts request failed: %s", exc)
        return _degraded_response(
            "unavailable",
            "Could not reach llama-server /experts endpoint.",
            model_id = public_model_id,
        )

    if _backend_session_key(llama_backend) != key_before or not getattr(
        llama_backend, "is_loaded", False
    ):
        return _degraded_response(
            "unavailable",
            "Model changed while reading expert telemetry.",
            model_id = public_model_id,
        )

    if resp.status_code == 404:
        return _degraded_response(
            "unsupported_binary",
            "Running llama-server does not expose /experts.",
            model_id = public_model_id,
        )
    if resp.status_code == 501:
        return _degraded_response(
            "unavailable",
            "Expert telemetry endpoint is disabled on this llama-server instance.",
            model_id = public_model_id,
        )
    if resp.status_code != 200:
        return _degraded_response(
            "unavailable",
            f"llama-server /experts returned HTTP {resp.status_code}.",
            model_id = public_model_id,
        )

    try:
        raw = resp.json()
    except Exception as exc:
        logger.debug("Invalid JSON from llama-server /experts: %s", exc)
        return _degraded_response(
            "unavailable",
            "Invalid JSON received from llama-server /experts.",
            model_id = public_model_id,
        )

    if not isinstance(raw, dict):
        return _degraded_response(
            "unavailable",
            "Unexpected payload from llama-server /experts.",
            model_id = public_model_id,
        )

    return normalize_server_snapshot(
        raw,
        llama_backend = llama_backend,
        public_model_id = public_model_id,
    )


async def fetch_expert_stats(
    llama_backend: Any,
    *,
    public_model_id: Optional[str],
    client: Optional[httpx.AsyncClient] = None,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Fetch GET /experts from the active llama-server with 0.5s single-flight coalescing."""
    if not use_cache or client is not None:
        return await _fetch_expert_stats_uncached(
            llama_backend,
            public_model_id = public_model_id,
            client = client,
        )

    key = _backend_session_key(llama_backend)
    now = time.monotonic()
    with _cache_guard:
        cached = _snapshot_cache.get(key)
        if cached is not None and now - cached[0] < SNAPSHOT_TTL_S:
            return cached[1]

    lock = _inflight_lock_for(key)
    async with lock:
        now = time.monotonic()
        with _cache_guard:
            cached = _snapshot_cache.get(key)
            if cached is not None and now - cached[0] < SNAPSHOT_TTL_S:
                return cached[1]

        snapshot = await _fetch_expert_stats_uncached(
            llama_backend,
            public_model_id = public_model_id,
            client = None,
        )
        if _backend_session_key(llama_backend) == key and snapshot.get("status") == "ok":
            with _cache_guard:
                _snapshot_cache[key] = (time.monotonic(), snapshot)
                while len(_snapshot_cache) > _MAX_TRACKED_SESSIONS:
                    _snapshot_cache.popitem(last = False)
        return snapshot


async def _post_llama_control(
    llama_backend: Any,
    action: ExpertControlAction,
    *,
    norms: Optional[bool] = None,
    client: Optional[httpx.AsyncClient] = None,
) -> tuple[int, dict[str, Any]]:
    """Send raw POST /experts/control to llama-server and update the session clock."""
    key_before = _backend_session_key(llama_backend)
    http = client or llama_http.nonstreaming_client()
    url = f"{llama_backend.base_url.rstrip('/')}/experts/control"
    headers = getattr(llama_backend, "_auth_headers", None)
    req_body: dict[str, Any] = {"action": action}
    if norms is not None:
        req_body["norms"] = bool(norms)
    try:
        resp = await http.post(
            url,
            json = req_body,
            headers = headers,
            timeout = REQUEST_TIMEOUT_S,
        )
    except Exception as exc:
        logger.debug("llama-server /experts/control failed: %s", exc)
        return 503, {"detail": "Could not reach llama-server /experts/control endpoint."}

    if _backend_session_key(llama_backend) != key_before:
        return 409, {"detail": "Model changed while updating expert telemetry."}

    if resp.status_code != 200:
        detail = f"llama-server /experts/control returned HTTP {resp.status_code}."
        try:
            body = resp.json()
            if isinstance(body, dict):
                err = body.get("error")
                if isinstance(err, dict) and err.get("message"):
                    detail = str(err["message"])
                elif body.get("detail"):
                    detail = str(body["detail"])
        except Exception:
            pass
        return resp.status_code, {"detail": detail}

    try:
        body = resp.json()
    except Exception:
        body = {}

    recording = (
        bool(body.get("recording", action == "start"))
        if isinstance(body, dict)
        else (action == "start")
    )
    _apply_control_clock(llama_backend, action, recording)
    invalidate_snapshot_cache(llama_backend)
    return 200, body if isinstance(body, dict) else {}


async def control_expert_stats(
    llama_backend: Any,
    action: ExpertControlAction,
    *,
    norms: Optional[bool] = None,
    public_model_id: Optional[str],
    client: Optional[httpx.AsyncClient] = None,
) -> tuple[int, dict[str, Any]]:
    """Send POST /experts/control to llama-server and return (http_status, response_dict)."""
    if action in ("pause", "reset"):
        try:
            from core.inference.llama_expert_profiles import (  # noqa: WPS433
                flush_active_profile_on_legacy_control,
            )

            await flush_active_profile_on_legacy_control(
                llama_backend,
                action,
                public_model_id = public_model_id,
                client = client,
            )
        except Exception:
            pass

    status_code, payload = await _post_llama_control(
        llama_backend,
        action,
        norms = norms,
        client = client,
    )
    if status_code != 200:
        return status_code, payload

    snapshot = await fetch_expert_stats(
        llama_backend,
        public_model_id = public_model_id,
        client = client,
        use_cache = False,
    )

    if (
        action == "start"
        and norms is True
        and snapshot.get("status") == "ok"
        and not snapshot.get("norms_enabled", False)
    ):
        await _post_llama_control(
            llama_backend,
            "pause",
            client = client,
        )
        invalidate_snapshot_cache(llama_backend)
        return 409, {
            "detail": "Installed llama-server build does not support REAP activation norms."
        }

    if snapshot.get("status") == "ok":
        key = _backend_session_key(llama_backend)
        with _cache_guard:
            _snapshot_cache[key] = (time.monotonic(), snapshot)
            while len(_snapshot_cache) > _MAX_TRACKED_SESSIONS:
                _snapshot_cache.popitem(last = False)

    return 200, snapshot
