# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Per-account SQLite-persisted MoE expert profiles, cross-session merging, and lifecycle hooks."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from dataclasses import dataclass
import json
import math
import re
import threading
import time
from typing import Any, Optional
import uuid

import httpx

from core.inference import llama_experts
from core.inference.model_ids import public_model_id as clean_public_model_id
from loggers import get_logger
from storage.studio_db import get_connection
from utils.account_context import AccountContext, current_account, current_account_id, run_as

logger = get_logger(__name__)

MAX_PROFILES_PER_ACCOUNT = 200
MAX_PROFILE_NAME_CHARS = 120
MAX_LAYERS = 256
MAX_EXPERTS_PER_LAYER = 4096
AUTOSAVE_INTERVAL_S = 10.0
FLUSH_TIMEOUT_S = 1.5

_PROFILE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{6,64}$")


@dataclass
class _ActiveProfileBinding:
    profile_id: str
    owner_account: AccountContext
    base_record: dict[str, Any]
    last_saved_tokens: int = 0
    last_saved_mono: float = 0.0


_binding_lock = threading.RLock()
_active_bindings: OrderedDict[tuple[int, int], _ActiveProfileBinding] = OrderedDict()

_async_guards_lock = threading.Lock()
_lifecycle_locks: OrderedDict[int, asyncio.Lock] = OrderedDict()


def _lifecycle_lock_for(llama_backend: Any) -> asyncio.Lock:
    key = id(llama_backend)
    with _async_guards_lock:
        lock = _lifecycle_locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            _lifecycle_locks[key] = lock
            while len(_lifecycle_locks) > 32:
                _lifecycle_locks.popitem(last = False)
        else:
            _lifecycle_locks.move_to_end(key)
        return lock


def reset_active_profile_bindings() -> None:
    """Clear in-memory active profile bindings (used by unit tests)."""
    with _binding_lock:
        _active_bindings.clear()
    with _async_guards_lock:
        _lifecycle_locks.clear()


def clear_active_profiles_for_account(account_id: str) -> None:
    """Detach any active recording owned by a deactivated or retired account."""
    if not account_id:
        return
    with _binding_lock:
        to_drop = [
            key
            for key, binding in _active_bindings.items()
            if binding.owner_account.account_id == account_id
        ]
        for key in to_drop:
            _active_bindings.pop(key, None)


def valid_profile_id(profile_id: Any) -> bool:
    return isinstance(profile_id, str) and bool(_PROFILE_ID_RE.match(profile_id))


def sanitize_profile_name(raw: Optional[str], fallback: str = "MoE Expert Profile") -> str:
    cleaned = " ".join(str(raw or "").strip().split())
    if not cleaned:
        cleaned = fallback
    return cleaned[:MAX_PROFILE_NAME_CHARS]


def _nonneg_int(val: Any, label: str = "count") -> int:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
        raise ValueError(f"Invalid {label} value.")
    iv = int(val)
    if iv < 0:
        raise ValueError(f"Negative {label} value is not allowed.")
    return iv


def _nonneg_float(val: Any, label: str = "metric") -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
        raise ValueError(f"Invalid {label} value.")
    fv = float(val)
    if fv < 0.0:
        raise ValueError(f"Negative {label} value is not allowed.")
    return fv


def validate_and_normalize_layers(
    raw_layers: Any,
    *,
    norms_enabled: bool,
    default_n_experts: int = 0,
    default_n_expert_used: int = 0,
) -> list[dict[str, Any]]:
    if not isinstance(raw_layers, list):
        raise ValueError("Profile 'layers' must be a list.")
    if len(raw_layers) > MAX_LAYERS:
        raise ValueError(f"Profile exceeds maximum supported layer count ({MAX_LAYERS}).")

    seen_indices: set[int] = set()
    normalized: list[dict[str, Any]] = []
    for entry in raw_layers:
        if not isinstance(entry, dict):
            raise ValueError("Each layer entry must be an object.")
        layer_idx = _nonneg_int(entry.get("layer_idx", 0), "layer_idx")
        if layer_idx in seen_indices:
            raise ValueError(f"Duplicate layer_idx {layer_idx} in profile.")
        seen_indices.add(layer_idx)

        prefill = entry.get("prefill") if isinstance(entry.get("prefill"), dict) else {}
        decode = entry.get("decode") if isinstance(entry.get("decode"), dict) else {}

        p_counts = [_nonneg_int(x, "prefill count") for x in (prefill.get("counts") or [])]
        p_weights = [_nonneg_float(x, "prefill weight") for x in (prefill.get("weight_sum") or [])]
        d_counts = [_nonneg_int(x, "decode count") for x in (decode.get("counts") or [])]
        d_weights = [_nonneg_float(x, "decode weight") for x in (decode.get("weight_sum") or [])]

        n_experts = max(
            _nonneg_int(entry.get("n_experts", default_n_experts), "n_experts"),
            len(p_counts),
            len(p_weights),
            len(d_counts),
            len(d_weights),
        )
        if n_experts > MAX_EXPERTS_PER_LAYER:
            raise ValueError(
                f"Layer {layer_idx} exceeds maximum expert count ({MAX_EXPERTS_PER_LAYER})."
            )

        def _pad_ints(arr: list[int]) -> list[int]:
            return arr + [0] * (n_experts - len(arr)) if len(arr) < n_experts else arr[:n_experts]

        def _pad_floats(arr: list[float]) -> list[float]:
            return (
                arr + [0.0] * (n_experts - len(arr))
                if len(arr) < n_experts
                else arr[:n_experts]
            )

        p_bucket: dict[str, Any] = {
            "counts": _pad_ints(p_counts),
            "weight_sum": _pad_floats(p_weights),
        }
        d_bucket: dict[str, Any] = {
            "counts": _pad_ints(d_counts),
            "weight_sum": _pad_floats(d_weights),
        }

        if norms_enabled:
            raw_pn = prefill.get("weighted_norm_sum")
            raw_dn = decode.get("weighted_norm_sum")
            p_norms = (
                [_nonneg_float(x, "prefill norm") for x in raw_pn]
                if isinstance(raw_pn, list)
                else [0.0] * n_experts
            )
            d_norms = (
                [_nonneg_float(x, "decode norm") for x in raw_dn]
                if isinstance(raw_dn, list)
                else [0.0] * n_experts
            )
            p_bucket["weighted_norm_sum"] = _pad_floats(p_norms)
            d_bucket["weighted_norm_sum"] = _pad_floats(d_norms)

        normalized.append(
            {
                "layer_idx": layer_idx,
                "n_experts": n_experts,
                "n_expert_used": _nonneg_int(
                    entry.get("n_expert_used", default_n_expert_used), "n_expert_used"
                ),
                "prefill": p_bucket,
                "decode": d_bucket,
            }
        )

    normalized.sort(key = lambda item: item["layer_idx"])
    return normalized


def normalize_model_metadata(raw_model: Any) -> dict[str, Any]:
    if not isinstance(raw_model, dict):
        return {}
    raw_id = str(raw_model.get("model_id") or raw_model.get("name") or "").strip()
    safe_id = clean_public_model_id(raw_id) if raw_id else ""
    raw_name = str(raw_model.get("name") or safe_id or "model").strip()
    safe_name = clean_public_model_id(raw_name) or raw_name
    return {
        "name": safe_name,
        "model_id": safe_id or safe_name,
        "architecture": str(raw_model.get("architecture") or ""),
        "n_layers": _nonneg_int(raw_model.get("n_layers") or 0, "n_layers"),
        "n_moe_layers": _nonneg_int(raw_model.get("n_moe_layers") or 0, "n_moe_layers"),
        "n_experts": _nonneg_int(raw_model.get("n_experts") or 0, "n_experts"),
        "n_expert_used": _nonneg_int(raw_model.get("n_expert_used") or 0, "n_expert_used"),
        "n_expert_groups": _nonneg_int(raw_model.get("n_expert_groups") or 0, "n_expert_groups"),
        "n_group_used": _nonneg_int(raw_model.get("n_group_used") or 0, "n_group_used"),
    }


def models_compatible(
    profile_model: Optional[dict[str, Any]],
    active_model: Optional[dict[str, Any]],
) -> bool:
    """Verify two MoE model descriptors share identity and router geometry."""
    if not isinstance(profile_model, dict) or not isinstance(active_model, dict):
        return False
    p_id = str(profile_model.get("model_id") or profile_model.get("name") or "").strip()
    a_id = str(active_model.get("model_id") or active_model.get("name") or "").strip()
    if not p_id or not a_id:
        return False
    # Allow different quantization variants of the same repo (or exact model_id match) only when
    # architecture and MoE dimensions match identically.
    p_base = p_id.split(":", 1)[0]
    a_base = a_id.split(":", 1)[0]
    if p_id != a_id and p_base != a_base:
        return False

    p_arch = str(profile_model.get("architecture") or "").strip().lower()
    a_arch = str(active_model.get("architecture") or "").strip().lower()
    if p_arch and a_arch and p_arch != a_arch:
        return False

    p_exp = int(profile_model.get("n_experts") or 0)
    a_exp = int(active_model.get("n_experts") or 0)
    if p_exp <= 1 or a_exp <= 1 or p_exp != a_exp:
        return False

    for key in ("n_layers", "n_moe_layers", "n_expert_used", "n_expert_groups", "n_group_used"):
        pv = int(profile_model.get(key) or 0)
        av = int(active_model.get(key) or 0)
        if pv != av and (pv > 0 or av > 0):
            return False
    return True


def merge_expert_snapshots(
    base: dict[str, Any],
    delta: dict[str, Any],
    *,
    strict_norms: bool = True,
) -> dict[str, Any]:
    """Sum token counters, duration, and per-layer buckets across two compatible MoE snapshots."""
    base_norms = bool(base.get("norms_enabled", False))
    delta_norms = bool(delta.get("norms_enabled", False))
    delta_tokens_obj = delta.get("tokens") if isinstance(delta.get("tokens"), dict) else {}
    delta_total = int(delta_tokens_obj.get("prefill") or 0) + int(
        delta_tokens_obj.get("decode") or 0
    )

    if strict_norms and base_norms != delta_norms and delta_total > 0:
        raise ValueError(
            "Cannot merge a REAP-norms session with a router-only session because activation norm denominators would be inconsistent."
        )

    base_layers = base.get("layers") if isinstance(base.get("layers"), list) else []
    delta_layers = delta.get("layers") if isinstance(delta.get("layers"), list) else []

    if not base_layers:
        merged_layers = validate_and_normalize_layers(
            delta_layers,
            norms_enabled = base_norms,
        )
    elif not delta_layers:
        merged_layers = validate_and_normalize_layers(
            base_layers,
            norms_enabled = base_norms,
        )
    else:
        if len(base_layers) != len(delta_layers):
            raise ValueError(
                f"Layer count mismatch ({len(base_layers)} vs {len(delta_layers)})."
            )
        by_idx = {int(layer.get("layer_idx", -1)): layer for layer in delta_layers}
        merged_layers = []
        for b_layer in base_layers:
            idx = int(b_layer.get("layer_idx", 0))
            d_layer = by_idx.get(idx)
            if d_layer is None:
                raise ValueError(f"Missing MoE layer {idx} in merged snapshot.")
            n = int(b_layer.get("n_experts") or 0)
            dn = int(d_layer.get("n_experts") or 0)
            if n != dn:
                raise ValueError(
                    f"Expert count mismatch at layer {idx} ({n} vs {dn})."
                )
            bp = b_layer.get("prefill") or {}
            dp = d_layer.get("prefill") or {}
            bd = b_layer.get("decode") or {}
            dd = d_layer.get("decode") or {}

            p_bucket: dict[str, Any] = {
                "counts": [
                    int((bp.get("counts") or [])[i] if i < len(bp.get("counts") or []) else 0)
                    + int((dp.get("counts") or [])[i] if i < len(dp.get("counts") or []) else 0)
                    for i in range(n)
                ],
                "weight_sum": [
                    float(
                        (bp.get("weight_sum") or [])[i]
                        if i < len(bp.get("weight_sum") or [])
                        else 0.0
                    )
                    + float(
                        (dp.get("weight_sum") or [])[i]
                        if i < len(dp.get("weight_sum") or [])
                        else 0.0
                    )
                    for i in range(n)
                ],
            }
            d_bucket: dict[str, Any] = {
                "counts": [
                    int((bd.get("counts") or [])[i] if i < len(bd.get("counts") or []) else 0)
                    + int((dd.get("counts") or [])[i] if i < len(dd.get("counts") or []) else 0)
                    for i in range(n)
                ],
                "weight_sum": [
                    float(
                        (bd.get("weight_sum") or [])[i]
                        if i < len(bd.get("weight_sum") or [])
                        else 0.0
                    )
                    + float(
                        (dd.get("weight_sum") or [])[i]
                        if i < len(dd.get("weight_sum") or [])
                        else 0.0
                    )
                    for i in range(n)
                ],
            }
            if base_norms:
                bpn = bp.get("weighted_norm_sum") or []
                dpn = dp.get("weighted_norm_sum") or []
                bdn = bd.get("weighted_norm_sum") or []
                ddn = dd.get("weighted_norm_sum") or []
                p_bucket["weighted_norm_sum"] = [
                    float(bpn[i] if i < len(bpn) else 0.0)
                    + float(dpn[i] if i < len(dpn) else 0.0)
                    for i in range(n)
                ]
                d_bucket["weighted_norm_sum"] = [
                    float(bdn[i] if i < len(bdn) else 0.0)
                    + float(ddn[i] if i < len(ddn) else 0.0)
                    for i in range(n)
                ]
            merged_layers.append(
                {
                    "layer_idx": idx,
                    "n_experts": n,
                    "n_expert_used": int(
                        b_layer.get("n_expert_used") or d_layer.get("n_expert_used") or 0
                    ),
                    "prefill": p_bucket,
                    "decode": d_bucket,
                }
            )
        merged_layers.sort(key = lambda item: item["layer_idx"])

    base_tokens = base.get("tokens") if isinstance(base.get("tokens"), dict) else {}
    now_iso = llama_experts._utc_now_iso()
    base_model = base.get("model") if isinstance(base.get("model"), dict) else {}
    delta_model = delta.get("model") if isinstance(delta.get("model"), dict) else {}

    return {
        "id": base["id"],
        "name": base["name"],
        "schema_version": llama_experts.SCHEMA_VERSION,
        "created_at": base.get("created_at") or now_iso,
        "updated_at": now_iso,
        "norms_enabled": base_norms,
        "recording_started_at": base.get("recording_started_at")
        or delta.get("recording_started_at"),
        "recording_duration_s": round(
            float(base.get("recording_duration_s") or 0.0)
            + float(delta.get("recording_duration_s") or 0.0),
            2,
        ),
        "model": normalize_model_metadata(base_model or delta_model),
        "tokens": {
            "prefill": int(base_tokens.get("prefill") or 0)
            + int(delta_tokens_obj.get("prefill") or 0),
            "decode": int(base_tokens.get("decode") or 0)
            + int(delta_tokens_obj.get("decode") or 0),
        },
        "layers": merged_layers,
    }


def has_saved_expert_profiles() -> bool:
    conn = get_connection()
    try:
        row = conn.execute("SELECT 1 FROM moe_expert_profiles LIMIT 1").fetchone()
        return row is not None
    finally:
        conn.close()


def save_profile_record(record: dict[str, Any]) -> dict[str, Any]:
    """Insert or update a validated profile record in the caller's per-account studio.db."""
    profile_id = str(record.get("id") or "").strip()
    if not valid_profile_id(profile_id):
        raise ValueError("Invalid profile identifier.")

    name = sanitize_profile_name(record.get("name"))
    now_iso = llama_experts._utc_now_iso()
    created_at = str(record.get("created_at") or now_iso)
    updated_at = str(record.get("updated_at") or now_iso)
    norms_enabled = bool(record.get("norms_enabled", False))
    recording_started_at = (
        str(record["recording_started_at"])
        if record.get("recording_started_at")
        else None
    )
    recording_duration_s = round(
        _nonneg_float(record.get("recording_duration_s") or 0.0, "recording_duration_s"),
        2,
    )
    model = normalize_model_metadata(record.get("model"))
    tokens = record.get("tokens") if isinstance(record.get("tokens"), dict) else {}
    tokens_prefill = _nonneg_int(tokens.get("prefill") or 0, "tokens.prefill")
    tokens_decode = _nonneg_int(tokens.get("decode") or 0, "tokens.decode")
    layers = validate_and_normalize_layers(
        record.get("layers") or [],
        norms_enabled = norms_enabled,
        default_n_experts = int(model.get("n_experts") or 0),
        default_n_expert_used = int(model.get("n_expert_used") or 0),
    )

    normalized: dict[str, Any] = {
        "id": profile_id,
        "name": name,
        "schema_version": llama_experts.SCHEMA_VERSION,
        "created_at": created_at,
        "updated_at": updated_at,
        "norms_enabled": norms_enabled,
        "recording_started_at": recording_started_at,
        "recording_duration_s": recording_duration_s,
        "model": model,
        "tokens": {"prefill": tokens_prefill, "decode": tokens_decode},
        "layers": layers,
    }

    model_json = json.dumps(model, separators = (",", ":"))
    layers_json = json.dumps(layers, separators = (",", ":"))

    conn = get_connection()
    try:
        exists = conn.execute(
            "SELECT 1 FROM moe_expert_profiles WHERE id = ?", (profile_id,)
        ).fetchone()
        if exists is None:
            count_row = conn.execute(
                "SELECT COUNT(*) FROM moe_expert_profiles"
            ).fetchone()
            total = int(count_row[0]) if count_row is not None else 0
            if total >= MAX_PROFILES_PER_ACCOUNT:
                raise ValueError(
                    f"Maximum saved profile limit ({MAX_PROFILES_PER_ACCOUNT}) reached. Delete an older profile first."
                )
        conn.execute(
            """
            INSERT INTO moe_expert_profiles (
                id, name, schema_version, created_at, updated_at,
                norms_enabled, recording_started_at, recording_duration_s,
                tokens_prefill, tokens_decode, model_json, layers_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                name = excluded.name,
                updated_at = excluded.updated_at,
                norms_enabled = excluded.norms_enabled,
                recording_started_at = excluded.recording_started_at,
                recording_duration_s = excluded.recording_duration_s,
                tokens_prefill = excluded.tokens_prefill,
                tokens_decode = excluded.tokens_decode,
                model_json = excluded.model_json,
                layers_json = excluded.layers_json
            """,
            (
                profile_id,
                name,
                llama_experts.SCHEMA_VERSION,
                created_at,
                updated_at,
                1 if norms_enabled else 0,
                recording_started_at,
                recording_duration_s,
                tokens_prefill,
                tokens_decode,
                model_json,
                layers_json,
            ),
        )
        conn.commit()
    finally:
        conn.close()

    return normalized


def load_saved_profile(profile_id: str) -> Optional[dict[str, Any]]:
    if not valid_profile_id(profile_id):
        return None
    conn = get_connection()
    try:
        row = conn.execute(
            """
            SELECT id, name, schema_version, created_at, updated_at,
                   norms_enabled, recording_started_at, recording_duration_s,
                   tokens_prefill, tokens_decode, model_json, layers_json
            FROM moe_expert_profiles
            WHERE id = ?
            """,
            (profile_id,),
        ).fetchone()
    finally:
        conn.close()

    if row is None:
        return None

    try:
        model = json.loads(row["model_json"] or "{}")
    except Exception:
        model = {}
    try:
        layers = json.loads(row["layers_json"] or "[]")
    except Exception:
        layers = []

    return {
        "id": str(row["id"]),
        "name": str(row["name"]),
        "schema_version": str(row["schema_version"] or llama_experts.SCHEMA_VERSION),
        "created_at": str(row["created_at"]),
        "updated_at": str(row["updated_at"]),
        "norms_enabled": bool(row["norms_enabled"]),
        "recording_started_at": row["recording_started_at"],
        "recording_duration_s": float(row["recording_duration_s"] or 0.0),
        "model": model if isinstance(model, dict) else {},
        "tokens": {
            "prefill": int(row["tokens_prefill"] or 0),
            "decode": int(row["tokens_decode"] or 0),
        },
        "layers": layers if isinstance(layers, list) else [],
    }


def list_saved_profiles() -> list[dict[str, Any]]:
    """List profile headers from studio.db WITHOUT reading multi-MB layers_json blobs."""
    conn = get_connection()
    try:
        rows = conn.execute(
            """
            SELECT id, name, created_at, updated_at, norms_enabled,
                   recording_started_at, recording_duration_s,
                   tokens_prefill, tokens_decode, model_json
            FROM moe_expert_profiles
            ORDER BY updated_at DESC, id ASC
            LIMIT ?
            """,
            (MAX_PROFILES_PER_ACCOUNT,),
        ).fetchall()
    finally:
        conn.close()

    summaries: list[dict[str, Any]] = []
    for row in rows:
        try:
            model = json.loads(row["model_json"] or "{}")
        except Exception:
            model = {}
        summaries.append(
            {
                "id": str(row["id"]),
                "name": str(row["name"]),
                "created_at": str(row["created_at"]),
                "updated_at": str(row["updated_at"]),
                "norms_enabled": bool(row["norms_enabled"]),
                "recording_started_at": row["recording_started_at"],
                "recording_duration_s": float(row["recording_duration_s"] or 0.0),
                "model": model if isinstance(model, dict) else {},
                "tokens": {
                    "prefill": int(row["tokens_prefill"] or 0),
                    "decode": int(row["tokens_decode"] or 0),
                },
            }
        )
    return summaries


def delete_saved_profile_row(profile_id: str) -> bool:
    if not valid_profile_id(profile_id):
        return False
    conn = get_connection()
    try:
        cur = conn.execute("DELETE FROM moe_expert_profiles WHERE id = ?", (profile_id,))
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()


def _caller_binding(llama_backend: Any) -> Optional[_ActiveProfileBinding]:
    """Return active binding ONLY if it belongs to the current authenticated account."""
    if llama_backend is None:
        return None
    key = llama_experts._backend_session_key(llama_backend)
    caller_id = current_account_id()
    with _binding_lock:
        binding = _active_bindings.get(key)
        if binding is None or binding.owner_account.account_id != caller_id:
            return None
        return binding


def _any_binding_for_backend(llama_backend: Any) -> Optional[_ActiveProfileBinding]:
    if llama_backend is None:
        return None
    key = llama_experts._backend_session_key(llama_backend)
    with _binding_lock:
        return _active_bindings.get(key)


def _set_binding(llama_backend: Any, binding: Optional[_ActiveProfileBinding]) -> None:
    key = llama_experts._backend_session_key(llama_backend)
    with _binding_lock:
        if binding is None:
            _active_bindings.pop(key, None)
        else:
            _active_bindings[key] = binding
            while len(_active_bindings) > 32:
                _active_bindings.popitem(last = False)


def _save_for_binding_owner(
    binding: _ActiveProfileBinding,
    merged: dict[str, Any],
) -> dict[str, Any]:
    saved = run_as(binding.owner_account, save_profile_record, merged)
    total = int(saved["tokens"]["prefill"]) + int(saved["tokens"]["decode"])
    with _binding_lock:
        binding.last_saved_tokens = total
        binding.last_saved_mono = time.monotonic()
    return saved


def flush_and_clear_active_expert_profile_sync(llama_backend: Any) -> None:
    """Synchronous pre-kill hook invoked by LlamaCppBackend._kill_process_body before SIGTERM.

    Captures final counters from loopback /experts into the owning account's studio.db so
    unpolled Chat sessions and same-model reloads never lose tokens or overwrite saved profiles.
    """
    key = llama_experts._backend_session_key(llama_backend)
    with _binding_lock:
        binding = _active_bindings.pop(key, None)
    if binding is None:
        return

    base_url = getattr(llama_backend, "base_url", None)
    headers = getattr(llama_backend, "_auth_headers", None)
    if not isinstance(base_url, str) or not base_url:
        return

    try:
        with httpx.Client(timeout = FLUSH_TIMEOUT_S) as client:
            resp = client.get(f"{base_url.rstrip('/')}/experts", headers = headers)
        if resp.status_code != 200:
            return
        raw = resp.json()
        if not isinstance(raw, dict):
            return
        public_id = (binding.base_record.get("model") or {}).get("model_id")
        snap = llama_experts.normalize_server_snapshot(
            raw,
            llama_backend = llama_backend,
            public_model_id = public_id,
        )
        if snap.get("status") != "ok":
            return
        merged = merge_expert_snapshots(binding.base_record, snap, strict_norms = False)
        _save_for_binding_owner(binding, merged)
    except Exception as exc:
        logger.debug("Pre-kill MoE expert profile flush skipped: %s", exc)


async def flush_active_profile_on_legacy_control(
    llama_backend: Any,
    action: str,
    *,
    public_model_id: Optional[str],
    client: Optional[httpx.AsyncClient] = None,
) -> None:
    """Flush active profile before legacy stateless /experts/control pause or reset mutates server state."""
    if action not in ("pause", "reset"):
        return
    binding = _caller_binding(llama_backend)
    if binding is None:
        return
    snap = await llama_experts.fetch_expert_stats(
        llama_backend,
        public_model_id = public_model_id,
        client = client,
        use_cache = False,
    )
    if snap.get("status") == "ok":
        merged = merge_expert_snapshots(binding.base_record, snap, strict_norms = False)
        await asyncio.to_thread(_save_for_binding_owner, binding, merged)
    _set_binding(llama_backend, None)


def _format_profile_detail(
    record: dict[str, Any],
    *,
    is_recording: bool,
    active_model_info: Optional[dict[str, Any]],
) -> dict[str, Any]:
    compat = (
        True
        if is_recording
        else models_compatible(record.get("model"), active_model_info)
    )
    return {
        "id": record["id"],
        "name": record["name"],
        "schema_version": record.get("schema_version") or llama_experts.SCHEMA_VERSION,
        "status": "ok",
        "reason": None,
        "session_id": record["id"],
        "created_at": record.get("created_at"),
        "updated_at": record.get("updated_at"),
        "recording": is_recording,
        "is_recording": is_recording,
        "compatible_with_active_model": compat,
        "norms_enabled": bool(record.get("norms_enabled", False)),
        "recording_started_at": record.get("recording_started_at"),
        "recording_duration_s": float(record.get("recording_duration_s") or 0.0),
        "model": record.get("model"),
        "tokens": dict(record.get("tokens") or {"prefill": 0, "decode": 0}),
        "layers": list(record.get("layers") or []),
    }


def _format_profile_summary(
    record: dict[str, Any],
    *,
    is_recording: bool,
    active_model_info: Optional[dict[str, Any]],
) -> dict[str, Any]:
    compat = (
        True
        if is_recording
        else models_compatible(record.get("model"), active_model_info)
    )
    return {
        "id": record["id"],
        "name": record["name"],
        "created_at": record.get("created_at"),
        "updated_at": record.get("updated_at"),
        "norms_enabled": bool(record.get("norms_enabled", False)),
        "recording_duration_s": float(record.get("recording_duration_s") or 0.0),
        "model": record.get("model"),
        "tokens": dict(record.get("tokens") or {"prefill": 0, "decode": 0}),
        "is_recording": is_recording,
        "compatible_with_active_model": compat,
    }


async def sync_caller_live_and_profiles(
    llama_backend: Any,
    live_snapshot: dict[str, Any],
    *,
    selected_id: Optional[str] = None,
) -> dict[str, Any]:
    """Build atomic `{ live, profiles, selected }` payload scoped strictly to the current account."""
    live_ok = live_snapshot.get("status") == "ok"
    active_model_info = (
        live_snapshot.get("model")
        if live_ok and isinstance(live_snapshot.get("model"), dict)
        else None
    )

    binding = _caller_binding(llama_backend)
    active_merged: Optional[dict[str, Any]] = None

    if binding is not None and live_ok:
        is_rec = bool(live_snapshot.get("recording", False))
        active_merged = merge_expert_snapshots(
            binding.base_record,
            live_snapshot,
            strict_norms = False,
        )
        total_tokens = int(active_merged["tokens"]["prefill"]) + int(
            active_merged["tokens"]["decode"]
        )
        now_mono = time.monotonic()
        should_autosave = (
            total_tokens > binding.last_saved_tokens
            and (not is_rec or now_mono - binding.last_saved_mono >= AUTOSAVE_INTERVAL_S)
        )
        if should_autosave:
            active_merged = await asyncio.to_thread(
                _save_for_binding_owner, binding, active_merged
            )
        if not is_rec:
            # Server paused externally; detach active binding after persisting final delta.
            _set_binding(llama_backend, None)
            binding = None

    active_id = binding.profile_id if binding is not None else None
    active_name = binding.base_record.get("name") if binding is not None else None

    raw_summaries = await asyncio.to_thread(list_saved_profiles)
    summaries: list[dict[str, Any]] = []
    seen_active = False
    for row in raw_summaries:
        if active_id and row["id"] == active_id and active_merged is not None:
            summaries.append(
                _format_profile_summary(
                    active_merged,
                    is_recording = True,
                    active_model_info = active_model_info,
                )
            )
            seen_active = True
        else:
            summaries.append(
                _format_profile_summary(
                    row,
                    is_recording = False,
                    active_model_info = active_model_info,
                )
            )

    if active_id and not seen_active and active_merged is not None:
        summaries.insert(
            0,
            _format_profile_summary(
                active_merged,
                is_recording = True,
                active_model_info = active_model_info,
            ),
        )

    target_id = selected_id if valid_profile_id(selected_id) else None
    if target_id is None:
        target_id = active_id or (summaries[0]["id"] if summaries else None)

    selected_detail: Optional[dict[str, Any]] = None
    if target_id is not None:
        if active_id and target_id == active_id and active_merged is not None:
            selected_detail = _format_profile_detail(
                active_merged,
                is_recording = True,
                active_model_info = active_model_info,
            )
        else:
            loaded = await asyncio.to_thread(load_saved_profile, target_id)
            if loaded is not None:
                selected_detail = _format_profile_detail(
                    loaded,
                    is_recording = False,
                    active_model_info = active_model_info,
                )
            elif summaries:
                fallback_id = active_id or summaries[0]["id"]
                if active_id and fallback_id == active_id and active_merged is not None:
                    selected_detail = _format_profile_detail(
                        active_merged,
                        is_recording = True,
                        active_model_info = active_model_info,
                    )
                else:
                    fallback_loaded = await asyncio.to_thread(
                        load_saved_profile, fallback_id
                    )
                    if fallback_loaded is not None:
                        selected_detail = _format_profile_detail(
                            fallback_loaded,
                            is_recording = False,
                            active_model_info = active_model_info,
                        )

    other_account_recording = bool(
        active_id is None
        and _any_binding_for_backend(llama_backend) is not None
    )

    live_header: dict[str, Any] = {
        "status": "unavailable" if other_account_recording else live_snapshot.get("status", "unavailable"),
        "reason": (
            "Another account is currently recording expert telemetry on this model."
            if other_account_recording
            else live_snapshot.get("reason")
        ),
        "recording": bool(active_id is not None and live_snapshot.get("recording", False)),
        "norms_enabled": bool(
            active_merged.get("norms_enabled", False)
            if active_merged is not None
            else live_snapshot.get("norms_enabled", False)
        ),
        "recording_started_at": (
            active_merged.get("recording_started_at")
            if active_merged is not None
            else live_snapshot.get("recording_started_at")
        ),
        "recording_duration_s": float(
            active_merged.get("recording_duration_s")
            if active_merged is not None
            else (live_snapshot.get("recording_duration_s") or 0.0)
        ),
        "active_profile_id": active_id,
        "active_profile_name": active_name,
        "model": active_model_info or live_snapshot.get("model"),
        "tokens": dict(
            active_merged.get("tokens")
            if active_merged is not None
            else (live_snapshot.get("tokens") or {"prefill": 0, "decode": 0})
        ),
    }

    return {
        "live": live_header,
        "profiles": summaries,
        "selected": selected_detail,
    }


async def get_profile_detail_for_caller(
    profile_id: str,
    *,
    llama_backend: Any,
    live_snapshot: dict[str, Any],
) -> Optional[dict[str, Any]]:
    if not valid_profile_id(profile_id):
        return None
    active_model_info = (
        live_snapshot.get("model")
        if live_snapshot.get("status") == "ok" and isinstance(live_snapshot.get("model"), dict)
        else None
    )
    binding = _caller_binding(llama_backend)
    if (
        binding is not None
        and binding.profile_id == profile_id
        and live_snapshot.get("status") == "ok"
    ):
        merged = merge_expert_snapshots(
            binding.base_record,
            live_snapshot,
            strict_norms = False,
        )
        return _format_profile_detail(
            merged,
            is_recording = bool(live_snapshot.get("recording", False)),
            active_model_info = active_model_info,
        )

    loaded = await asyncio.to_thread(load_saved_profile, profile_id)
    if loaded is None:
        return None
    return _format_profile_detail(
        loaded,
        is_recording = False,
        active_model_info = active_model_info,
    )


async def stop_active_profile(
    llama_backend: Any,
    *,
    public_model_id: Optional[str],
    client: Optional[httpx.AsyncClient] = None,
) -> Optional[dict[str, Any]]:
    lock = _lifecycle_lock_for(llama_backend)
    async with lock:
        return await _stop_active_profile_locked(
            llama_backend,
            public_model_id = public_model_id,
            client = client,
        )


async def _stop_active_profile_locked(
    llama_backend: Any,
    *,
    public_model_id: Optional[str],
    client: Optional[httpx.AsyncClient] = None,
) -> Optional[dict[str, Any]]:
    binding = _caller_binding(llama_backend)
    if binding is None:
        other = _any_binding_for_backend(llama_backend)
        if other is not None:
            raise PermissionError(
                "Another account owns the active expert recording on this model."
            )
        await llama_experts._post_llama_control(
            llama_backend,
            "pause",
            client = client,
        )
        return None

    await llama_experts._post_llama_control(
        llama_backend,
        "pause",
        client = client,
    )
    snap = await llama_experts.fetch_expert_stats(
        llama_backend,
        public_model_id = public_model_id,
        client = client,
        use_cache = False,
    )
    merged = (
        merge_expert_snapshots(binding.base_record, snap, strict_norms = False)
        if snap.get("status") == "ok"
        else dict(binding.base_record)
    )
    saved = await asyncio.to_thread(_save_for_binding_owner, binding, merged)
    _set_binding(llama_backend, None)
    active_model_info = (
        snap.get("model")
        if snap.get("status") == "ok" and isinstance(snap.get("model"), dict)
        else saved.get("model")
    )
    return _format_profile_detail(
        saved,
        is_recording = False,
        active_model_info = active_model_info,
    )


async def start_new_profile(
    llama_backend: Any,
    *,
    name: Optional[str],
    norms: bool,
    public_model_id: Optional[str],
    client: Optional[httpx.AsyncClient] = None,
) -> tuple[int, dict[str, Any]]:
    lock = _lifecycle_lock_for(llama_backend)
    async with lock:
        other = _any_binding_for_backend(llama_backend)
        caller_acc = current_account()
        if other is not None and other.owner_account.account_id != caller_acc.account_id:
            return 409, {
                "detail": "Another account is currently recording expert telemetry on this model."
            }
        if other is not None:
            await _stop_active_profile_locked(
                llama_backend,
                public_model_id = public_model_id,
                client = client,
            )

        # Pause + reset llama-server counters so the new profile starts from a clean 0 delta.
        await llama_experts._post_llama_control(llama_backend, "pause", client = client)
        await llama_experts._post_llama_control(llama_backend, "reset", client = client)

        status_code, payload = await llama_experts.control_expert_stats(
            llama_backend,
            "start",
            norms = norms,
            public_model_id = public_model_id,
            client = client,
        )
        if status_code != 200:
            return status_code, payload

        now_iso = llama_experts._utc_now_iso()
        model_info = normalize_model_metadata(payload.get("model") or {})
        default_title = f"{model_info.get('name') or 'MoE'} profile"
        profile_id = uuid.uuid4().hex
        base_record: dict[str, Any] = {
            "id": profile_id,
            "name": sanitize_profile_name(name, fallback = default_title),
            "schema_version": llama_experts.SCHEMA_VERSION,
            "created_at": now_iso,
            "updated_at": now_iso,
            "norms_enabled": bool(payload.get("norms_enabled", False)),
            "recording_started_at": payload.get("recording_started_at") or now_iso,
            "recording_duration_s": 0.0,
            "model": model_info,
            "tokens": {"prefill": 0, "decode": 0},
            "layers": validate_and_normalize_layers(
                [
                    {
                        "layer_idx": layer["layer_idx"],
                        "n_experts": layer["n_experts"],
                        "n_expert_used": layer["n_expert_used"],
                        "prefill": {
                            "counts": [0] * int(layer["n_experts"]),
                            "weight_sum": [0.0] * int(layer["n_experts"]),
                            **(
                                {"weighted_norm_sum": [0.0] * int(layer["n_experts"])}
                                if payload.get("norms_enabled", False)
                                else {}
                            ),
                        },
                        "decode": {
                            "counts": [0] * int(layer["n_experts"]),
                            "weight_sum": [0.0] * int(layer["n_experts"]),
                            **(
                                {"weighted_norm_sum": [0.0] * int(layer["n_experts"])}
                                if payload.get("norms_enabled", False)
                                else {}
                            ),
                        },
                    }
                    for layer in (payload.get("layers") or [])
                ],
                norms_enabled = bool(payload.get("norms_enabled", False)),
            ),
        }
        try:
            saved_initial = await asyncio.to_thread(save_profile_record, base_record)
        except ValueError as exc:
            await llama_experts._post_llama_control(
                llama_backend, "pause", client = client
            )
            return 409, {"detail": str(exc)}

        binding = _ActiveProfileBinding(
            profile_id = profile_id,
            owner_account = caller_acc,
            base_record = saved_initial,
            last_saved_tokens = 0,
            last_saved_mono = time.monotonic(),
        )
        _set_binding(llama_backend, binding)
        merged = merge_expert_snapshots(saved_initial, payload, strict_norms = False)
        return 200, _format_profile_detail(
            merged,
            is_recording = True,
            active_model_info = model_info,
        )


async def resume_saved_profile(
    llama_backend: Any,
    *,
    existing_record: dict[str, Any],
    public_model_id: Optional[str],
    client: Optional[httpx.AsyncClient] = None,
) -> tuple[int, dict[str, Any]]:
    lock = _lifecycle_lock_for(llama_backend)
    async with lock:
        other = _any_binding_for_backend(llama_backend)
        caller_acc = current_account()
        if other is not None and other.owner_account.account_id != caller_acc.account_id:
            return 409, {
                "detail": "Another account is currently recording expert telemetry on this model."
            }
        if other is not None:
            if other.profile_id == existing_record["id"]:
                snap = await llama_experts.fetch_expert_stats(
                    llama_backend,
                    public_model_id = public_model_id,
                    client = client,
                    use_cache = False,
                )
                merged = merge_expert_snapshots(
                    other.base_record, snap, strict_norms = False
                )
                return 200, _format_profile_detail(
                    merged,
                    is_recording = True,
                    active_model_info = snap.get("model"),
                )
            await _stop_active_profile_locked(
                llama_backend,
                public_model_id = public_model_id,
                client = client,
            )

        probe = await llama_experts.fetch_expert_stats(
            llama_backend,
            public_model_id = public_model_id,
            client = client,
            use_cache = False,
        )
        if probe.get("status") != "ok":
            return 409, {
                "detail": probe.get("reason") or "Expert telemetry is not available."
            }
        active_model_info = probe.get("model")
        if not models_compatible(existing_record.get("model"), active_model_info):
            return 409, {
                "detail": "Saved profile architecture or expert count does not match the currently loaded MoE model."
            }

        want_norms = bool(existing_record.get("norms_enabled", False))
        await llama_experts._post_llama_control(llama_backend, "pause", client = client)
        await llama_experts._post_llama_control(llama_backend, "reset", client = client)

        status_code, started_snap = await llama_experts.control_expert_stats(
            llama_backend,
            "start",
            norms = want_norms,
            public_model_id = public_model_id,
            client = client,
        )
        if status_code != 200:
            return status_code, started_snap

        # Re-read latest saved record in case _stop_active_profile_locked updated it.
        fresh_base = (
            await asyncio.to_thread(load_saved_profile, existing_record["id"])
            or existing_record
        )
        try:
            merged = merge_expert_snapshots(fresh_base, started_snap, strict_norms = True)
        except ValueError as exc:
            await llama_experts._post_llama_control(
                llama_backend, "pause", client = client
            )
            return 409, {"detail": str(exc)}

        binding = _ActiveProfileBinding(
            profile_id = fresh_base["id"],
            owner_account = caller_acc,
            base_record = fresh_base,
            last_saved_tokens = int(fresh_base["tokens"]["prefill"])
            + int(fresh_base["tokens"]["decode"]),
            last_saved_mono = time.monotonic(),
        )
        _set_binding(llama_backend, binding)
        return 200, _format_profile_detail(
            merged,
            is_recording = True,
            active_model_info = active_model_info,
        )


async def rename_profile_for_caller(
    profile_id: str,
    new_name: str,
    *,
    llama_backend: Any,
    live_snapshot: dict[str, Any],
) -> Optional[dict[str, Any]]:
    if not valid_profile_id(profile_id):
        return None
    clean_name = sanitize_profile_name(new_name)
    lock = _lifecycle_lock_for(llama_backend) if llama_backend is not None else None
    if lock is not None:
        await lock.acquire()
    try:
        loaded = await asyncio.to_thread(load_saved_profile, profile_id)
        if loaded is None:
            return None
        loaded["name"] = clean_name
        loaded["updated_at"] = llama_experts._utc_now_iso()
        saved = await asyncio.to_thread(save_profile_record, loaded)

        binding = _caller_binding(llama_backend)
        is_rec = False
        if binding is not None and binding.profile_id == profile_id:
            with _binding_lock:
                binding.base_record["name"] = clean_name
                binding.base_record["updated_at"] = saved["updated_at"]
            if live_snapshot.get("status") == "ok":
                is_rec = bool(live_snapshot.get("recording", False))
                merged = merge_expert_snapshots(
                    binding.base_record, live_snapshot, strict_norms = False
                )
                saved = await asyncio.to_thread(_save_for_binding_owner, binding, merged)

        active_model_info = (
            live_snapshot.get("model")
            if live_snapshot.get("status") == "ok" and isinstance(live_snapshot.get("model"), dict)
            else None
        )
        return _format_profile_detail(
            saved,
            is_recording = is_rec,
            active_model_info = active_model_info,
        )
    finally:
        if lock is not None:
            lock.release()


async def delete_profile_for_caller(
    profile_id: str,
    *,
    llama_backend: Any,
    client: Optional[httpx.AsyncClient] = None,
) -> bool:
    if not valid_profile_id(profile_id):
        return False
    lock = _lifecycle_lock_for(llama_backend) if llama_backend is not None else None
    if lock is not None:
        await lock.acquire()
    try:
        # Check caller ownership in studio.db BEFORE touching any active llama-server recording!
        existing = await asyncio.to_thread(load_saved_profile, profile_id)
        if existing is None:
            return False

        binding = _caller_binding(llama_backend)
        if binding is not None and binding.profile_id == profile_id:
            await llama_experts._post_llama_control(
                llama_backend, "pause", client = client
            )
            await llama_experts._post_llama_control(
                llama_backend, "reset", client = client
            )
            _set_binding(llama_backend, None)

        return await asyncio.to_thread(delete_saved_profile_row, profile_id)
    finally:
        if lock is not None:
            lock.release()


def import_profile_document(
    raw_doc: dict[str, Any],
    *,
    name: Optional[str] = None,
    merge_into_id: Optional[str] = None,
    active_model_info: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Validate an exported JSON Profile v1.0 document and import or merge it into studio.db."""
    if not isinstance(raw_doc, dict):
        raise ValueError("Imported profile must be a JSON object.")
    schema = str(raw_doc.get("schema_version") or "")
    if schema != "1.0":
        raise ValueError(f"Unsupported profile schema_version '{schema}' (expected '1.0').")

    source = raw_doc.get("source") if isinstance(raw_doc.get("source"), dict) else {}
    norms_enabled = bool(
        raw_doc.get("norms_enabled", source.get("norms_enabled", False))
    )
    model = normalize_model_metadata(raw_doc.get("model"))
    if not model.get("model_id") or int(model.get("n_experts") or 0) <= 1:
        raise ValueError("Imported profile is missing valid MoE model metadata.")

    raw_tokens = raw_doc.get("tokens") if isinstance(raw_doc.get("tokens"), dict) else {}
    tokens = {
        "prefill": _nonneg_int(raw_tokens.get("prefill") or 0, "tokens.prefill"),
        "decode": _nonneg_int(raw_tokens.get("decode") or 0, "tokens.decode"),
    }
    layers = validate_and_normalize_layers(
        raw_doc.get("layers"),
        norms_enabled = norms_enabled,
        default_n_experts = int(model.get("n_experts") or 0),
        default_n_expert_used = int(model.get("n_expert_used") or 0),
    )
    if not layers:
        raise ValueError("Imported profile contains no MoE layers.")

    duration_s = _nonneg_float(
        raw_doc.get("recording_duration_s", source.get("recording_duration_s", 0.0)) or 0.0,
        "recording_duration_s",
    )
    started_at = (
        raw_doc.get("recording_started_at")
        or source.get("recording_started_at")
        or raw_doc.get("exported_at")
    )
    now_iso = llama_experts._utc_now_iso()

    incoming: dict[str, Any] = {
        "id": uuid.uuid4().hex,
        "name": sanitize_profile_name(
            name or source.get("profile_name") or f"{model['name']} (imported)"
        ),
        "schema_version": llama_experts.SCHEMA_VERSION,
        "created_at": now_iso,
        "updated_at": now_iso,
        "norms_enabled": norms_enabled,
        "recording_started_at": str(started_at) if started_at else now_iso,
        "recording_duration_s": round(duration_s, 2),
        "model": model,
        "tokens": tokens,
        "layers": layers,
    }

    if merge_into_id is not None:
        target = load_saved_profile(merge_into_id)
        if target is None:
            raise KeyError("Target profile not found.")
        if not models_compatible(target.get("model"), model):
            raise ValueError(
                "Imported profile model geometry does not match the target profile."
            )
        merged = merge_expert_snapshots(target, incoming, strict_norms = True)
        if name:
            merged["name"] = sanitize_profile_name(name)
        saved = save_profile_record(merged)
    else:
        saved = save_profile_record(incoming)

    return _format_profile_detail(
        saved,
        is_recording = False,
        active_model_info = active_model_info,
    )
