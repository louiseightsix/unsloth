# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Live MoE expert activation inspection & per-account SQLite profile routes (/api/inference/experts*)."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
from typing import Any, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from pydantic import BaseModel, Field

from auth.authentication import authenticated_via_api_key, get_current_subject
from core.inference import llama_expert_profiles
from core.inference.llama_experts import (
    build_expert_profile_export,
    control_expert_stats,
    fetch_expert_stats,
    resolve_llama_availability,
)
from hub.services.models import account_access
from hub.utils.host_paths import redact_inventory_error_detail, redact_paths_in_text

router = APIRouter()


class ExpertControlRequest(BaseModel):
    action: Literal["start", "pause", "reset"]
    norms: Optional[bool] = None


class StartProfileRequest(BaseModel):
    name: Optional[str] = Field(default = None, max_length = 120)
    norms: bool = False


class RenameProfileRequest(BaseModel):
    name: str = Field(..., min_length = 1, max_length = 120)


class ImportProfileRequest(BaseModel):
    profile: dict[str, Any]
    name: Optional[str] = Field(default = None, max_length = 120)
    merge_into_id: Optional[str] = None


@dataclass(frozen = True)
class _TargetBackendState:
    llama_backend: Any
    active_model: Optional[str]
    hidden: bool
    shared_blocked: bool
    other_engine_active: bool


def _slot_public_model_id(slot_llama: Any, fallback_fn: Any) -> Optional[str]:
    model_id = fallback_fn(slot_llama)
    variant = getattr(slot_llama, "hf_variant", None)
    if model_id and variant and ":" not in model_id:
        return f"{model_id}:{variant}"
    return model_id


def _is_moe_chat_llama(llama_backend: Any) -> bool:
    if llama_backend is None or not getattr(llama_backend, "is_loaded", False):
        return False
    if getattr(llama_backend, "is_diffusion", False) or getattr(
        llama_backend, "_is_diffusion", False
    ):
        return False
    return (getattr(llama_backend, "_n_experts", None) or 0) > 1


def _inspect_active_state(routed_slot: Any = None) -> _TargetBackendState:
    """Resolve the target llama-server instance off the event loop (primary or visible ExtraSlot)."""
    from core.inference import model_slots  # noqa: WPS433
    from routes.inference import (  # noqa: WPS433
        _llama_public_model_id,
        _monitor_active_model,
        _peek_inference_backend,
        get_llama_cpp_backend,
    )

    if routed_slot is not None and getattr(routed_slot, "llama", None) is not None:
        slot_llama = routed_slot.llama
        return _TargetBackendState(
            llama_backend = slot_llama,
            active_model = _slot_public_model_id(slot_llama, _llama_public_model_id),
            hidden = False,
            shared_blocked = False,
            other_engine_active = False,
        )

    llama_backend = get_llama_cpp_backend()
    active_model = _monitor_active_model()
    primary_hidden = bool(account_access.resident_hidden("chat", active_model))
    primary_shared_blocked = bool(
        not primary_hidden
        and account_access.managed_account()
        and (
            account_access.joins_resident_runtime("chat", active_model)
            or account_access.shares_resident_with_others("chat")
        )
    )

    if (
        primary_hidden
        or primary_shared_blocked
        or not _is_moe_chat_llama(llama_backend)
    ):
        visible_slots = model_slots.visible()
        moe_slots = [
            slot for slot in visible_slots if _is_moe_chat_llama(getattr(slot, "llama", None))
        ]
        if moe_slots:
            best = max(moe_slots, key = lambda s: float(getattr(s, "last_used", 0.0) or 0.0))
            return _TargetBackendState(
                llama_backend = best.llama,
                active_model = _slot_public_model_id(best.llama, _llama_public_model_id),
                hidden = False,
                shared_blocked = False,
                other_engine_active = False,
            )
        if primary_hidden:
            loaded_slots = [
                slot
                for slot in visible_slots
                if getattr(getattr(slot, "llama", None), "is_loaded", False)
            ]
            if loaded_slots:
                best = max(
                    loaded_slots, key = lambda s: float(getattr(s, "last_used", 0.0) or 0.0)
                )
                return _TargetBackendState(
                    llama_backend = best.llama,
                    active_model = _slot_public_model_id(best.llama, _llama_public_model_id),
                    hidden = False,
                    shared_blocked = False,
                    other_engine_active = False,
                )
            return _TargetBackendState(
                llama_backend = llama_backend,
                active_model = None,
                hidden = True,
                shared_blocked = False,
                other_engine_active = False,
            )

    if getattr(llama_backend, "is_loaded", False):
        if primary_shared_blocked:
            return _TargetBackendState(
                llama_backend = llama_backend,
                active_model = active_model,
                hidden = False,
                shared_blocked = True,
                other_engine_active = False,
            )
        public_id = active_model or _slot_public_model_id(llama_backend, _llama_public_model_id)
        return _TargetBackendState(
            llama_backend = llama_backend,
            active_model = public_id,
            hidden = False,
            shared_blocked = False,
            other_engine_active = False,
        )

    other_backend = _peek_inference_backend()
    other_active = bool(
        other_backend is not None and getattr(other_backend, "active_model_name", None)
    )
    if not other_active:
        try:
            from core.inference import npu  # noqa: WPS433

            npu_resident = npu.resident()
            if npu_resident is not None:
                other_active = True
                active_model = active_model or getattr(npu_resident, "model_id", None)
        except Exception:
            pass

    return _TargetBackendState(
        llama_backend = llama_backend,
        active_model = active_model,
        hidden = False,
        shared_blocked = False,
        other_engine_active = other_active,
    )


async def _resolve_target_state(requested_model: Optional[str]) -> _TargetBackendState:
    routed = None
    if isinstance(requested_model, str) and requested_model.strip():
        from routes.inference import _route_to_extra_slot  # noqa: WPS433

        routed = await _route_to_extra_slot(requested_model.strip(), touch = False)
    return await asyncio.to_thread(_inspect_active_state, routed)


async def _fetch_live_snapshot(target: _TargetBackendState, *, use_cache: bool = True) -> dict[str, Any]:
    degraded = resolve_llama_availability(
        llama_backend = target.llama_backend,
        active_model = target.active_model,
        hidden = target.hidden,
        other_engine_active = target.other_engine_active,
        shared_blocked = target.shared_blocked,
    )
    if degraded is not None:
        return degraded
    return await fetch_expert_stats(
        target.llama_backend,
        public_model_id = target.active_model,
        use_cache = use_cache,
    )


def _redact_snapshot_for_api_key(payload: dict[str, Any], *, via_api_key: bool) -> dict[str, Any]:
    if not via_api_key:
        return payload
    out = dict(payload)
    if isinstance(out.get("reason"), str):
        out["reason"] = redact_paths_in_text(out["reason"])
    return out


def _raise_expert_http_error(
    status_code: int,
    detail: Any,
    *,
    via_api_key: bool,
) -> None:
    safe_detail = redact_inventory_error_detail(
        detail or "Expert telemetry is not available.",
        via_api_key = via_api_key,
    )
    raise HTTPException(status_code = status_code, detail = safe_detail)


def _serialize_export_off_loop(
    snapshot: dict[str, Any],
    profile_name: Optional[str] = None,
) -> tuple[str, str]:
    profile, filename = build_expert_profile_export(snapshot, profile_name = profile_name)
    return json.dumps(profile, indent = 2) + "\n", filename


@router.get("/experts")
async def get_expert_stats(
    model: Optional[str] = Query(default = None),
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    """Return live per-layer MoE expert activation counts and gating weight sums."""
    _ = current_subject
    target = await _resolve_target_state(model)
    snapshot = await _fetch_live_snapshot(target)
    return _redact_snapshot_for_api_key(snapshot, via_api_key = via_api_key)


@router.post("/experts/control")
async def post_expert_stats_control(
    body: ExpertControlRequest,
    model: Optional[str] = Query(default = None),
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    """Start, pause, or reset MoE expert activation recording on the active llama-server."""
    _ = current_subject
    target = await _resolve_target_state(model)
    if target.shared_blocked:
        _raise_expert_http_error(
            403,
            "Expert telemetry cannot be modified while a model is shared across accounts.",
            via_api_key = via_api_key,
        )
    degraded = resolve_llama_availability(
        llama_backend = target.llama_backend,
        active_model = target.active_model,
        hidden = target.hidden,
        other_engine_active = target.other_engine_active,
        shared_blocked = target.shared_blocked,
    )
    if degraded is not None:
        _raise_expert_http_error(
            409,
            degraded.get("reason") or "Expert telemetry is not available.",
            via_api_key = via_api_key,
        )
    status_code, payload = await control_expert_stats(
        target.llama_backend,
        body.action,
        norms = body.norms,
        public_model_id = target.active_model,
    )
    if status_code != 200:
        _raise_expert_http_error(
            status_code,
            payload.get("detail") or "Failed to update expert telemetry state.",
            via_api_key = via_api_key,
        )
    return _redact_snapshot_for_api_key(payload, via_api_key = via_api_key)


@router.get("/experts/export")
async def export_expert_profile(
    model: Optional[str] = Query(default = None),
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    """Export a fresh portable JSON Profile v1.0 snapshot as a file download."""
    _ = current_subject
    target = await _resolve_target_state(model)
    if target.shared_blocked:
        _raise_expert_http_error(
            403,
            "Expert telemetry cannot be exported while a model is shared across accounts.",
            via_api_key = via_api_key,
        )
    snapshot = await _fetch_live_snapshot(target, use_cache = False)
    if snapshot.get("status") != "ok":
        _raise_expert_http_error(
            409,
            snapshot.get("reason") or "Expert telemetry is not available.",
            via_api_key = via_api_key,
        )
    content, filename = await asyncio.to_thread(_serialize_export_off_loop, snapshot)
    return Response(
        content = content,
        media_type = "application/json",
        headers = {
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Cache-Control": "no-store",
        },
    )


@router.get("/experts/profiles")
async def list_expert_profiles_route(
    selected_id: Optional[str] = Query(default = None),
    model: Optional[str] = Query(default = None),
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    """Return atomic `{ live, profiles, selected }` scoped to the caller's studio.db."""
    _ = current_subject
    target = await _resolve_target_state(model)
    live_snap = await _fetch_live_snapshot(target)
    bundle = await llama_expert_profiles.sync_caller_live_and_profiles(
        target.llama_backend,
        live_snap,
        selected_id = selected_id,
    )
    if via_api_key and isinstance(bundle.get("live"), dict):
        bundle["live"] = _redact_snapshot_for_api_key(bundle["live"], via_api_key = True)
    return bundle


@router.post("/experts/profiles/start")
async def post_start_expert_profile(
    body: StartProfileRequest,
    model: Optional[str] = Query(default = None),
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    """Create a new per-account SQLite expert profile and start recording."""
    _ = current_subject
    target = await _resolve_target_state(model)
    if target.shared_blocked or account_access.shares_resident_with_others("chat"):
        _raise_expert_http_error(
            403,
            "Saved expert profiling requires an exclusive (unshared) MoE model.",
            via_api_key = via_api_key,
        )
    degraded = resolve_llama_availability(
        llama_backend = target.llama_backend,
        active_model = target.active_model,
        hidden = target.hidden,
        other_engine_active = target.other_engine_active,
        shared_blocked = target.shared_blocked,
    )
    if degraded is not None:
        _raise_expert_http_error(
            409,
            degraded.get("reason") or "Expert telemetry is not available.",
            via_api_key = via_api_key,
        )
    status_code, payload = await llama_expert_profiles.start_new_profile(
        target.llama_backend,
        name = body.name,
        norms = body.norms,
        public_model_id = target.active_model,
    )
    if status_code != 200:
        _raise_expert_http_error(
            status_code,
            payload.get("detail") or "Failed to start expert profile recording.",
            via_api_key = via_api_key,
        )
    return payload


@router.post("/experts/profiles/stop")
async def post_stop_expert_profile(
    model: Optional[str] = Query(default = None),
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    """Pause active recording and flush merged counters to the caller's studio.db."""
    _ = current_subject
    target = await _resolve_target_state(model)
    if target.shared_blocked:
        _raise_expert_http_error(
            403,
            "Expert telemetry cannot be modified while a model is shared across accounts.",
            via_api_key = via_api_key,
        )
    try:
        stopped = await llama_expert_profiles.stop_active_profile(
            target.llama_backend,
            public_model_id = target.active_model,
        )
    except PermissionError as exc:
        _raise_expert_http_error(403, str(exc), via_api_key = via_api_key)
    return {"stopped": stopped is not None, "profile": stopped}


@router.post("/experts/profiles/import")
async def post_import_expert_profile(
    body: ImportProfileRequest,
    model: Optional[str] = Query(default = None),
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    """Import an exported JSON Profile v1.0 (or merge it into an existing profile)."""
    _ = current_subject
    target = await _resolve_target_state(model)
    live_snap = await _fetch_live_snapshot(target)
    active_model_info = (
        live_snap.get("model")
        if live_snap.get("status") == "ok" and isinstance(live_snap.get("model"), dict)
        else None
    )
    try:
        detail = await asyncio.to_thread(
            llama_expert_profiles.import_profile_document,
            body.profile,
            name = body.name,
            merge_into_id = body.merge_into_id,
            active_model_info = active_model_info,
        )
    except KeyError as exc:
        _raise_expert_http_error(404, str(exc), via_api_key = via_api_key)
    except ValueError as exc:
        _raise_expert_http_error(400, str(exc), via_api_key = via_api_key)
    return detail


@router.get("/experts/profiles/{profile_id}")
async def get_expert_profile_detail_route(
    profile_id: str,
    model: Optional[str] = Query(default = None),
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    """Return full per-layer counts, weights, and norms for a saved profile in caller's studio.db."""
    _ = current_subject
    target = await _resolve_target_state(model)
    live_snap = await _fetch_live_snapshot(target)
    detail = await llama_expert_profiles.get_profile_detail_for_caller(
        profile_id,
        llama_backend = target.llama_backend,
        live_snapshot = live_snap,
    )
    if detail is None:
        _raise_expert_http_error(404, "Expert profile not found.", via_api_key = via_api_key)
    return detail


@router.post("/experts/profiles/{profile_id}/resume")
async def post_resume_expert_profile(
    profile_id: str,
    model: Optional[str] = Query(default = None),
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    """Resume accumulating live telemetry into an existing saved profile owned by the caller."""
    _ = current_subject
    existing = await asyncio.to_thread(llama_expert_profiles.load_saved_profile, profile_id)
    if existing is None:
        _raise_expert_http_error(404, "Expert profile not found.", via_api_key = via_api_key)

    target = await _resolve_target_state(model)
    if target.shared_blocked or account_access.shares_resident_with_others("chat"):
        _raise_expert_http_error(
            403,
            "Saved expert profiling requires an exclusive (unshared) MoE model.",
            via_api_key = via_api_key,
        )
    degraded = resolve_llama_availability(
        llama_backend = target.llama_backend,
        active_model = target.active_model,
        hidden = target.hidden,
        other_engine_active = target.other_engine_active,
        shared_blocked = target.shared_blocked,
    )
    if degraded is not None:
        _raise_expert_http_error(
            409,
            degraded.get("reason") or "Expert telemetry is not available.",
            via_api_key = via_api_key,
        )
    status_code, payload = await llama_expert_profiles.resume_saved_profile(
        target.llama_backend,
        existing_record = existing,
        public_model_id = target.active_model,
    )
    if status_code != 200:
        _raise_expert_http_error(
            status_code,
            payload.get("detail") or "Failed to resume expert profile.",
            via_api_key = via_api_key,
        )
    return payload


@router.patch("/experts/profiles/{profile_id}")
async def patch_expert_profile_route(
    profile_id: str,
    body: RenameProfileRequest,
    model: Optional[str] = Query(default = None),
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    """Rename a saved expert profile in the caller's studio.db."""
    _ = current_subject
    target = await _resolve_target_state(model)
    live_snap = await _fetch_live_snapshot(target)
    updated = await llama_expert_profiles.rename_profile_for_caller(
        profile_id,
        body.name,
        llama_backend = target.llama_backend,
        live_snapshot = live_snap,
    )
    if updated is None:
        _raise_expert_http_error(404, "Expert profile not found.", via_api_key = via_api_key)
    return updated


@router.delete("/experts/profiles/{profile_id}")
async def delete_expert_profile_route(
    profile_id: str,
    model: Optional[str] = Query(default = None),
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    """Delete a saved expert profile from the caller's studio.db."""
    _ = current_subject
    target = await _resolve_target_state(model)
    deleted = await llama_expert_profiles.delete_profile_for_caller(
        profile_id,
        llama_backend = target.llama_backend,
    )
    if not deleted:
        _raise_expert_http_error(404, "Expert profile not found.", via_api_key = via_api_key)
    return {"deleted": True, "id": profile_id}


@router.get("/experts/profiles/{profile_id}/export")
async def export_saved_expert_profile_route(
    profile_id: str,
    model: Optional[str] = Query(default = None),
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    """Download a saved (or live-merged) expert profile as portable JSON Profile v1.0."""
    _ = current_subject
    target = await _resolve_target_state(model)
    live_snap = await _fetch_live_snapshot(target, use_cache = False)
    detail = await llama_expert_profiles.get_profile_detail_for_caller(
        profile_id,
        llama_backend = target.llama_backend,
        live_snapshot = live_snap,
    )
    if detail is None:
        _raise_expert_http_error(404, "Expert profile not found.", via_api_key = via_api_key)
    content, filename = await asyncio.to_thread(
        _serialize_export_off_loop,
        detail,
        detail.get("name"),
    )
    return Response(
        content = content,
        media_type = "application/json",
        headers = {
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Cache-Control": "no-store",
        },
    )
