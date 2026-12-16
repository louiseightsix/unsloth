# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Unit tests for MoE expert telemetry client normalization, caching, and /api/inference/experts* routes."""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auth.authentication import authenticated_via_api_key, get_current_subject
from core.inference import llama_experts
from routes import experts as experts_routes


def _sample_server_payload(
    *,
    recording: bool = True,
    norms_enabled: bool = False,
    emit_zero_norms: bool = False,
    prefill: int = 12,
    decode: int = 40,
) -> dict:
    p0: dict = {"counts": [10, 8, 6, 0], "weight_sum": [3.5, 2.8, 1.9, 0.0]}
    d0: dict = {"counts": [38, 30, 12, 0], "weight_sum": [14.2, 10.5, 3.1, 0.0]}
    p15: dict = {"counts": [1, 1, 0, 0], "weight_sum": [0.6, 0.4, 0.0, 0.0]}
    d15: dict = {"counts": [40, 20, 15, 5], "weight_sum": [15.0, 7.2, 4.9, 1.2]}
    if norms_enabled:
        p0["weighted_norm_sum"] = [7.0, 5.6, 3.8, 0.0]
        d0["weighted_norm_sum"] = [28.4, 21.0, 6.2, 0.0]
        p15["weighted_norm_sum"] = [1.2, 0.8, 0.0, 0.0]
        d15["weighted_norm_sum"] = [30.0, 14.4, 9.8, 2.4]
    elif emit_zero_norms:
        for bucket in (p0, d0, p15, d15):
            bucket["weighted_norm_sum"] = [0.0, 0.0, 0.0, 0.0]

    return {
        "schema_version": "1.0",
        "recording": recording,
        "norms_enabled": norms_enabled,
        "is_moe": True,
        "model": {
            "name": r"C:\Users\secret\models\OLMoE-1B-7B-Q4_K_M.gguf",
            "architecture": "olmoe",
            "n_layers": 16,
            "n_moe_layers": 2,
            "n_experts": 4,
            "n_expert_used": 2,
            "n_expert_groups": 0,
            "n_group_used": 0,
        },
        "tokens": {"prefill": prefill, "decode": decode},
        "layers": [
            {
                "layer_idx": 0,
                "n_experts": 4,
                "n_expert_used": 2,
                "prefill": p0,
                "decode": d0,
            },
            {
                "layer_idx": 15,
                "n_experts": 4,
                "n_expert_used": 2,
                "prefill": p15,
                "decode": d15,
            },
        ],
    }


def _fake_backend(**overrides) -> SimpleNamespace:
    defaults = dict(
        is_loaded = True,
        is_diffusion = False,
        base_url = "http://127.0.0.1:18089",
        _auth_headers = {"Authorization": "Bearer secret-loopback"},
        _n_experts = 4,
        _gguf_path = "/Users/secret/models/OLMoE-1B-7B-Q4_K_M.gguf",
        _process = SimpleNamespace(pid = 4242),
        _expert_stats_supported = True,
        _expert_stats_enabled = True,
        _expert_stats_record_on_start = False,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def test_resolve_availability_degraded_states():
    llama_experts.reset_session_cache()

    # No model loaded
    r = llama_experts.resolve_llama_availability(
        llama_backend = _fake_backend(is_loaded = False),
        active_model = None,
        hidden = False,
        other_engine_active = False,
    )
    assert r["status"] == "no_model"

    # Resident hidden from current account
    r = llama_experts.resolve_llama_availability(
        llama_backend = _fake_backend(),
        active_model = "owner/model",
        hidden = True,
        other_engine_active = False,
    )
    assert r["status"] == "no_model"
    assert r["model"] is None

    # Shared resident blocked for managed non-loader account
    r = llama_experts.resolve_llama_availability(
        llama_backend = _fake_backend(),
        active_model = "owner/model",
        hidden = False,
        other_engine_active = False,
        shared_blocked = True,
    )
    assert r["status"] == "unavailable"

    # Diffusion runner inside LlamaCppBackend -> unsupported_engine (not unsupported_binary)
    r = llama_experts.resolve_llama_availability(
        llama_backend = _fake_backend(is_diffusion = True, _expert_stats_supported = False),
        active_model = "unsloth/DiffusionGemma-GGUF",
        hidden = False,
        other_engine_active = False,
    )
    assert r["status"] == "unsupported_engine"

    # Non-llama.cpp engine active (e.g. MLX / vLLM / NPU)
    r = llama_experts.resolve_llama_availability(
        llama_backend = _fake_backend(is_loaded = False),
        active_model = "mlx-community/Qwen3-30B-A3B",
        hidden = False,
        other_engine_active = True,
    )
    assert r["status"] == "unsupported_engine"

    # Dense GGUF model
    r = llama_experts.resolve_llama_availability(
        llama_backend = _fake_backend(_n_experts = 0),
        active_model = "unsloth/Llama-3.2-3B-Instruct-GGUF",
        hidden = False,
        other_engine_active = False,
    )
    assert r["status"] == "not_moe"

    # Unsupported binary (older llama-server)
    r = llama_experts.resolve_llama_availability(
        llama_backend = _fake_backend(_expert_stats_supported = False, _expert_stats_enabled = False),
        active_model = "bartowski/OLMoE-1B-7B-0924-Instruct-GGUF:Q4_K_M",
        hidden = False,
        other_engine_active = False,
    )
    assert r["status"] == "unsupported_binary"
    assert "LLAMA_SERVER_PATH" not in r["reason"]

    # Disabled via UNSLOTH_EXPERT_STATS=0
    r = llama_experts.resolve_llama_availability(
        llama_backend = _fake_backend(_expert_stats_enabled = False),
        active_model = "bartowski/OLMoE-1B-7B-0924-Instruct-GGUF:Q4_K_M",
        hidden = False,
        other_engine_active = False,
    )
    assert r["status"] == "unavailable"
    assert "--no-expert-stats" not in r["reason"]

    # Ready MoE model
    assert (
        llama_experts.resolve_llama_availability(
            llama_backend = _fake_backend(),
            active_model = "bartowski/OLMoE-1B-7B-0924-Instruct-GGUF:Q4_K_M",
            hidden = False,
            other_engine_active = False,
        )
        is None
    )


def test_normalize_strips_zero_norms_hides_paths_and_handles_hf_blobs():
    llama_experts.reset_session_cache()

    # Resolved HF cache symlink pointing to a 64-hex blob must not leak the raw hash as model name.
    blob_hash = "a" * 64
    backend = _fake_backend(
        _gguf_path = f"/home/secret/.cache/huggingface/hub/models--unsloth--OLMoE/blobs/{blob_hash}",
        _expert_stats_record_on_start = True,
    )
    snap = llama_experts.normalize_server_snapshot(
        _sample_server_payload(recording = True, norms_enabled = False, emit_zero_norms = True),
        llama_backend = backend,
        public_model_id = "bartowski/OLMoE-1B-7B-0924-Instruct-GGUF:Q4_K_M",
    )

    assert snap["status"] == "ok"
    assert snap["recording"] is True
    assert snap["norms_enabled"] is False
    assert snap["recording_started_at"] is not None
    assert snap["model"]["name"] == "bartowski/OLMoE-1B-7B-0924-Instruct-GGUF:Q4_K_M"
    assert blob_hash not in json.dumps(snap)
    assert "secret" not in json.dumps(snap)
    # Fake zero weighted_norm_sum arrays emitted when norms_enabled=False are stripped.
    for layer in snap["layers"]:
        assert "weighted_norm_sum" not in layer["prefill"]
        assert "weighted_norm_sum" not in layer["decode"]

    # When norms_enabled=True, weighted_norm_sum arrays are preserved.
    snap_norms = llama_experts.normalize_server_snapshot(
        _sample_server_payload(recording = True, norms_enabled = True),
        llama_backend = backend,
        public_model_id = "bartowski/OLMoE-1B-7B-0924-Instruct-GGUF:Q4_K_M",
    )
    assert snap_norms["norms_enabled"] is True
    assert snap_norms["layers"][0]["decode"]["weighted_norm_sum"] == [28.4, 21.0, 6.2, 0.0]

    # Process respawn rotates session_id automatically without mutating LlamaCppBackend fields.
    first_sid = snap["session_id"]
    backend._process = SimpleNamespace(pid = 9999)
    snap_respawned = llama_experts.normalize_server_snapshot(
        _sample_server_payload(recording = False),
        llama_backend = backend,
        public_model_id = "bartowski/OLMoE-1B-7B-0924-Instruct-GGUF:Q4_K_M",
    )
    assert snap_respawned["session_id"] != first_sid

    profile, filename = llama_experts.build_expert_profile_export(snap, engine_version = "b9999")
    assert profile["schema_version"] == "1.0"
    assert profile["source"]["app"] == "unsloth-studio"
    assert profile["source"]["engine"] == "llama.cpp"
    assert profile["source"]["engine_version"] == "b9999"
    assert profile["tokens"] == {"prefill": 12, "decode": 40}
    assert filename.endswith(".json")
    assert "/" not in filename


def test_experts_routes_caching_control_norms_rejection_and_export(monkeypatch):
    llama_experts.reset_session_cache()
    backend = _fake_backend()
    state = {"recording": False, "norms": False, "supports_norms": False, "prefill": 12, "decode": 40}
    seen_auth: list[str | None] = []
    get_count = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        seen_auth.append(request.headers.get("authorization"))
        if request.url.path == "/experts" and request.method == "GET":
            get_count["n"] += 1
            return httpx.Response(
                200,
                json = _sample_server_payload(
                    recording = state["recording"],
                    norms_enabled = state["norms"],
                    emit_zero_norms = True,
                    prefill = state["prefill"],
                    decode = state["decode"],
                ),
            )
        if request.url.path == "/experts/control" and request.method == "POST":
            body = json.loads(request.content.decode())
            action = body["action"]
            if action == "start":
                state["recording"] = True
                if state["supports_norms"] and "norms" in body:
                    state["norms"] = bool(body["norms"])
            elif action == "pause":
                state["recording"] = False
            elif action == "reset":
                state["prefill"] = 0
                state["decode"] = 0
            return httpx.Response(200, json = {"ok": True, "recording": state["recording"]})
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    mock_client = httpx.AsyncClient(transport = transport)
    monkeypatch.setattr(llama_experts.llama_http, "nonstreaming_client", lambda: mock_client)
    monkeypatch.setattr(llama_experts, "get_llama_engine_version", lambda: "b9876")
    monkeypatch.setattr(
        experts_routes,
        "_inspect_active_state",
        lambda _routed = None: experts_routes._TargetBackendState(
            llama_backend = backend,
            active_model = "bartowski/OLMoE-1B-7B-0924-Instruct-GGUF:Q4_K_M",
            hidden = False,
            shared_blocked = False,
            other_engine_active = False,
        ),
    )

    app = FastAPI()
    app.dependency_overrides[get_current_subject] = lambda: "owner"
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    app.include_router(experts_routes.router, prefix = "/api/inference")
    client = TestClient(app)

    # Back-to-back GET /experts calls coalesce within the 0.5s TTL floor.
    r1 = client.get("/api/inference/experts")
    r2 = client.get("/api/inference/experts")
    assert r1.status_code == 200 and r2.status_code == 200
    assert get_count["n"] == 1
    initial_sid = r1.json()["session_id"]

    # Requesting norms=True against a build without norm support pauses and returns 409.
    r_bad_norms = client.post(
        "/api/inference/experts/control", json = {"action": "start", "norms": True}
    )
    assert r_bad_norms.status_code == 409
    assert state["recording"] is False

    # Enable norm support on mock server and start with norms=True.
    state["supports_norms"] = True
    r_start = client.post(
        "/api/inference/experts/control", json = {"action": "start", "norms": True}
    )
    assert r_start.status_code == 200
    assert r_start.json()["recording"] is True
    assert r_start.json()["norms_enabled"] is True

    # Export bypasses the 0.5s poll cache for an atomic fresh snapshot.
    before_export_gets = get_count["n"]
    r_exp = client.get("/api/inference/experts/export")
    assert r_exp.status_code == 200
    assert get_count["n"] == before_export_gets + 1
    assert "attachment; filename=" in r_exp.headers["content-disposition"]
    exported = r_exp.json()
    assert exported["schema_version"] == "1.0"
    assert exported["source"]["engine_version"] == "b9876"
    assert exported["tokens"] == {"prefill": 12, "decode": 40}

    # Reset rotates session_id and zeroes tokens.
    r_reset = client.post("/api/inference/experts/control", json = {"action": "reset"})
    assert r_reset.status_code == 200
    assert r_reset.json()["tokens"] == {"prefill": 0, "decode": 0}
    assert r_reset.json()["session_id"] != initial_sid

    assert seen_auth and all(h == "Bearer secret-loopback" for h in seen_auth)


def test_shared_resident_blocks_managed_account_control_and_export(monkeypatch):
    llama_experts.reset_session_cache()
    backend = _fake_backend()
    monkeypatch.setattr(
        experts_routes,
        "_inspect_active_state",
        lambda _routed = None: experts_routes._TargetBackendState(
            llama_backend = backend,
            active_model = "owner/Qwen3-30B-A3B-GGUF",
            hidden = False,
            shared_blocked = True,
            other_engine_active = False,
        ),
    )

    app = FastAPI()
    app.dependency_overrides[get_current_subject] = lambda: "alice"
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    app.include_router(experts_routes.router, prefix = "/api/inference")
    client = TestClient(app)

    r_get = client.get("/api/inference/experts")
    assert r_get.status_code == 200
    assert r_get.json()["status"] == "unavailable"

    r_ctrl = client.post("/api/inference/experts/control", json = {"action": "reset"})
    assert r_ctrl.status_code == 403

    r_exp = client.get("/api/inference/experts/export")
    assert r_exp.status_code == 403


def test_normalize_sorts_layers_by_layer_idx():
    llama_experts.reset_session_cache()
    backend = _fake_backend()
    payload = _sample_server_payload(recording = False)
    payload["layers"] = list(reversed(payload["layers"]))

    snap = llama_experts.normalize_server_snapshot(
        payload,
        llama_backend = backend,
        public_model_id = "bartowski/OLMoE-1B-7B-0924-Instruct-GGUF:Q4_K_M",
    )
    assert [layer["layer_idx"] for layer in snap["layers"]] == [0, 15]


def test_sqlite_profiles_lifecycle_cross_account_isolation_and_reload_preservation(
    tmp_path, monkeypatch
):
    from core.inference import llama_expert_profiles
    from storage import studio_db
    from utils.account_context import AccountContext, OWNER, run_as
    from utils.paths import storage_roots

    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio_home"))
    studio_db.reset_schema_state_for_tests()
    llama_experts.reset_session_cache()
    llama_expert_profiles.reset_active_profile_bindings()

    alice_root = tmp_path / "studio_home" / "accounts" / "alice-id"
    bob_root = tmp_path / "studio_home" / "accounts" / "bob-id"
    alice = AccountContext("alice-id", "user", alice_root, alice_root / "projects")
    bob = AccountContext("bob-id", "user", bob_root, bob_root / "projects")
    _ = storage_roots

    backend = _fake_backend()
    state = {"recording": False, "norms": False, "prefill": 0, "decode": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/experts" and request.method == "GET":
            return httpx.Response(
                200,
                json = _sample_server_payload(
                    recording = state["recording"],
                    norms_enabled = state["norms"],
                    prefill = state["prefill"],
                    decode = state["decode"],
                ),
            )
        if request.url.path == "/experts/control" and request.method == "POST":
            body = json.loads(request.content.decode())
            act = body["action"]
            if act == "start":
                state["recording"] = True
                state["norms"] = bool(body.get("norms", False))
            elif act == "pause":
                state["recording"] = False
            elif act == "reset":
                state["prefill"] = 0
                state["decode"] = 0
            return httpx.Response(200, json = {"ok": True, "recording": state["recording"]})
        return httpx.Response(404)

    mock_client = httpx.AsyncClient(transport = httpx.MockTransport(handler))
    monkeypatch.setattr(llama_experts.llama_http, "nonstreaming_client", lambda: mock_client)
    monkeypatch.setattr(llama_experts, "get_llama_engine_version", lambda: "b9900")
    monkeypatch.setattr(
        experts_routes,
        "_inspect_active_state",
        lambda _routed = None: experts_routes._TargetBackendState(
            llama_backend = backend,
            active_model = "bartowski/OLMoE-1B-7B-0924-Instruct-GGUF:Q4_K_M",
            hidden = False,
            shared_blocked = False,
            other_engine_active = False,
        ),
    )

    active_ctx = {"acc": alice}

    app = FastAPI()

    async def _with_account_dep():
        return active_ctx["acc"].account_id

    app.dependency_overrides[get_current_subject] = _with_account_dep
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    app.include_router(experts_routes.router, prefix = "/api/inference")
    client = TestClient(app)

    # 1. Alice starts a new saved profile and records 12 prefill + 40 decode tokens.
    r_start = run_as(
        alice,
        lambda: client.post(
            "/api/inference/experts/profiles/start",
            json = {"name": "Alice Coding Workload", "norms": True},
        ),
    )
    assert r_start.status_code == 200
    alice_pid = r_start.json()["id"]
    assert r_start.json()["is_recording"] is True
    assert r_start.json()["norms_enabled"] is True

    state["prefill"] = 12
    state["decode"] = 40

    # 2. Cross-account isolation while Alice is actively recording:
    # Bob and Owner must NEVER see Alice's active_profile_id, read her profile, poison Bob's DB,
    # or delete Alice's recording!
    active_ctx["acc"] = bob
    bob_bundle = run_as(bob, lambda: client.get("/api/inference/experts/profiles")).json()
    assert bob_bundle["live"]["active_profile_id"] is None
    assert bob_bundle["profiles"] == []
    assert bob_bundle["selected"] is None
    assert (
        run_as(bob, lambda: client.get(f"/api/inference/experts/profiles/{alice_pid}")).status_code
        == 404
    )
    assert (
        run_as(
            bob, lambda: client.delete(f"/api/inference/experts/profiles/{alice_pid}")
        ).status_code
        == 404
    )

    active_ctx["acc"] = OWNER
    owner_bundle = run_as(OWNER, lambda: client.get("/api/inference/experts/profiles")).json()
    assert owner_bundle["live"]["active_profile_id"] is None
    assert owner_bundle["profiles"] == []

    # 3. Alice stops recording -> 12/40 tokens saved in Alice's studio.db.
    active_ctx["acc"] = alice
    r_stop = run_as(alice, lambda: client.post("/api/inference/experts/profiles/stop"))
    assert r_stop.status_code == 200
    assert r_stop.json()["profile"]["tokens"] == {"prefill": 12, "decode": 40}

    # 4. Alice resumes the profile, generates 8 prefill + 60 decode tokens WITHOUT polling Monitor,
    # and then the same MoE model reloads (new _process, recording=False, tokens=0).
    r_resume = run_as(
        alice,
        lambda: client.post(f"/api/inference/experts/profiles/{alice_pid}/resume"),
    )
    assert r_resume.status_code == 200
    state["prefill"] = 8
    state["decode"] = 60

    # Simulate pre-kill sync flush using a patched httpx.Client before process swap.
    class _SyncClientStub:
        def __init__(self, **_kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def get(self, _url, headers = None):
            _ = headers
            return httpx.Response(
                200,
                json = _sample_server_payload(
                    recording = True,
                    norms_enabled = True,
                    prefill = state["prefill"],
                    decode = state["decode"],
                ),
            )

    monkeypatch.setattr(llama_expert_profiles.httpx, "Client", _SyncClientStub)
    llama_expert_profiles.flush_and_clear_active_expert_profile_sync(backend)

    # New llama-server process starts paused at 0 tokens for the same MoE model:
    backend._process = SimpleNamespace(pid = 7777)
    state["recording"] = False
    state["prefill"] = 0
    state["decode"] = 0

    # Polling after reload MUST preserve all 20 prefill + 100 decode tokens (never wipe to 0!).
    alice_after_reload = run_as(
        alice,
        lambda: client.get(
            f"/api/inference/experts/profiles?selected_id={alice_pid}"
        ),
    ).json()
    assert alice_after_reload["selected"]["tokens"] == {"prefill": 20, "decode": 100}

    # 5. Export v1.0 JSON and test standalone Import + Merge-into-profile + mismatched-norms guard.
    r_export = run_as(
        alice,
        lambda: client.get(f"/api/inference/experts/profiles/{alice_pid}/export"),
    )
    assert r_export.status_code == 200
    exported_doc = r_export.json()
    assert exported_doc["tokens"] == {"prefill": 20, "decode": 100}

    r_import = run_as(
        alice,
        lambda: client.post(
            "/api/inference/experts/profiles/import",
            json = {"profile": exported_doc, "name": "Imported Copy"},
        ),
    )
    assert r_import.status_code == 200
    imported_id = r_import.json()["id"]
    assert imported_id != alice_pid
    assert r_import.json()["tokens"] == {"prefill": 20, "decode": 100}

    # Merging compatible norms=True document into Imported Copy doubles its tokens cleanly.
    r_merge = run_as(
        alice,
        lambda: client.post(
            "/api/inference/experts/profiles/import",
            json = {"profile": exported_doc, "merge_into_id": imported_id},
        ),
    )
    assert r_merge.status_code == 200
    assert r_merge.json()["tokens"] == {"prefill": 40, "decode": 200}

    # Merging a norms=False document into a norms=True profile is rejected (400) rather than
    # corrupting weighted_norm_sum denominators.
    router_only_doc = json.loads(json.dumps(exported_doc))
    router_only_doc["source"]["norms_enabled"] = False
    r_bad_merge = run_as(
        alice,
        lambda: client.post(
            "/api/inference/experts/profiles/import",
            json = {"profile": router_only_doc, "merge_into_id": imported_id},
        ),
    )
    assert r_bad_merge.status_code == 400

