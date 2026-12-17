# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Unit tests for llama-server --expert-stats capability probing and launch flag gating."""

from __future__ import annotations

import subprocess

import core.inference.llama_cpp as llama_cpp_mod
from core.inference.llama_cpp import (
    LlamaCppBackend,
    _expert_stats_flags,
    _expert_stats_launch_state,
)


def test_capability_probe_detects_expert_stats_cross_platform(tmp_path, monkeypatch):
    """Stubs subprocess.run rather than POSIX shebang scripts so Windows CI runs this suite too."""
    monkeypatch.setattr(LlamaCppBackend, "_capability_cache", {})
    monkeypatch.setattr(LlamaCppBackend, "_capability_retry_after", {})

    bin_with = tmp_path / "llama-server-with"
    bin_without = tmp_path / "llama-server-without"
    bin_removed = tmp_path / "llama-server-removed"
    bin_failed = tmp_path / "llama-server-failed"
    for p in (bin_with, bin_without, bin_removed, bin_failed):
        p.write_bytes(b"stub")

    outputs = {
        str(bin_with): subprocess.CompletedProcess(
            args = [str(bin_with), "--help"],
            returncode = 0,
            stdout = (
                "--metrics                              enable prometheus compatible metrics endpoint\n"
                "--expert-stats                         enable MoE expert activation telemetry endpoints\n"
                "                                       (/experts, /experts/control) (default: disabled)\n"
                "                                       (env: LLAMA_ARG_ENDPOINT_EXPERT_STATS)\n"
            ),
            stderr = "",
        ),
        str(bin_without): subprocess.CompletedProcess(
            args = [str(bin_without), "--help"],
            returncode = 0,
            stdout = "--metrics                              enable prometheus compatible metrics endpoint\n",
            stderr = "",
        ),
        str(bin_removed): subprocess.CompletedProcess(
            args = [str(bin_removed), "--help"],
            returncode = 0,
            stdout = "--expert-stats                         argument has been removed\n",
            stderr = "",
        ),
        str(bin_failed): subprocess.CompletedProcess(
            args = [str(bin_failed), "--help"],
            returncode = 1,
            stdout = "--expert-stats                         enable MoE expert activation telemetry\n",
            stderr = "fatal error",
        ),
    }

    def fake_run(cmd, *args, **kwargs):
        return outputs[cmd[0]]

    monkeypatch.setattr(llama_cpp_mod.subprocess, "run", fake_run)

    caps_with = LlamaCppBackend.probe_server_capabilities(str(bin_with))
    caps_without = LlamaCppBackend.probe_server_capabilities(str(bin_without))
    caps_removed = LlamaCppBackend.probe_server_capabilities(str(bin_removed))
    caps_failed = LlamaCppBackend.probe_server_capabilities(str(bin_failed))
    caps_missing = LlamaCppBackend.probe_server_capabilities(str(tmp_path / "missing"))

    assert caps_with["help_probe_ok"] is True
    assert caps_with["supports_expert_stats"] is True
    assert caps_without["help_probe_ok"] is True
    assert caps_without["supports_expert_stats"] is False
    assert caps_removed["supports_expert_stats"] is False
    assert caps_failed["help_probe_ok"] is False
    assert caps_failed["supports_expert_stats"] is False
    assert caps_missing["supports_expert_stats"] is False


def test_expert_stats_flags_and_launch_state_matrix():
    caps_on = {"supports_expert_stats": True}
    caps_off = {"supports_expert_stats": False}

    # MoE model + supported binary -> auto-emits --expert-stats (paused by default).
    emitted = _expert_stats_flags(caps_on, 64, extra_args = None, env = {})
    assert emitted == ["--expert-stats"]
    assert _expert_stats_launch_state(caps_on, emitted, None, env = {}) == (True, True, False)

    # Dense models (n_experts <= 1 or None) do not auto-emit --expert-stats.
    assert _expert_stats_flags(caps_on, 0, extra_args = None, env = {}) == []
    assert _expert_stats_flags(caps_on, 1, extra_args = None, env = {}) == []
    assert _expert_stats_flags(caps_on, None, extra_args = None, env = {}) == []
    assert _expert_stats_launch_state(caps_on, [], None, env = {}) == (True, False, False)

    # Unsupported binary never emits --expert-stats even for MoE models.
    assert _expert_stats_flags(caps_off, 128, extra_args = None, env = {}) == []
    assert _expert_stats_launch_state(caps_off, [], ["--expert-stats"], env = {}) == (
        False,
        False,
        False,
    )

    # Operator kill switch UNSLOTH_EXPERT_STATS=0 suppresses auto-emission cleanly without passing
    # a non-existent --no-expert-stats CLI flag to llama-server.
    for val in ("0", "false", "off", "no"):
        emitted_off = _expert_stats_flags(
            caps_on, 64, extra_args = None, env = {"UNSLOTH_EXPERT_STATS": val}
        )
        assert emitted_off == []
        assert _expert_stats_launch_state(
            caps_on, emitted_off, None, env = {"UNSLOTH_EXPERT_STATS": val}
        ) == (True, False, False)

    # Explicit --expert-stats or --expert-stats-record in extra_args suppresses duplicate emission
    # and enables telemetry (including when n_experts metadata was None).
    emitted_rec = _expert_stats_flags(
        caps_on, 64, extra_args = ["--expert-stats-record"], env = {}
    )
    assert emitted_rec == []
    assert _expert_stats_launch_state(
        caps_on, emitted_rec, ["--expert-stats-record"], env = {}
    ) == (True, True, True)

    # LLAMA_ARG_* environment twins are honored.
    env_rec = {"LLAMA_ARG_EXPERT_STATS_RECORD": "1"}
    assert _expert_stats_flags(caps_on, 64, extra_args = None, env = env_rec) == []
    assert _expert_stats_launch_state(caps_on, [], None, env = env_rec) == (True, True, True)

    env_ep_off = {"LLAMA_ARG_ENDPOINT_EXPERT_STATS": "0"}
    assert _expert_stats_flags(caps_on, 64, extra_args = None, env = env_ep_off) == []
    assert _expert_stats_launch_state(caps_on, [], None, env = env_ep_off) == (
        True,
        False,
        False,
    )


def test_backend_initializes_minimal_expert_stats_flags():
    backend = LlamaCppBackend()
    assert backend._expert_stats_supported is False
    assert backend._expert_stats_enabled is False
    assert backend._expert_stats_record_on_start is False
