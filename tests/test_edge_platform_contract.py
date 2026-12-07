"""Edge platform contract, command surface, and token/memory boundaries."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(os.environ.get("MACHINA_REPO", Path(__file__).resolve().parents[1]))


def _text(relative: str) -> str:
    return (REPO / relative).read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_contract_gateway_reports_profiles_and_events():
    from machina.gateway.features.platform_feature import platform_contract
    from machina.platform.contract import CONTRACT_VERSION

    payload = await platform_contract(None, {})

    assert payload["contractVersion"] == CONTRACT_VERSION
    assert payload["profile"]["name"] == "server"
    assert {"local", "server"} == set(payload["profiles"])
    assert "session.prompt" in payload["coreOperations"]
    assert "session.text.delta" in payload["events"]


def test_slash_command_surface_has_no_legacy_aliases():
    commands = _text("ui/src/commands.ts")
    assert "ALIASES" not in commands

    mode = _text("ui/src/features/mode.ts")
    assert 'name: "permission"' in mode
    assert 'name: "approvals"' in mode
    assert 'name: "grants"' in mode
    assert 'name: "mode"' not in mode

    routing = _text("ui/src/features/routing.ts")
    assert 'name: "mode"' in routing
    assert 'name: "route"' in routing
    assert 'name: "routing"' not in routing

    registry = _text("ui/src/features/index.ts")
    assert "routingCommand," not in registry


def test_platform_metadata_stays_out_of_prompt_and_memory():
    for relative in (
        "machina/core/prompt.py",
        "machina/core/assembler.py",
        "machina/core/compression.py",
        "machina/memory/store.py",
        "machina/memory/consolidator.py",
        "machina/memory/retriever.py",
    ):
        assert "machina.platform" not in _text(relative), relative


def test_generated_contract_is_current():
    result = subprocess.run(
        [sys.executable, "tools/generate_platform_contract.py", "--check"],
        cwd=REPO,
        env={**os.environ, "PYTHONPATH": str(REPO)},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
