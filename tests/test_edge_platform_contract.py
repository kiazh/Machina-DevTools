"""Edge platform contract, command surface, and token/memory boundaries."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(os.environ.get("MACHINA_REPO", Path(__file__).resolve().parents[1]))


@pytest.fixture(autouse=True)
def _memory_permission_store(monkeypatch):
    """Keep broker tests off the shared database pool.

    These conformance tests exercise authorization, not storage. A real pool
    created here would bind to this test's event loop and break later DB
    suites that run on their own loops.
    """
    from machina.permissions import store

    async def _no_db():
        return None

    monkeypatch.setattr(store, "_db", _no_db)


def _text(relative: str) -> str:
    return (REPO / relative).read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_contract_gateway_reports_profiles_and_events(monkeypatch):
    monkeypatch.setenv("MACHINA_PROFILE", "server")
    from machina.gateway.features.platform_feature import platform_contract
    from machina.platform.contract import CONTRACT_VERSION

    payload = await platform_contract(None, {})

    assert payload["contractVersion"] == CONTRACT_VERSION
    assert payload["profile"]["name"] == "server"
    assert {"local", "server"} == set(payload["profiles"])
    assert "session.prompt" in payload["coreOperations"]
    events = set(payload["events"])
    # Compatibility window: main still advertises the aspirational session.*
    # vocabulary, while the event-contract slice reports the live protocol
    # names. Accept both until that slice lands, then tighten this pin.
    assert {"message.delta", "session.text.delta"} & events


def test_slash_command_surface_has_one_alias_source():
    commands = _text("ui/src/commands.ts")
    assert "COMMAND_ALIASES" in commands
    for alias, canonical in {
        "model": "models",
        "config": "settings",
        "compress": "compact",
        "quit": "exit",
        "cls": "clear",
        "h": "help",
    }.items():
        assert f'{alias}: "{canonical}"' in commands.replace('"', '"'), alias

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
    assert "aliases:" not in registry, "aliases must come from COMMAND_ALIASES"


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


def test_policy_rules_have_a_live_operator_surface():
    registry = _text("machina/gateway/features/__init__.py")
    assert '"policy.list": policy_list' in registry
    mode = _text("ui/src/features/mode.ts")
    assert '"policy.list"' in mode
    assert "policy_rules" in _text("machina/core/config.py")


@pytest.mark.asyncio
async def test_deny_rule_blocks_the_live_broker(tmp_path, monkeypatch):
    from machina.core.config import config
    from machina.permissions.broker import (
        ApprovalDenied,
        permission_broker,
        set_approval_handler,
    )
    from machina.permissions.policy import build_request

    set_approval_handler(None)
    monkeypatch.setattr(
        config,
        "policy_rules",
        [{"action": "process.exec", "resource": "git status *", "effect": "deny"}],
    )
    request = build_request(
        operation="process.exec",
        argv=["git", "status", "--short"],
        cwd=str(tmp_path),
        workspace=str(tmp_path),
        mode="ask",
    )

    with pytest.raises(ApprovalDenied, match="denied by policy"):
        await permission_broker.guard(request)


@pytest.mark.asyncio
async def test_allow_rule_cannot_cover_a_derived_risk_capability(tmp_path, monkeypatch):
    from machina.core.config import config
    from machina.permissions.broker import (
        NeedsApproval,
        permission_broker,
        set_approval_handler,
    )
    from machina.permissions.policy import build_request

    set_approval_handler(None)
    monkeypatch.setattr(
        config,
        "policy_rules",
        [{"action": "process.exec", "resource": "*", "effect": "allow"}],
    )
    request = build_request(
        operation="process.exec",
        argv=["rm", "-rf", "build"],
        cwd=str(tmp_path),
        workspace=str(tmp_path),
        mode="ask",
    )

    with pytest.raises(NeedsApproval):
        await permission_broker.guard(request)


def test_every_core_operation_resolves_to_a_live_gateway_method():
    from machina.gateway.features import METHODS
    from machina.gateway.server import Gateway
    from machina.platform.contract import CORE_OPERATION_METHODS, CORE_OPERATIONS

    gateway = Gateway(lambda _: None, owns_db=False)
    live = set(METHODS) | set(gateway._methods)
    assert CORE_OPERATIONS == frozenset(CORE_OPERATION_METHODS)
    missing = {
        operation: method
        for operation, method in CORE_OPERATION_METHODS.items()
        if method not in live
    }
    assert not missing, f"core operations point at absent methods: {missing}"


@pytest.mark.asyncio
async def test_sample_plugin_runs_out_of_process_with_the_sdk(tmp_path):
    import shutil

    from machina.platform.plugin_host import discover_plugin_entries
    from machina.platform.plugin_runtime import PluginHost

    shutil.copytree(REPO / "examples" / "plugins" / "echo", tmp_path / "echo")
    manifest, directory = discover_plugin_entries(tmp_path)[0]
    host = PluginHost()
    try:
        tools = await host.tools(manifest, directory)
        assert [tool.name for tool in tools] == ["echo"]
        result = await host.call(
            manifest, directory, "echo", {"text": "sdk conformance"}
        )
        assert result.content == "sdk conformance"
    finally:
        await host.close()
