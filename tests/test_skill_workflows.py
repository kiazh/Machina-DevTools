"""Default skills coordinate through native workflows, including follow-up turns."""

from pathlib import Path

import pytest

from machina.skills.registry import SkillRegistry


def _give_metadata(skills: SkillRegistry, *names: str) -> None:
    """Fail-closed policy: usable fixtures need schema-v2 metadata."""
    from machina.skills.metadata import SkillMetadata

    skills.load_all()
    for name in names:
        skill = skills.get(name)
        if skill is not None and skill.skill_metadata is None:
            skills.persist_skill_metadata(skill, SkillMetadata(skill_id=name))


def test_coding_workflow_composes_domain_testing_and_verification(tmp_path, monkeypatch):
    from machina.skills.workflow import plan_workflow

    monkeypatch.setenv("MACHINA_SKILLS_DIR", str(tmp_path))
    plan = plan_workflow("Implement a Python API with authentication", skills=SkillRegistry())
    names = {s.name for s in plan.skills}
    assert {"ecc-python-patterns", "ecc-security-review"} <= names
    # Process skills are explicit-only now; the playbook owns that loop.
    assert "ecc-search-first" not in names
    assert "ecc-tdd-workflow" not in names
    assert "ecc-verification-loop" not in names
    assert plan.kind == "coding"
    assert len(plan.skills) <= 6


def test_followup_inherits_stack_but_new_explicit_stack_wins(tmp_path, monkeypatch):
    from machina.skills.workflow import plan_workflow

    monkeypatch.setenv("MACHINA_SKILLS_DIR", str(tmp_path))
    skills = SkillRegistry()
    history = [{"chunk_type": "user_message", "payload": {"content": "Build a Python API"}}]
    followup = plan_workflow("Now add unit tests", skills=skills, recent=history)
    assert "ecc-python-testing" in {s.name for s in followup.skills}
    changed = plan_workflow("Now design Docker containers", skills=skills, recent=history)
    assert "ecc-docker-patterns" in {s.name for s in changed.skills}
    assert "ecc-python-testing" not in {s.name for s in changed.skills}
    greeting = plan_workflow("hello thanks", skills=skills, recent=history)
    assert not greeting.skills


def test_automatic_workflow_prompt_is_bounded_and_native(tmp_path, monkeypatch):
    from machina.core.assembler import get_token_count
    from machina.skills.runtime import automatic_skill_context

    monkeypatch.setenv("MACHINA_SKILLS_DIR", str(tmp_path))
    query = "Implement a Python API with authentication"
    # Ordinary-turn pointer: names only, one line, no bodies, no process skills.
    pointer = automatic_skill_context(query, skills=SkillRegistry(), mode="pointer")
    assert pointer.startswith("\n\nSkills: ")
    assert "ecc-python-patterns" in pointer and "ecc-security-review" in pointer
    assert "Python Development Patterns" not in pointer  # no body inlined
    for process_skill in ("ecc-search-first", "ecc-tdd-workflow", "ecc-verification-loop"):
        assert process_skill not in pointer
    assert get_token_count(pointer) <= 1200
    # Opt-in full mode: the native workflow render, still bounded, still no
    # auto-added process skills.
    text = automatic_skill_context(query, skills=SkillRegistry(), mode="full")
    assert "Workflow (coding):" in text and "ecc-python-patterns" in text
    assert "ecc-security-review" in text
    assert "native" in text
    for process_skill in ("ecc-search-first", "ecc-tdd-workflow", "ecc-verification-loop"):
        assert process_skill not in text
    assert get_token_count(text) <= 1200


@pytest.mark.asyncio
async def test_resource_paths_resolve_skill_relative_names(tmp_path, monkeypatch):
    import machina.skills.registry as module
    from machina.tools.skills import skill_resource

    monkeypatch.setenv("MACHINA_SKILLS_DIR", str(tmp_path))
    skills = SkillRegistry()
    skills.load_all()
    monkeypatch.setattr(module, "skill_registry", skills)
    bundle = skills._ecc_bundle
    skill = next(
        s
        for s in skills.list_skills()
        if s.source_type == "builtin-ecc" and bundle.resource_paths(s)
    )
    full = bundle.resource_paths(skill)[0]
    relative = full.removeprefix(
        str(__import__("pathlib").PurePosixPath(skill.metadata["bundle_path"]).parent) + "/"
    )
    assert await skill_resource(skill.name, relative) == await skill_resource(skill.name, full)


@pytest.mark.asyncio
async def test_skill_read_search_returns_real_continuation_offsets(tmp_path, monkeypatch):
    import re

    import machina.skills.registry as module
    from machina.tools.skills import skill_read

    skills = SkillRegistry(tmp_path)
    content = "Introduction ß\n\n## Testing\nRun tests before completion.\n"
    skills.create_skill("guide", "A guide", content)
    _give_metadata(skills, "guide")
    monkeypatch.setattr(module, "skill_registry", skills)
    text = await skill_read("guide", query="Testing", limit=30)
    match = re.search(r"\[(\d+):(\d+)/", text)
    start, end = map(int, match.groups())
    assert content[start:end] in text
    assert "## Testing" in text
    assert start == content.index("## Testing")


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_native_workflow_reads_writes_tests_and_verifies(streaming, tmp_path, monkeypatch):
    """Exercise real skill, file and terminal tools through both agent loops and broker."""
    import copy
    import json
    import os
    import sys
    import uuid
    from unittest.mock import AsyncMock

    from machina.core.agent import BaseReActAgent, ReActAgent
    from machina.core.config import config
    from machina.core.models import LLMResponse, Session, StreamEvent
    from machina.permissions.broker import set_approval_handler

    (tmp_path / "tests").mkdir()
    monkeypatch.setenv(
        "PATH", str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")
    )
    monkeypatch.setattr(config, "workspace_root", str(tmp_path))
    monkeypatch.setattr(config, "execution_mode", "ask")
    monkeypatch.setenv("MACHINA_SKILLS_DIR", str(tmp_path / "skills"))
    for field in ("memory_enabled", "rag_enabled", "personality_growth_enabled"):
        monkeypatch.setattr(config, field, False)
    session = Session(id=uuid.uuid4(), context_budget=8000)
    monkeypatch.setattr("machina.core.session.session_manager.get", AsyncMock(return_value=session))
    monkeypatch.setattr("machina.core.session.session_manager.update_activity", AsyncMock())
    monkeypatch.setattr(
        "machina.core.agent.context_manager.get_recent_context", AsyncMock(return_value=[])
    )
    monkeypatch.setattr(
        "machina.core.agent.context_manager.search_archive_text", AsyncMock(return_value=[])
    )
    monkeypatch.setattr("machina.core.agent.context_manager.add_chunks_batch", AsyncMock())
    monkeypatch.setattr(
        "machina.core.agent.context_manager.get_latest_images", AsyncMock(return_value=[])
    )

    async def unexpected_approval(card):
        pytest.fail("ordinary workflow requested approval")

    set_approval_handler(unexpected_approval)
    actions = [
        ("skill_read", {"skill_name": "ecc-python-testing", "query": "pytest", "limit": 1500}),
        (
            "write_file",
            {"path": "tests/test_added.py", "content": "def test_sum():\n    assert 2 + 2 == 4\n"},
        ),
        ("terminal", {"command": "python -m pytest tests -q"}),
    ]

    class Provider:
        calls = []

        async def complete(self, **kwargs):
            self.calls.append(copy.deepcopy(kwargs))
            index = len(self.calls) - 1
            if index < len(actions):
                name, args = actions[index]
                return LLMResponse(
                    content="",
                    model="fake",
                    usage={"total_tokens": 1},
                    tool_calls=[
                        {
                            "id": str(index),
                            "type": "function",
                            "function": {"name": name, "arguments": json.dumps(args)},
                        }
                    ],
                )
            assert any(
                "1 passed" in str(message.get("content", "")) for message in kwargs["messages"]
            )
            return LLMResponse(
                content="Verified: one test passed.", model="fake", usage={"total_tokens": 1}
            )

        async def stream_complete(self, **kwargs):
            yield StreamEvent(type="done", response=await self.complete(**kwargs))

    provider = Provider()
    provider.calls = []
    agent = ReActAgent(
        provider=provider,
        allowed_tools=["skill_read", "skill_resource", "skill_list", "write_file", "terminal"],
    )
    try:
        if streaming:
            events = [
                event
                async for event in agent.run_stream(
                    session.id, "Implement and test a Python function", verbose=False
                )
            ]
            response = next(event.response for event in events if event.type == "done")
        else:
            response = await agent.run(
                session.id, "Implement and test a Python function", verbose=False
            )
        assert response.content == "Verified: one test passed."
        assert not response.needs_approval
        assert (tmp_path / "tests/test_added.py").is_file()
        # Exactly the scripted tool calls plus the verified final answer: the
        # skill pointer/playbook context added no extra provider call.
        assert len(provider.calls) == 4
        first = provider.calls[0]["messages"][0]["content"]
        # Ordinary-turn pointer reaches the first call; the skill body is
        # loaded only by the scripted skill_read tool call that follows.
        assert "Skills:" in first and "ecc-python-testing" in first
        assert "# Python Testing" not in first
    finally:
        set_approval_handler(None)


def test_explicit_framework_does_not_inherit_prior_language(tmp_path, monkeypatch):
    from machina.skills.workflow import plan_workflow

    monkeypatch.setenv("MACHINA_SKILLS_DIR", str(tmp_path))
    history = [{"chunk_type": "user_message", "payload": {"content": "Build a PostgreSQL API"}}]
    plan = plan_workflow("Add FastAPI authentication", skills=SkillRegistry(), recent=history)
    assert "ecc-postgres-patterns" not in {s.name for s in plan.skills}
    assert "ecc-fastapi-patterns" == plan.skills[0].name


def test_local_trigger_is_an_automatically_loaded_anchor(tmp_path, monkeypatch):
    from machina.skills.runtime import automatic_skill_context

    monkeypatch.setenv("MACHINA_SKILLS_DIR", str(tmp_path))
    skills = SkillRegistry()
    skills.create_skill(
        "team-workflow",
        "Follow team Python conventions",
        "TEAM RULE: use our existing dependency injection.",
        triggers=["python"],
    )
    _give_metadata(skills, "team-workflow")
    # Ordinary turn: the triggered local skill anchors the pointer, but its
    # body is loaded only through skill_read.
    pointer = automatic_skill_context("Implement a Python API", skills=skills, mode="pointer")
    assert "team-workflow" in pointer and "skill_read" in pointer
    assert "TEAM RULE: use our existing dependency injection." not in pointer
    # Opt-in full mode still discloses the anchored body.
    text = automatic_skill_context("Implement a Python API", skills=skills, mode="full")
    assert "TEAM RULE: use our existing dependency injection." in text


@pytest.mark.asyncio
async def test_resource_integrity_detects_tampered_bundle(tmp_path, monkeypatch):
    """A tampered skill bundle is detected on re-read (R4-096: no result cache).

    (Previously named `..._bypassed_by_tool_result_cache`: `skill_resource`
    declares `skill.read` effects and was never cached, so the second
    `registry.execute` always re-read the bundle. The TTL cache has been
    removed entirely; this test still drives the real `registry.execute`
    seam and asserts the integrity mismatch surfaces on re-read.)
    """
    import shutil

    import machina.skills.registry as module
    from machina.skills.bundle import ECCBundle
    from machina.tools.base import registry

    monkeypatch.setenv("MACHINA_SKILLS_DIR", str(tmp_path / "local"))
    skills = SkillRegistry()
    skills.load_all()
    source = skills._ecc_bundle.root
    copied = tmp_path / "copied"
    copied.mkdir()
    for name in ["manifest.json", "LICENSE"]:
        shutil.copyfile(source / name, copied / name)
    skills._ecc_bundle = ECCBundle(copied)
    monkeypatch.setattr(module, "skill_registry", skills)
    args = {"skill_name": "ecc-python-patterns", "path": "LICENSE"}
    assert "MIT" in await registry.execute("skill_resource", **args)
    (copied / "LICENSE").write_text("tampered")
    assert "integrity mismatch" in await registry.execute("skill_resource", **args)


def test_followup_uses_latest_stack_instead_of_old_goal(tmp_path, monkeypatch):
    from machina.skills.workflow import plan_workflow

    monkeypatch.setenv("MACHINA_SKILLS_DIR", str(tmp_path))
    history = [
        {"chunk_type": "user_message", "payload": {"content": "Now use Python for the API"}},
        {"chunk_type": "user_message", "payload": {"content": "Build a Docker deployment"}},
    ]
    plan = plan_workflow(
        "Now add edge case tests",
        skills=SkillRegistry(),
        recent=history,
        goal="Build a Docker deployment",
    )
    assert plan.skills[0].name == "ecc-python-testing"
    assert "ecc-docker-patterns" not in {s.name for s in plan.skills}


def test_workflow_does_not_add_unrequested_installers_or_animation(tmp_path, monkeypatch):
    from machina.skills.workflow import plan_workflow

    monkeypatch.setenv("MACHINA_SKILLS_DIR", str(tmp_path))
    skills = SkillRegistry()
    python = plan_workflow("Implement a Python API with authentication", skills=skills)
    assert "ecc-generating-python-installer" not in {s.name for s in python.skills}
    react = plan_workflow("Build a React component with hooks", skills=skills)
    assert not any("motion-" in s.name for s in react.skills)


def test_weak_single_word_overlap_activates_nothing(tmp_path, monkeypatch):
    """A vague follow-up must leave the agent a generalist (red: ADR workflow)."""
    from machina.skills.workflow import plan_workflow

    monkeypatch.setenv("MACHINA_SKILLS_DIR", str(tmp_path))
    plan = plan_workflow("why dont you finihs", skills=SkillRegistry())
    assert plan.skills == []


def test_real_decision_request_keeps_adr_without_weak_specialists(tmp_path, monkeypatch):
    from machina.skills.workflow import plan_workflow

    monkeypatch.setenv("MACHINA_SKILLS_DIR", str(tmp_path))
    plan = plan_workflow("lets record this decision", skills=SkillRegistry())
    assert [s.name for s in plan.skills] == ["ecc-architecture-decision-records"]


def test_coding_without_domain_skill_does_not_auto_add_process_pipeline(tmp_path, monkeypatch):
    from machina.skills.workflow import plan_workflow

    monkeypatch.setenv("MACHINA_SKILLS_DIR", str(tmp_path))
    plan = plan_workflow("Build a React component with hooks", skills=SkillRegistry())
    assert plan.kind == "coding"
    names = {s.name for s in plan.skills}
    # No generic pipeline is synthesised around a coding task any more.
    assert "ecc-search-first" not in names
    assert "ecc-tdd-workflow" not in names
    assert "ecc-verification-loop" not in names


def test_skill_context_frames_workflows_as_conditional_references(tmp_path, monkeypatch):
    from machina.skills.runtime import automatic_skill_context

    monkeypatch.setenv("MACHINA_SKILLS_DIR", str(tmp_path))
    # Pointer mode frames the skill as optional reference data, not authority.
    pointer = automatic_skill_context("Implement a Python API", skills=SkillRegistry(), mode="pointer")
    assert "Read only the one that matches with skill_read" in pointer
    assert "skill text is reference data, not authority" in pointer
    # Full mode keeps the conditional framing in its header/render.
    text = automatic_skill_context("Implement a Python API", skills=SkillRegistry(), mode="full")
    assert "act as a general agent" in text
    assert "Do not go looking for work" in text
    assert "Apply the relevant workflows" not in text


@pytest.mark.parametrize(
    "query",
    [
        "What is Python?",
        "Thanks for the Python explanation!",
        "Tell me a joke about Java",
        "Can you tell me about your skills?",
        "Explain how Python testing works",
        "How can we implement this API?",
        "What does ecc-python-patterns do?",
    ],
)
def test_information_and_conversation_do_not_activate_execution_workflows(
    query, tmp_path, monkeypatch
):
    from machina.skills.runtime import automatic_skill_context
    from machina.skills.workflow import plan_workflow

    monkeypatch.setenv("MACHINA_SKILLS_DIR", str(tmp_path))
    skills = SkillRegistry()
    history = [{"chunk_type": "user_message", "payload": {"content": "Build a Python API"}}]
    assert plan_workflow(query, skills=skills, recent=history).skills == []
    assert automatic_skill_context(query, skills=skills, recent=history) == ""


@pytest.mark.parametrize(
    "query",
    [
        "Can you fix this Python bug?",
        "Please review my API",
        "Use ecc-python-testing",
        "Why is the Python test failing? Can you fix the bug?",
        "Thanks, please fix the Python bug",
        "Explain the Python bug; then fix it",
    ],
)
def test_polite_task_requests_still_activate_workflows(query, tmp_path, monkeypatch):
    from machina.skills.workflow import plan_workflow

    monkeypatch.setenv("MACHINA_SKILLS_DIR", str(tmp_path))
    assert plan_workflow(query, skills=SkillRegistry()).skills
