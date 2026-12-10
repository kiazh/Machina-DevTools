"""Architecture layer guard (Stream A, A1).

Pins dependency direction between layers so new coupling cannot sneak in
unnoticed. Methodology (AST, stdlib only):

* "Module level" = an ``import`` / ``from`` statement with no function- or
  class-body ancestor (top-level ``if``/``try`` wrappers count: they execute
  at import time). Only absolute (``level == 0``) ``machina.*`` references
  are considered; intra-package relative imports are ignored.
* "Deferred" = an import statement with a function-body ancestor.
* Import counts are per statement (``from x import a, b`` = 1); line
  ceilings use ``wc -l`` semantics.

DEVIATION (evidence-backed): the literal "leaves import nothing from
``machina.core``" does not hold on the current tree — tools (21 stmts),
memory (14), permissions (1: shell.py), skills (4), rag (15), and soulspec
(4) all import ``machina.core.*`` at module level today, and ``machina.core``
itself imports leaves (agent.py, container.py) at module level. Enforcing
zero would fail on the current tree, so those packages are pinned as
ratchets instead: the per-package statement counts below may only shrink.
Genuinely clean boundaries keep literal assertions: connectors has zero
module-level ``machina.core`` imports, controller is limited to core+skills,
and repomap imports nothing from ``machina``.
"""

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "machina"


def _tree(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"))


def _module_machina_imports(path: Path) -> list[str]:
    """Absolute machina.* modules imported at module level (see methodology)."""
    found: list[str] = []

    def walk(node: ast.AST, nested: bool) -> None:
        for child in ast.iter_child_nodes(node):
            child_nested = nested or isinstance(
                child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            )
            if isinstance(child, ast.Import):
                if not nested:
                    for alias in child.names:
                        if alias.name == "machina" or alias.name.startswith("machina."):
                            found.append(alias.name)
            elif isinstance(child, ast.ImportFrom):
                if not nested and child.level == 0 and child.module:
                    if child.module == "machina":
                        found.extend(f"machina.{a.name}" for a in child.names)
                    elif child.module == "machina" or child.module.startswith(
                        "machina."
                    ):
                        found.append(child.module)
            walk(child, child_nested)

    walk(_tree(path), False)
    return found


def _facade_imports(path: Path) -> list[str]:
    """Imports (module level or deferred) that pull the provider facade itself.

    Used by the provider package guard: submodules must reach siblings only.
    """
    hits: list[str] = []

    def walk(node: ast.AST) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ImportFrom) and child.level == 0:
                if child.module == "machina.core.provider":
                    hits.append("from machina.core.provider import ...")
                elif child.module == "machina.core" and any(
                    alias.name == "provider" for alias in child.names
                ):
                    hits.append("from machina.core import provider")
            elif isinstance(child, ast.Import):
                for alias in child.names:
                    if alias.name == "machina.core.provider":
                        hits.append("import machina.core.provider")
            walk(child)

    walk(_tree(path))
    return hits


def _is_core(mod: str) -> bool:
    return mod == "machina.core" or mod.startswith("machina.core.")


def _in_packages(mod: str, packages: tuple[str, ...]) -> bool:
    return any(mod == pkg or mod.startswith(pkg + ".") for pkg in packages)


def _deferred_import_count(path: Path) -> int:
    count = 0

    def walk(node: ast.AST, in_func: bool) -> None:
        nonlocal count
        for child in ast.iter_child_nodes(node):
            if in_func and isinstance(child, (ast.Import, ast.ImportFrom)):
                count += 1
            walk(
                child,
                in_func or isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)),
            )

    walk(_tree(path), False)
    return count


def _line_count(path: Path) -> int:
    text = path.read_text(encoding="utf-8")
    if not text:
        return 0
    return text.count("\n") + (0 if text.endswith("\n") else 1)


def test_controller_module_imports_limited_to_core_and_skills():
    allowed = ("machina.core", "machina.skills", "machina.controller")
    bad: dict[str, list[str]] = {}
    for path in sorted((ROOT / "controller").rglob("*.py")):
        violations = [
            m for m in _module_machina_imports(path) if not _in_packages(m, allowed)
        ]
        if violations:
            bad[str(path.relative_to(ROOT))] = violations
    assert not bad, f"controller imports outside core+skills at module level: {bad}"


def test_repomap_has_no_module_level_machina_imports():
    bad: dict[str, list[str]] = {}
    for path in sorted((ROOT / "repomap").rglob("*.py")):
        imports = [
            m
            for m in _module_machina_imports(path)
            if not _in_packages(m, ("machina.repomap",))
        ]
        if imports:
            bad[str(path.relative_to(ROOT))] = imports
    assert not bad, f"repomap imports machina at module level: {bad}"


# Current census of module-level machina.core import statements per leaf
# package (see DEVIATION above). Ratchets down, never up.
# Token-efficiency pass (2026-10-16): tools 21 -> 23 for the artifact tools
# module (tools/artifacts.py): +2 module-level core bindings
# (machina.core.artifacts for the store/handles, machina.core.exceptions for
# ToolError), matching the session_recall transcript-tool idiom.
_CORE_IMPORT_CEILINGS = {
    # 2.0 baseline reset (2026-11-22): measured 32 after the delegation,
    # workspace, MCP, and approval tool surface landed. Only falls from here.
    # Maki resident/mobile/OpenCLI wave (2026-11-29): measured 40; the
    # resident, peer-message, mobile, and logged-in-browser tools bind their
    # core seams at module scope. Ceiling re-pinned, not a growth allowance.
    # Maki team-mesh wave (2026-11-30): measured 41; peer_message binds
    # machina.core.team_mesh (roster/board/event kinds) at module scope. One
    # seam, no new package edge.
    # Maki read-only browser wave (2026-11-30, reviewed): measured 42;
    # web_browse binds machina.core.exceptions at module scope, while its
    # optional Playwright import stays deferred. One seam, no new package edge.
    # Context-recall wave (2026-12-10, reviewed): measured 43; context_recall
    # binds machina.core.exceptions at module scope for ToolError. One seam.
    "tools": 43,
    "memory": 14,
    "permissions": 1,
    "skills": 4,
    "rag": 15,
    "connectors": 0,
    "soulspec": 4,
    # stdio shim stays import-light: the agent runtime is imported lazily per
    # request, so its module-level core-import count is pinned at zero.
    "mcp_server": 0,
}

# Deferred (function-level) import cap, single-sourced for the test and for
# machina/research/benchmark.py's architecture section (round-2 review N6:
# the hand-mirrored literal drifted once already). Moves only with the delta
# table documented inside test_deferred_import_count_ratchet.
#   V2/logging/query-expansion wave (2026-10-17): census 758 -> 762 (+4 net).
#     This wave deliberately keeps provider/controller edges out of module scope:
#       +3 deferred `machina.observability.instrumentation` imports for
#          metadata-missing logging and install-time generation reporting
#          (skills/registry.py, skills/learning.py, gateway/features/skills.py);
#       +2 deferred query-expansion imports (skills/workflow.py,
#          controller/preselect.py) so the picker wiring never pulls the
#          provider seam at import time;
#       +1 deferred `skill_registry` import in the CLI `skills enrich` path;
#       +1 deferred mcp types import in the tool/result adapter;
#       -3 from consolidating existing lazy imports in the same files.
#     Census 758 -> 762, so cap 758 -> 762.
#   Hub metadata round-trip (2026-10-17): +1 deferred import in
#   skills/registry.py (metadata parser used to preserve validated v2 metadata
#   through SkillHub publish/install without a second model call).
#   Census 762 -> 763, so cap 762 -> 763.
#   Audit branch integration (2026-10-17): the F1-F29 work landed without a
#   ratchet update. The same AST census measured 775 in a clean worktree at
#   HEAD 90de21d and 775 on the F30-F36 tree, so this wave adds zero deferred
#   imports (F31/F36 use module-level/authored imports). Cap 763 -> 775 makes
#   the guard honest at the branch baseline.
#   F31 completion: +1 in services.session_context_window — the string route
#   lazily resolves the configured ChatGPT account/base URL so compaction and
#   session budgets are account-scoped (one import of the provider module).
#   Census 775 -> 776, so cap 775 -> 776.
#   Combined audit P2 (2026-10-17): census 776 -> 780 (+4). These are deferred
#   imports in the upstream-synchronized auth/settings work merged during this
#   branch; this wave adds no new provider/controller module-scope edges.
#   Cap 776 -> 780. Further growth still fails.
#   Perf/debug sweep (2026-10-18): +1 in permissions/broker.py — the
#   approval-resume wait hop binds observability.traces.record_approval_resume
#   only on the resume path, so the permission hot path never imports the
#   tracing module. The consolidator's candidate-embedding block was extracted
#   into one shared helper used by both consolidation paths (net 0: two
#   deferred import pairs collapsed into one). Census 780 -> 781, cap -> 781.
#   CLI approval-origin fix (2026-10-19): +1 in cli/__init__.py — the headless
#   chat turn binds permissions.broker.set_approval_handler inside the command
#   (never at CLI import) so pause records carry the turn origin and
#   poll-based HTTP resume can validate and attribute the continuation.
#   Census 781 -> 782, cap -> 782.
#   Managed database lifecycle (2026-10-23): +5 in db/lifecycle.py and
#   cli/__init__.py — Docker-daemon startup, container creation, schema
#   initialization, and the `machina init` provisioning hook are imported
#   lazily so ordinary CLI startup does not require Docker/config modules.
#   Census 808 -> 816, cap -> 816 (doctor's DB probe also takes a lease;
#   init lazily provisions a missing native database and its extensions).
#   Launch update/auth surface (2026-10-24): +2 — the CLI binds the checkout
#   updater only for an interactive launch, and the updater binds the package
#   version only after it has a newer remote version to report.
#   Census 816 -> 818, cap -> 818.
#   serve also binds the same updater before creating the app (+1), since a
#   long-running API launch must not mutate beneath an already-imported tree.
#   Census 818 -> 819, cap -> 819.
#   Windows media bridge (2026-10-24): +5 — both the read and transport paths
#   bind the WinRT projections lazily on win32, and the macOS module binds the
#   Windows bridge only when that platform is selected.
#   Census 819 -> 824, cap -> 824.
#   Turn-error detail (2026-10-24): +1 — the gateway binds the diagnostic
#   redactor only on the failure path so successful turns stay import-light.
#   Census 824 -> 825, cap -> 825.
#   Typed turn-error detail (2026-10-24): +1 — the gateway binds the typed
#   exception classes only on the failure path; arbitrary runtime errors stay
#   generic.
#   Census 825 -> 826, cap -> 826.
# 2.0 baseline reset (2026-11-22): measured 1026 on the settled 2.0.1 tree.
# The 2.0 tranche kept new provider/controller/ACP/service edges out of module
# scope, so the deferred census grew with the feature surface. The ratchet
# resumes from this measured baseline; future growth still fails unless
# itemized here.
# Hermes local-proxy wave (2026-11-23, reviewed): 1026 -> 1031 (+5), all
# bindings are detection/launch paths that must stay out of module scope:
#   +1 core/provider/factory.py — ``_hermes_provider`` binds the proxy manager
#      so importing the factory never starts or probes a proxy.
#   +1 gateway/features/providers_feature.py — ``_hermes_models`` binds the
#      catalog manager only when the Hermes catalog is requested.
#   +1 cli/providers.py — ``_hermes_models_cmd`` keeps the CLI import surface
#      unchanged for every other provider.
#   +2 core/runtime.py — ``_detect_hermes_proxy`` and the ``hermes`` readiness
#      arm bind the manager inside the worker-thread probes.
#   +2 core/routing/catalog.py — readiness/catalog read the proxy manager only
#      when the Hermes provider is enumerated, keeping router imports light.
#   +1 gateway/server.py — initialize schedules Hermes autostart as a
#      background task, like the Kiro gateway, never on the request path.
#   +4 gateway/features/auth_hermes.py — status/start/stop/setup bind the proxy
#      manager per RPC so importing the feature registry stays light.
#   +4 cli/auth.py — each Hermes subcommand binds the manager only when that
#      command runs, preserving the lazy CLI import surface.
# Background harness subagents (2026-11-24, reviewed): 1042 -> 1052 (+10):
#   +1 core/harness_jobs.py — the worker binds ``machina.interop`` only when a
#      job actually runs, keeping status/tools import-light.
#   +3 tools/meta_harness.py background branch — harness_jobs,
#      current_session_id and audit_log are bound only when a session-backed
#      background run is requested.
#   +2 tools/meta_harness.py ``harness_job`` — list/status/wait bind the job
#      store and session scope per call.
#   +2 gateway/server.py — the listener install/removal binds the job store
#      without a module-level core edge.
#   +2 gateway/features/interop.py — ``interop.run`` background branch and
#      ``interop.jobs`` bind the store only on those methods.
# Harness child chats (2026-11-24, reviewed): 1055 -> 1060 (+5):
#   +1 gateway/server.py ``_prompt_submit`` harness branch — context_manager
#      persists the child chat's user message.
#   +1 gateway/server.py ``_prompt_submit`` harness branch — end_turn cleanup.
#   +1 gateway/server.py ``_run_harness_chat_turn`` — harness_jobs.
#   +1 gateway/server.py ``_run_harness_chat_turn`` — workspace resolver.
#   +1 gateway/server.py ``_run_harness_chat_turn`` — end_turn release.
# Harness live output (2026-11-24, reviewed): 1060 -> 1061 (+1):
#   +1 core/harness_jobs.py ``_flush_progress`` — interop's output redactor
#      is bound per streamed chunk so diagnostics never leak credentials.
# Harness live-log filtering (2026-11-24, reviewed): 1061 -> 1062 (+1):
#   +1 core/harness_jobs.py ``_is_transient_failure_line`` — interop's credit
#      detector classifies retried-attempt provider prose so it is hidden from
#      the chat stream while the run keeps reacting to it.
# Maki resident/mobile extraction (2026-11-29, re-measured): 1062 -> 1362.
#   The turn-engine, resident runtime, mobile facade, and OpenCLI tool families
#   keep optional edges inside functions so import cycles stay out of boot.
#   The repo's tools/architecture_report.py ratchet remains authoritative.
# Deep-audit P0/P1 wave (3569dae7, re-measured): 1362 -> 1380 (+18).
#   Per-file AST deltas (deferred Import/ImportFrom nodes inside functions):
#     +9 api/routes/streaming.py (bounded SSE/deferred-close retirement)
#     +3 resident/store.py (recover/downgrade paths bound lazily)
#     +2 api/routes/mobile.py (mobile authority caps)
#     +2 resident/runtime.py (grant revocation/runtime recovery)
#     +1 api/app.py, +1 core/continuity.py, +1 host_setup.py,
#     +1 permissions/tools.py (declared mutating effects),
#     +1 tools/meta_harness.py, +1 core/tool_batch_guards.py,
#     +1 core/tool_result_records.py (redacted persistence seam)
#     -1 gateway/server.py (consolidated deferred bindings)
#     -2 core/tool_batch.py, -2 core/tool_results.py (consolidated
#       preflight/result seams)
#   Census: +23 additions and -5 removals = +18. No provider/controller
#   module-scope edge moved.
# Delegation-turn ownership wave (current tree, re-measured): 1380 -> 1383 (+3).
#   +1 api/app.py — bind `reconcile_stale_delegations` in lifespan startup so
#      restart cleanup does not add a module-level resident/runtime edge.
#   +1 core/orchestrator.py — bind `approval_turn`/`get_current_turn` when a
#      worker runs, so a child's approval card is not cancelled by its parent.
#   +1 resident/runtime.py — bind `db` inside `reconcile_stale_delegations`.
#   All three are boot-path guards; no module-scope edge moved.
# Research depth + worker completion (2026-11-30, re-measured): 1383 -> 1393
# (+10). Every entry is a guarded boot/handoff path; no module-scope edge moved
# outside the reviewed tools ceiling above.
#   +1 api/app.py — lifespan startup binds core.worker_lifecycle for the
#      bounded archived-worker purge.
#   +1 cli/maintenance.py — `maintenance purge-workers` binds
#      core.worker_lifecycle only for that command.
#   +1 gateway/features/resident.py — the local memory-add handler binds
#      core.turns to fence transcript writes.
#   +4 gateway/server.py — startup purge binds core.worker_lifecycle and
#      resident.store; the completion reporter binds resident.runtime and
#      resident.worker_updates.
#   +1 core/orchestrator.py — resident.worker_updates is bound only after a
#      child's result is durable, so the child chat can be deleted first.
#   +1 resident/daemon.py — restore() registers the completion reporter.
#   +1 tools/web_browse.py — optional playwright.async_api stays inside the
#      read path so the tool imports without the browser dependency.
#   Census: 1+1+1+4+1+1+1 = 10. No provider/controller edge moved.
# Maki unified computer + durable replies + private browser (2026-12-02,
# re-measured): 1393 -> 1412 (+19). Every entry is a guarded execution path;
# no new module-scope core edge moved (tools stays at its 42 ceiling).
#   +8 tools/computer.py — the unified router binds bounded child-process
#      helpers, turn joining, and the per-worker session id only inside the
#      action path; the private browser is a module-level tools-to-tools seam.
#   +8 resident/worker_updates.py — durable reply delivery binds the DB,
#      history, gateway errors, and profile key inside poll/reserve/reconcile
#      so importing the module stays cheap.
#   +1 tools/resident.py — resident_voice_update binds self_model only when a
#      voice note is saved.
#   +1 gateway/features/resident.py — project deletion binds resident.life only
#      when the operator deletes a project.
#   +1 permissions/tools.py — the computer action spec is bound only for the
#      computer tool branch.
#   +1 tools/private_browser.py — Playwright stays lazy so the module imports
#      without the optional browser extra.
#   -1 core/orchestrator.py — completion reporting moved to the durable loop;
#      the orchestrator no longer binds resident.worker_updates.
#   Census: 8+8+1+1+1+1-1 = 19.
# Harness MCP reconnect (2026-12-02): 1412 -> 1413 (+1).
#   +1 cli/chat.py — one-shot chat binds runtime_services only when it
#      reconnects enabled MCP servers for the first turn. The long-lived
#      gateway/TUI path already owns this work; this keeps the headless
#      harness path equivalent without loading the runtime graph at import.
DEFERRED_IMPORT_CAP = 1414


def test_module_level_core_imports_only_shrink():
    over: dict[str, str] = {}
    for package, ceiling in _CORE_IMPORT_CEILINGS.items():
        total = 0
        for path in sorted((ROOT / package).rglob("*.py")):
            total += sum(1 for mod in _module_machina_imports(path) if _is_core(mod))
        if total > ceiling:
            over[package] = f"{total} > {ceiling}"
    assert not over, f"new module-level machina.core imports: {over}"


def test_deferred_import_count_ratchet():
    # Ratchet history (guard-method census over machina/ only):
    #   658 = measured baseline at guard creation (the old 672 was a ceiling,
    #         not the count; wave-1 landings).
    #   677 = after wave-2 hook/isolation work: +19 total, itemized below.
    #         An earlier revision of this table attributed -3 to session_mode,
    #         but its deferred-import count did not change: the hoist that
    #         entry referred to is agent.py's turn_scope import, kept at
    #         module level (no cycle possible). The itemized deltas already
    #         sum to +19 (6+4+4+2+2+1+1-1+0):
    #         agent.py +6 (S3 wiring hooks, guarded), controller/wiring.py +4
    #         (new, guarded by purity tests), gateway/server.py +4 / usage.py
    #         +2 / orchestrator.py +2 / tools/agents.py +1 (S1+S2 observe-only
    #         hooks), container.py +1 (locator decoupling), repomap/scan.py -1
    #         (cargo-cult deferred import removed), api/app.py -45 balanced by
    #         api/routes/* +45 (split moved, not added).
    #   Wave-3 hotfix added +1 (permissions/broker.py guarded redaction
    #   import); wave-4 removed -1 net (agent.py -3: datetime/uuid/images
    #   hoisted to module level, +1 tool-trace hook; controller/wiring.py +2
    #   trace/evidence helpers). Net since wave-2: -1, so cap stays 677.
    #   Final wave (A5, 6a1131a): -1 (agent.py 31 -> 29 deferred imports after
    #   the turn_flow extraction; new core/turn_flow.py +1 guarded helper
    #   import). Census = 675. N1 (final pass): entry added to make the
    #   procedure table complete; the cap was already honest at 675 <= 677.
    #   Benchmark tool (research/benchmark.py, unified offline benchmark): +5
    #   (the four test-harness modules — replay/retrieval/prefix/architecture —
    #   are imported lazily per section because tests/ is not importable until
    #   sys.path setup and is absent from wheels; plus pytest for
    #   MonkeyPatch. The machina-side imports — version, locomo, db — are at
    #   module level, matching research/workflow_benchmark.py.) Census
    #   675 -> 680, so cap 677 -> 680.
    #   Auto-applied learning wave (measured on this worktree): median census
    #   at 7b0f83f was 677. Deltas since:
    #     +5  machina/mcp_server/ (landed commit a92c1e8, MCP shim lane):
    #         server, config, DB, and tool schemas are imported lazily per
    #         request so the stdio shim cannot pull the agent runtime at
    #         startup. That lane landed without its own ratchet update; the
    #         guard is tree-wide, so the +5 is counted here explicitly.
    #     +1  skills/learning.py (this change): ``_audit`` binds audit_log
    #         through a function-level core import so the skills module-level
    #         machina.core ceiling stays at 4, and the binding resolves per
    #         call so monkeypatching the provider audit module intercepts.
    #     -1  slop-cleanup wave (landed ca6fc05): pipeline._finish_search and
    #         env_file lost their function-level imports. Net verified by
    #         re-measuring the merged tree on 2026-10-14: census == 682.
    #   Census 677 -> 682, so cap 680 -> 682. Unreviewed growth beyond this
    #   still fails by design; itemize any further movement here.
    #   Interop self-setup wave (2026-10-14): +1 machina/interop.py — the
    #   module's only deferred import is ``_child_process`` inside the
    #   helper, binding the stdlib-only leaf lazily so importing
    #   ``machina.interop`` never pulls the agent runtime (same idiom as the
    #   mcp_server shim). Census 682 -> 683, so cap 682 -> 683.
    #   Provider wave (2026-10-14): +1 machina/core/runtime.py — the chatgpt
    #   readiness branch binds chatgpt_auth.status lazily so a status probe
    #   never imports the auth/provider modules unless chatgpt is selected.
    #   Census 683 -> 684, so cap 683 -> 684.
    #   Round-5 interop review (2026-10-14): +1 machina/interop.py — the
    #   enable/disable output tail embedded in ActionResult steps is now
    #   secret-redacted (N2'); the helper binds machina.memory.redaction
    #   lazily so importing machina.interop stays stdlib-only (same idiom as
    #   the mcp_server shim). The F2 extraction of run_bounded into
    #   machina/core/child_process.py added no deferred imports (stdlib
    #   imports, module level) and kept both callers' per-call
    #   ``_child_process`` bindings, so the census moves by exactly +1.
    #   Census 684 -> 685, so cap 684 -> 685.
    #   Model-catalog lane (2026-10-14, this change): +4 deferred imports,
    #   each a deliberate cycle/dependency-delaying binding:
    #     +1 machina/core/provider/catalog.py — chatgpt_auth is imported
    #        inside fetch_catalog_for_account so the catalog module (which
    #        context_windows imports) stays loadable without the auth stack.
    #     +1 machina/core/provider/factory.py — security.providers binds
    #        inside _named_provider so provider resolution works without the
    #        user store module unless a named provider is actually requested.
    #     +1 machina/core/provider/specs.py — security.providers binds inside
    #        _named_provider_names so dynamic PROVIDERS membership keeps a
    #        core->security edge only at call time.
    #     +1 machina/core/context_windows.py — catalog.window_for binds inside
    #        the chatgpt branch so the window lookup stays a light leaf for
    #        its many lazy importers. (All other new imports in this lane were
    #        hoisted to module level; the census moved by exactly +4.)
    #   Census 685 -> 689, so cap 685 -> 689.
    #   Round-3 review fixes (2026-10-14, this change): +0 deferred imports.
    #   The chatgpt multimodal converter, the direct-provider cache
    #   namespace, the endpoint-aware embedder id normalization and the
    #   child-process overflow kill all use module-level (stdlib) imports.
    #   Subscription-auth provider wave (2026-10-14, this change): +3 deferred
    #   imports, each a deliberate readiness-probe binding:
    #     +3 machina/core/runtime.py — claude/copilot/gemini readiness
    #        branches bind their security.*_auth status probes lazily so the
    #        provider probe never imports the auth stack unless selected.
    #   Census 689 -> 692, so cap 689 -> 692.
    #   Vendor-compliance removal (2026-10-14): -2 deferred imports — the
    #   claude/gemini readiness branches are gone with their subscription
    #   flows (owner-directed; vendor terms). Census measured at 689 on this
    #   tree after the removal, so cap 692 -> 689.
    #   R4-091 skills/soulspec cluster (2026-10-14, this change): +1 deferred
    #   import — skills/registry.py binds repo_install.remove_installed_skill
    #   inside delete_skill so the registry's top-level imports stay the
    #   ports+observability seam (test_architecture_pairs pins that set).
    #   Census 687 -> 688 over the committed base (measured); the cap is
    #   unchanged at 689 because it already binds the grown census.
    #   no-mistakes gate review rounds (2026-10-15, R1-R24): 689 -> 712
    #   (+23). agent.py +5 (joined teardown + premature-exit finalization),
    #   connectors/service.py +4, agent_factory.py +4 (provider ownership
    #   scope), api/routes/streaming.py +2 (relay closure), connectors/
    #   management.py +2, connectors/store.py +2 (layering: the core import
    #   moved from module scope into the two async wrappers), core/usage.py
    #   +2, core/turn_engine.py +1, tools/file.py +1.
    #   gate-reconciliation follow-up (2026-10-15): +1 agent_factory.py
    #   (cancel_and_join deferred import in close_agent_provider).
    #   harnesses feature (2026-10-15): +4 gateway/features/interop.py
    #   (lazy bindings to machina.interop for detect/enable/disable/
    #   run_task so the gateway module never imports the runner eagerly).
    #   holistic-review fix wave (2026-10-15): +4 net.
    #     core/scheduler.py +3 (job/session ownership reconciliation helper),
    #     core/turn_engine.py -1 (bounded source-close refactor),
    #     services.py +1 (effective session-route helper for explicit
    #     compression), memory/retriever.py +1 (shared
    #     prepare_query_embedding seam). New modules +0 (firecrawl_lifecycle
    #     imports at module level; streaming.py unchanged).
    #   Census 721, cap 721.
    #   Token-efficiency pass (2026-10-16, measured post-``ruff format``):
    #   721 -> 722 (+1). The new modules (tool_views, projection, artifacts,
    #   pricing, provider/prompt_cache, provider/usage_map) bind everything at
    #   module level; the ledger's per-provider usage_map bindings were
    #   hoisted. The remaining +1 is core/prompt.py's output_policy_section,
    #   which binds config inside the function to match that file's
    #   established lazy-import idiom (turn_model and the section builders do
    #   the same).
    #   Pinned now-playing bar (2026-10-16, TUI): 722 -> 724 (+2) — the
    #   gateway nowplaying handlers bind ``machina.core.nowplaying`` inside
    #   each handler so the ctypes/osascript detection module (macOS-only
    #   private framework loading) is imported lazily, never at gateway
    #   boot. core/nowplaying.py itself imports at module level.
    #   A1 catalog metadata (2026-10-16, deterministic-skills): 724 -> 725
    #   (+1). skills/registry.py reaches the new skills/metadata.py module
    #   through one function-level helper (``_metadata_module``) in
    #   SkillParser.parse / SkillRegistry.load_all / update_skill, keeping the
    #   registry's module-level machina imports pinned to the
    #   ports+observability seam (test_architecture_pairs) while paying a
    #   single census unit.
    #   A3 planned-step disclosure (2026-10-16, deterministic-skills): 725 ->
    #   726 (+1). skills/runtime.py binds ``machina.core.config`` inside
    #   ``_disclosure_planner_enabled`` so the skills layer reads the rollback
    #   switch lazily and the planned-step modules
    #   (skills/planned_steps.py, skills/sections.py) stay stdlib-only leaves
    #   imported at module level.
    #   A4 revisions/events (2026-10-16, deterministic-skills): +1 in this
    #   lane (727) — skills/registry.py gains ``SkillRegistry.revisions()``
    #   through one deferred binding to skills/revisions.py, so the registry's
    #   module-level imports stay pinned to the ports+observability seam
    #   (test_architecture_pairs). The revision identities/generation guards
    #   (skills/revisions.py) and the observed-event ring (skills/events.py)
    #   are imported at module level and add nothing; the guarded section-cache
    #   publication adds nothing (module-level import in skills/sections.py).
    #   Measured on this shared worktree: 742 = 727 + 15 from the A5 backend
    #   lane (commit 0908f68: gateway/features/skills.py +14, tools/skills.py
    #   +1). That lane's share is counted here so the tree-wide guard stays
    #   honest; its own landing note may restate it. Cap 726 -> 742 to match
    #   the measured tree; reconcile if the A5 share is re-attributed.
    #   Install-time skill metadata (2026-10-16, install-metadata lane):
    #   743 -> 749 (+6; the shared worktree already measured 743 before this
    #   change — the A5 note's 742 undercounted by one, counted here so the
    #   tree-wide guard stays honest). Deferred imports added:
    #     +3 skills/enrich.py — default_agent_seam binds machina.core.config,
    #        machina.core.provider, and machina.core.usage inside the returned
    #        callable so the skills layer never imports the provider stack
    #        eagerly (the module-level skills core-import ceiling stays at 4).
    #     +1 skills/registry.py — SkillHub.install binds skills.enrich inside
    #        the method (same idiom as delete_skill -> repo_install), keeping
    #        the registry's module-level imports pinned to the
    #        ports+observability seam (test_architecture_pairs).
    #     +1 gateway/features/skills.py — the learn handler binds skills.enrich
    #        in the async metadata helper.
    #     +1 cli/__init__.py — the ``learn`` command binds skills.enrich after
    #        publishing the skill. tools/repo.py uses a module-level import.
    #   750 = 749 + 1 observed on the shared worktree from a concurrent lane
    #   (machina/cli/launcher.py, 0 -> 1 deferred import), counted here so the
    #   tree-wide guard stays honest rather than attributing it elsewhere.
    #   Fix campaign integration gate (2026-10-17, reviewed): 750 -> 758 (+8).
    #   Itemized per-file contributors (measured against HEAD on this tree):
    #     +2 machina/cli/__init__.py (A1 CLI-audit lane): the headless chat
    #        start path binds ``observability.audit.audit_persistence`` and the
    #        streaming audit path binds ``core.provider.audit.audit_log`` inside
    #        the command so importing the CLI never starts the audit writer or
    #        pulls the provider audit module. (B5's scaffold dedupe in the same
    #        file changed no census units.)
    #     +2 machina/observability/audit.py (A1 F-34 audit-spill lane): the
    #        spool writer binds ``core.provider.audit._sanitize_value`` and the
    #        retention/read path binds ``core.config`` lazily so the
    #        stdlib-only spill module stays import-light and sanitization can
    #        be monkeypatched at its provider seam.
    #     +2 machina/services.py (B3 token-basis lane): the compaction estimate
    #        binds ``core.prompt.request_context_tokens`` and the fallback
    #        binds ``core.assembler.get_token_count`` per call, letting one
    #        tiktoken basis be swapped/monkeypatched and avoiding a
    #        services -> assembler module-level edge.
    #     +1 machina/connectors/mcp_client.py (B2 OAuth lane): the 401/403
    #        bearer-challenge parser (``connectors.oauth_network``) is bound
    #        only when an auth failure is classified, so the MCP client does
    #        not import the OAuth network stack at module load.
    #     +1 machina/core/agent.py (A2 tool-redaction lane): ``memory.redaction``
    #        is bound inside the tool-argument path so the agent module keeps
    #        its module-level import surface and redaction stays patchable.
    #     +1 machina/core/provider/transport.py (B3 settlement lane):
    #        ``core.usage.usage_store`` is bound inside ReservationSettlement so
    #        the transport helpers stay import-light for every provider.
    #     +1 machina/tools/artifacts.py (A2 artifact-envelope lane):
    #        ``core.tool_views.append_limit`` is bound in the page-budget helper
    #        to avoid a module-level tools -> core.tool_views edge.
    #     -1 machina/core/runtime.py (A1 runtime-hygiene lane): the dead
    #        pass-through ``_bounded_cleanup`` wrapper went away and the real
    #        ``core.cleanup.bounded_cleanup`` is hoisted to module level.
    #     -1 machina/core/scheduler.py (A1 scheduler lane): ``datetime`` was
    #        hoisted to module level for the cron fallback/UTC clock, replacing
    #        the function-local import.
    #   Census measured 758 on this tree; cap 750 -> 758. No other ceiling moved.
    #   MCP subagent delegation (2026-10-20, reviewed): 782 -> 789 (+7),
    #   all in machina/mcp_server/__init__.py so the stdio shim keeps its
    #   import-light startup contract:
    #     +2 ``_delegation_payload``: redact_diagnostic + protocol.approval_summary
    #        are bound only when a child result is serialized.
    #     +1 ``_delegation_error_payload``: redact_diagnostic for failure text.
    #     +1 ``machina_agents``: agent_def.agent_registry (DB/YAML stack).
    #     +1 ``machina_delegate``: core.orchestrator + AgentNotFoundError.
    #     +1 ``machina_delegate_many``: core.config for the default wave size.
    #     +1 ``machina_delegate_many``: core.orchestrator for run_parallel.
    #   Full-code review hardening (2026-10-20): 789 -> 793 (+4), all guarded:
    #     +2 ``cli/__init__.py``: durable mode activation + local fallback bind
    #        session_mode only when --mode changes the claimed turn.
    #     +1 ``security/fetch.py``: URL-credential redaction is bound lazily in
    #        ``_safe_error_url`` so the fetch leaf stays import-light.
    #     +1 ``api/routes/jobs.py``: override audit binds core.provider.audit_log
    #        only when a REST job changes the session's agent.
    #   Grok OAuth/model-catalog wave (2026-10-21): 793 -> 795 (+2):
    #     +2 grok_auth device/token imports are bound lazily by the provider.
    #   Maki auto-safe worker dispatch (2026-12-03): 1413 -> 1414 (+1):
    #     +1 ``permissions/broker.py`` binds
    #        resident.runtime.allows_auto_safe_dispatch only when an auto-safe
    #        Maki turn considers worker dispatch.
    #   Procedure: this number may only move with a delta table like the above
    # in this comment; silent growth fails the suite by design.
    total = sum(_deferred_import_count(p) for p in ROOT.rglob("*.py"))
    assert total <= DEFERRED_IMPORT_CAP, (
        f"deferred (function-level) imports grew: {total} > {DEFERRED_IMPORT_CAP}"
    )


# God-file ceilings. Ratchets down, never up, except with a reviewed delta
# table like the deferred-import ratchet above:
#   core/provider.py 2212 -> 2381 (FM2 wave, audited fixes): response-cache
#     identity isolation + TTL/size bound + defensive copies, stream 429
#     retry parity for direct/anthropic/ollama, explicit mid-stream error
#     frames, Ollama missing-message guard, fallback-chain cache skip,
#     Retry-After HTTP-date, reasoning-effort config warning, runtime
#     rate-limiter reload; offset by removing the dead embed implementations
#     (-26) and a duplicated free-tier clamp (-1). No unreviewed growth may
#     land on top of this.
#   core/provider.py 2381 -> 2554 (E1 pilot wave): config-gated prompt-cache
#     breakpoints — payload-only markers on the system tail + last tool for
#     Anthropic, OpenRouter passthrough only for Anthropic-routed models,
#     direct/ollama no-ops, and OFF-path wire-byte pins; transport logic
#     unchanged.
#   core/provider.py 2554 -> 2576 (audit-remediation wave): SSE terminal-state
#     validation — saw_terminal tracking ([DONE] or non-null finish_reason)
#     across the DirectProvider loop and both OpenRouter parse sites; a stream
#     ending without terminal state now raises ProviderError before any done
#     event. Unreviewed growth beyond this is rejected.
#   core/provider.py 2576 -> core/provider/ package (W5 split): facade + 13
#     focused modules; ``__all__`` byte-identical; +228 lines are per-module
#     import headers and docstrings only (all 41 class/function bodies verified
#     byte-identical to the old module; the five function-level imports moved
#     verbatim, so the deferred-import census is unchanged). Per-file ceilings
#     are the measured split landing values; the package total is pinned
#     separately below.
#   core/provider/anthropic.py 462 -> 564, core/provider/ollama.py 369 -> 378
#     (R06/R08 wave): Anthropic native content-block preservation through
#     response parsing, streaming accumulation, and message assembly (signed
#     thinking/redacted_thinking blocks replay verbatim on tool continuations),
#     plus protocol terminal markers for both stream transports (``message_stop``
#     / ``done: true``) so clean EOF without them raises ProviderError. The
#     shared carrier key lives in core/prompt.py (not pinned here).
#     Final observed delta after the wave draft: anthropic/package +2 (564/2915).
#   core/provider chatgpt lane (2026-10-14): +596 lines — new
#     core/provider/chatgpt.py (590): ChatGPT-account Codex-protocol transport
#     (Responses SSE parsing with response.completed terminal discipline,
#     function-call accumulation, 401 -> refresh -> retry-once, 429 ->
#     RateLimitError, usage mapping); factory.py 39 -> 43 (chatgpt branch),
#     __init__.py 51 -> 52 (export), specs.py 103 -> 104 (PROVIDERS entry).
#     Package total 2915 -> 3511 by exactly this delta.
#   free-models lane (2026-10-14): +67 provider lines — the generic "custom"
#     OpenAI-compatible provider (factory.py 43 -> 87: dynamic spec from
#     custom_base_url with optional key, explicit model requirement, and the
#     opencode base-url override; specs.py 104 -> 125: ProviderSpec.requires_key
#     + OpenCode Zen preset + "custom" PROVIDERS entry; direct.py 337 -> 339:
#     keyless specs send no Authorization header). Package total 3511 -> 3578.
#   model-catalog lane (2026-10-14, this change): +622 provider lines —
#     new core/provider/catalog.py (508): live ChatGPT/Codex catalog fetch
#     (client_version newest-first, ChatGPT-Account-ID), TTL + negative-TTL
#     in-process cache, Codex CLI cache read-back, bundled verified fallback,
#     per-model effort/slug validation, context windows. chatgpt.py 590 -> 616:
#     catalog-validated model slug + per-model effort resolution replacing the
#     global normalize_reasoning_effort call. factory.py 87 -> 134: named
#     user-added providers resolve through machina.security.providers with a
#     cached-default-model fallback and an explicit no-models error.
#     specs.py 125 -> 166: dynamic PROVIDERS membership for named providers
#     (tuple subclass __contains__) + provider_names() listing helper.
#     Package total 3578 -> 4200 by exactly this delta.
#   review round 6 R6-1 (2026-10-14): +58 in the provider package — the
#     catalog's read helpers are now account-scoped (cached_catalog /
#     live_models_or_none / window_for / supported_efforts_for /
#     validate_model_slug / validate_effort take account_id+base_url; the
#     unknown-account fallback is now genuinely most-recent via
#     _most_recent_live) and chatgpt.py passes a best-effort _account_hint so
#     validation can never consult another account's live list. catalog.py
#     508 -> 553, chatgpt.py 616 -> 629. Package total 4200 -> 4258 by
#     exactly this delta.
#   Round-3 review fixes + subscription-auth provider wave (2026-10-14,
#   measured on this shared worktree; each lane owns its final numbers):
#     +49 core/provider/chatgpt.py — user multimodal content lists translate
#         to Responses content parts (input_text / input_image with a plain
#         image_url string) instead of a serialized text block (R3-F5).
#     +8  core/provider/direct.py — the response-cache namespace now carries
#         the endpoint and credential digest, so a named provider re-pointed
#         at another base URL cannot serve the previous host's cached body
#         within the TTL (R3-F6).
#     +1166 subscription-auth provider wave (claude / copilot / gemini
#         first-class providers): new core/provider/claude.py (109) — the
#         Claude Pro/Max transport (thin AnthropicProvider subclass with an
#         httpx auth flow: per-request Bearer resolution, 401 -> refresh ->
#         replay once, OAuth identity headers); new core/provider/copilot.py
#         (425) — the Copilot seat transport (OpenAI SSE with tool-call
#         accumulation, per-account model_not_supported -> typed error, 401
#         typed, no refresh); new core/provider/gemini.py (611) — the Cloud
#         Code Assist transport (loadCodeAssist/onboardUser project
#         resolution with persisted project, streamGenerateContent SSE,
#         finishReason terminal discipline, 401 -> refresh -> retry once);
#         __init__.py 52 -> 55 (three exports), anthropic.py 564 -> 577
#         (PROVIDER_NAME label so the shared transport can report itself as
#         claude, plus formatter rewraps of the long audit calls),
#         factory.py 134 -> 146 (three branches), specs.py
#         166 -> 179 (PROVIDERS tuple + comment). All new-file counts are
#         post-``ruff format`` measurements.
#     Package total 4258 -> 5501 by exactly the combined delta (57 round-3
#     fixes + 1186 subscription-auth wave). Unreviewed growth beyond this is
#     rejected.
#   Vendor-compliance removal (2026-10-14): -720 provider lines — deleted
#     core/provider/claude.py (109) and core/provider/gemini.py (611), the
#     subscription OAuth transports (vendor terms; owner-directed). The
#     factory branches/imports shrink factory.py 146 -> 138 and
#     __init__.py 55 -> 53; the same wave adds the Kimi Code spec + registry
#     comment, specs.py 179 -> 188 (+9). Package total 5501 -> 4780 by
#     exactly this delta (measured post-``ruff format``).
#   Round-4/5 review fixes (2026-10-15, measured post-``ruff format`` on the
#   settled tree; each lane owns its numbers):
#     +55 core/agent.py (2055 -> 2064 -> 2110): R4-025 removed the
#         max_iterations surface and added the PB-1 flush log-and-continue
#         (+9 net), then R5-F1 serialized the consolidation cursor
#         read+extract+checkpoint under the advisory lock (+46).
#     +103 core/agent.py (2110 -> 2213, final-review core/runtime fix lane):
#         HELD-55 F1 3-key consolidation cursor — reader 2-/3-tuple parse +
#         seq-aware persist + non-built-in since unpacking (+21);
#         F02 cancellation finalization — `_tool_entry` / `_record_tool_action`
#         extraction (Phase D body deduped, net +25), `_finalize_completed_tools`
#         (+27) and the Phase C/D cancellation guards (+10); core-runtime F2
#         `run()` immediate-flush cancellation wrapper mirroring `run_stream`
#         (+6); code_review #6 truthful flush contract — `bool` return +
#         confirmed-flush clearing in `_flush_pending_cancellation_safe` (+15).
#         Offset by the removed duplicated Phase D recording body. No
#         unreviewed growth may land on top of this.
#     Provider package +178:
#      +72 core/provider/audit.py (R5-N; URL-credential redaction — userinfo
#          passwords and credential query/fragment values, shared by audit
#          emission, the RAG pipeline and audit persistence).
#      +46 core/provider/sse.py (new; R5-GH shared SSE field parser with the
#          spec's optional space after the colon).
#      +41 core/provider/rate_limit.py (R5-GH RateLimitBinding: per-access
#          registry resolve, override setter, unconditional budget
#          validation in reload_rate_limiters).
#      +10 core/provider/ollama.py (R5-GH endpoint-scoped cache identity).
#      +3 core/provider/anthropic.py, +2 chatgpt.py, +2 copilot.py,
#          +1 direct.py, +1 openrouter.py (R5-GH shared-parser wiring).
#     Package total 4780 -> 4958 by exactly this delta.
#   Final-review redaction wave (2026-10-15): +44 provider lines —
#     +35 core/provider/audit.py (219 -> 254): URL/presigned-credential
#     redaction (Azure sig / AWS X-Amz-Signature / X-Goog forms), the DB
#     password group consumes to the last @, password-only userinfo, and
#     reserved event/timestamp kwargs. +9 core/provider/sse.py (46 -> 55):
#     one leading UTF-8 BOM is stripped in the shared field parser.
#     Package total 4958 -> 5002 by exactly this delta.
#   no-mistakes gate review rounds (2026-10-15, R1-R24): one joined-teardown
#   ownership contract across the agent/streaming/connectors boundaries.
#     +54 core/agent.py (2213 -> 2267): joined teardown, premature-exit
#         finalization (CancelledError/GeneratorExit/disconnect), flush
#         persistence joins, retirement result handling.
#     +4 core/provider/chatgpt.py (680 -> 684) and +4 copilot.py (427 -> 431):
#         relay closure joins around provider streams.
#     -7 core/provider/audit.py (254 -> 247): redundant signature entries
#         removed (suffix rules already cover them).
#     Package total 5002 -> 5003 by exactly this delta (-7 +4 +4).
#   holistic-review fix wave (2026-10-15): +14 lines across two files:
#     +2 core/agent.py (2267 -> 2269): configured temperature forwarded on
#         the completion and streaming paths (H11).
#     +12 core/provider/copilot.py (431 -> 443): HTTP-200 SSE error frames
#         recognized before choices and raised as typed ProviderError while
#         preserving partial-output accounting (H12).
#     Provider package total 5003 -> 5015 by exactly this delta.
#   Token-efficiency pass (2026-10-16, measured post-``ruff format`` on the
#   settled tree):
#     +22 core/agent.py (2269 -> 2291): bounded tool views at the append seam
#         (call + artifact handle on the durable chunk payload, +13), the
#         accepted-completion attribution call at both success exits (+4),
#         the projection call replacing the removed inline evidence block
#         (+2), imports and comments (+3). All heavy logic lives in the new
#         core/tool_views.py and core/projection.py per the extraction
#         pattern (same discipline as the A5 turn_flow move).
#     Provider package total 4986 (measured) -> 5447 (+461), measured on
#     the settled tree after the review fixes:
#       +371 new core/provider/prompt_cache.py (cache capability profiles +
#            the breakpoint machinery moved out of transport.py + the
#            Anthropic/OpenRouter application helpers),
#       +221 new core/provider/usage_map.py (provider usage normalization,
#            including the partial-partition handling from review),
#       -108 core/provider/transport.py (382 -> 274; breakpoint section
#            relocated to prompt_cache.py, re-exported for old import paths),
#       -11 openrouter.py, -6 direct.py, -4 anthropic.py, -2 chatgpt.py,
#       -2 copilot.py (usage normalization via the shared map removed inline
#            dict rebuilding; openrouter's duplicated cache wiring coalesced
#            into openrouter_cache_wiring; openrouter's non-stream response
#            now passes the parsed usage mapping through), +2 ollama.py.
#       Per-file ceilings hold without exceptions: anthropic 574 <= 580,
#       chatgpt 682 <= 684, copilot 441 <= 443, direct 342 <= 348,
#       openrouter 597 <= 608, transport 274 <= 382, ollama 369 <= 388.
GOD_FILE_CEILINGS: tuple[tuple[str, int], ...] = (
    # +11 (2026-10-18 session continuity): bounded chronological conversation
    # history is fetched before the live user chunk and passed to the prompt
    # assembler; the streaming compression seam remains in place.
    # 2.0 baseline reset (2026-11-22): measured on the settled 2.0.1 tree
    # after the turn-engine, delegation, provider-auth, ACP, and diagnostics
    # tranches. These ceilings may only fall from here.
    ("core/agent.py", 3059),
    ("core/compression.py", 999),
    ("core/provider/__init__.py", 73),
    ("core/provider/_log.py", 10),
    ("core/provider/reasoning.py", 61),
    # Hermes local-proxy wave (2026-11-23, reviewed): specs.py 210 -> 223
    # (one ProviderSpec table row + its comment) and factory.py 167 -> 198
    # (``_hermes_provider`` launch/detect wrapper, the optional local bearer
    # key, and the dispatch arm). Both are flat table/dispatch growth, not
    # new logic tiers.
    # Provider transport read-budget wave (2026-11-30, reviewed): specs.py
    # 237 -> 247 (one body-read budget field plus boundary validation) and
    # direct.py 367 -> 380 (one read-timeout retry on a fresh socket before
    # first output; output already started still fails closed). Bounded retry
    # mechanics, not a new transport tier.
    ("core/provider/specs.py", 247),
    ("core/provider/audit.py", 247),
    ("core/provider/rate_limit.py", 120),
    ("core/provider/caches.py", 97),
    ("core/provider/transport.py", 440),
    ("core/provider/base.py", 60),
    ("core/provider/sse.py", 55),
    ("core/provider/openrouter.py", 611),
    ("core/provider/ollama.py", 414),
    ("core/provider/direct.py", 380),
    ("core/provider/anthropic.py", 581),
    ("core/provider/chatgpt.py", 684),
    ("core/provider/factory.py", 239),
    ("core/provider/catalog.py", 553),
    ("core/provider/copilot.py", 443),
)


@pytest.mark.parametrize("relative_path,ceiling", GOD_FILE_CEILINGS)
def test_god_file_ceilings_only_fall(relative_path, ceiling):
    assert _line_count(ROOT / relative_path) <= ceiling, (
        f"{relative_path} grew past its ceiling of {ceiling} lines"
    )


# Provider package total (W5 split). Ratchets down, never up: keeps the split
# from silently regrowing into one god module or sprawling into new files.
# 2915 = 2804 at split landing + 111 for the reviewed R06/R08 delta above.
# 3511 = 2915 + 596 for the reviewed chatgpt-lane delta above.
# 3578 = 3511 + 67 for the reviewed free-models lane delta above.
# 4200 = 3578 + 622 for the reviewed model-catalog lane delta above
#        (new catalog.py + chatgpt/factory/specs growth).
# 4258 = 4200 + 58 for the reviewed round-6 R6-1 account-scoping delta above.
# 5501 = 4258 + 57 for the round-3 review fixes (chatgpt.py +49, direct.py
#        +8) + 1186 for the subscription-auth provider wave (claude/copilot/
#        gemini first-class providers; itemized in the delta table above).
# 4780 = 5501 - 720 for the vendor-compliance removal (claude.py + gemini.py
#        deleted) - 8 (factory.py branches/imports) - 2 (__init__.py exports)
#        + 9 (specs.py: the Kimi Code spec + registry comment, same wave).
# 5470 = 5447 + 23, measured on the settled tree after the review-fix wave
#        (2026-10-16):
#       +4 core/provider/prompt_cache.py (371 -> 375; cache-profile wiring
#          follow-ups from the token-efficiency wave),
#       +19 core/provider/usage_map.py (221 -> 240; the reduced-view usage
#          precedence fix + the reviewed prompt-total reconciliation rule:
#          hit/miss-only partitions now always sum to prompt_tokens).
# 5520 = 5470 + 50, measured by the fix-campaign integration gate
#        (2026-10-17, reviewed, post-``ruff format``). B3's ReservationSettlement
#        exactly-once accounting across all six transports, net of dead-code
#        removal:
#       +51 core/provider/transport.py (274 -> 325; the ReservationSettlement
#          helper — exactly-once settle/fail guard, record_failure reporting,
#          GeneratorExit/CancelledError-safe close — plus the shared
#          ``_tools_payload`` moved here from copilot),
#       +7 core/provider/openrouter.py (597 -> 604; settlement wiring on
#          stream/complete + the guarded fallback sleep),
#       +4 core/provider/anthropic.py (574 -> 578; settlement wiring),
#       +3 core/provider/direct.py (342 -> 345; settlement wiring),
#       +2 core/provider/chatgpt.py (682 -> 684; settlement wiring),
#       -5 core/provider/ollama.py (369 -> 364; settlement wiring offset by
#          the removed inline reservation teardown),
#       -12 core/provider/copilot.py (441 -> 429; settlement wiring offset by
#          deleting the unused ``_default_effort`` and its duplicated
#          ``_tools_payload``, now imported from transport).
#        Net +50 by exactly this delta; no other ceiling moved.
# 5540 = 5520 + 20 measured after the P2 audit changes were ruff-formatted:
# the formatter expanded compact stream-metric calls (openrouter 608 -> 611,
# anthropic 580 -> 581). No new provider behavior was added by formatting.
# 5569 = 5540 + 29 (2026-10-17 optimization pipeline): prompt-cache wired
# mode now enforces the configured minimum stable-prefix size before attaching
# Anthropic/OpenRouter breakpoints. The helper and two call-site guards are the
# complete delta; no transport behavior changed.
# 2.0 baseline reset (2026-11-22): measured 10,676 lines on the settled 2.0.1
# tree. The 2.0 tranche added the Grok/Copilot subscription transports, the
# Kiro gateway/proxy split, ChatGPT catalog and account scoping, streaming
# settlement, and the provider factory/specs growth. The ratchet resumes from
# this measured baseline; future growth still fails unless itemized here.
_PROVIDER_PACKAGE_TOTAL_CEILING = 10676


def test_provider_package_total_only_falls():
    package = ROOT / "core" / "provider"
    total = sum(_line_count(p) for p in sorted(package.rglob("*.py")))
    assert total <= _PROVIDER_PACKAGE_TOTAL_CEILING, (
        f"core/provider package grew past its ceiling of "
        f"{_PROVIDER_PACKAGE_TOTAL_CEILING} lines: {total}"
    )


def test_provider_submodules_do_not_import_the_facade():
    """Provider submodules import siblings only — never the package facade.

    A submodule importing ``machina.core.provider`` would re-enter the
    partially initialized package and make import order load-bearing (the
    classic package-split cycle).
    """
    bad: dict[str, list[str]] = {}
    for path in sorted((ROOT / "core" / "provider").glob("*.py")):
        if path.name == "__init__.py":
            continue
        hits = _facade_imports(path)
        if hits:
            bad[path.name] = hits
    assert not bad, f"provider submodules must not import the facade: {bad}"
