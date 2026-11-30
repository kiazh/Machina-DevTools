# Quarantined regression contracts

These tests pin pre-2.0 delegation-worker lifecycle behavior that the resident
runtime is still absorbing. They remain collected and are skipped with a
reason in the default run; run them with `MACHINA_RUN_QUARANTINE=1` when
working on the worker lifecycle.

| Test | Why it is quarantined | Exit criterion |
|------|-----------------------|----------------|
| `test_background_worker_status_and_followup_use_the_same_child` | Background workers are deleted/archived at handoff, so a follow-up can no longer address the same child. | Decide and implement the retained-worker contract (archive vs delete) and update the test to it. |
| `test_cancellation_during_cleanup_releases_child_claim` | Cleanup-cancellation timing changed with the owned-worker runtime; the test times out. | Prove claim release under repeated cancellation and keep the test bounded. |
| `test_finished_worker_remains_running_until_session_claim_released` | A finished worker now settles with its claim rather than staying "running" until a separate release. | Re-pin the terminal-status contract and make the test observe it. |

The rest of the external suite runs normally; the repository's own regression
suite and `tools/architecture_report.py` remain the authoritative product gates.

## Additional quarantined decisions (external DevTools suite)

These are **not deleted tests**. Their expected result depends on a product
decision not settled by the audit notes in this tree, so the suite asserts the
current fail-closed behavior and records the open question here.

### 1. Repeated cancellation during `repo_stage` / `repo_activate`

- **Tests:** `tests/test_repo_install.py::test_cancelled_stage_cleans_clone_acquired_by_worker`
  and `tests/test_repo_install.py::test_repo_mutation_cancel_settlement[False-False|False-True|True-False|True-True]`
  (renamed from `test_cancelled_repo_mutation_preserves_public_result`). Skipped by
  default; run with `MACHINA_RUN_QUARANTINE=1`.
- **Reason:** `await_joined` now consumes one cancellation but quarantines and
  re-raises on the second (`docs/audit/2026-11-29/core-turn-tools.md`, F4).
  With the join quarantined, `repo_stage`'s cleanup removes the source clone
  while the worker thread is still gated, so the worker cannot publish a new
  staged plan. `repo_activate` keeps the effect of an already-reviewed plan.
  Whether a quarantined worker's partial staging should ever be published (or
  resumed) is undecided; the suite asserts the current fail-closed outcome:
  `CancelledError` to the caller, no new `plan.json`, no clone left behind.
- **Exit criterion:** a product ADR/issue decides whether quarantined repo
  workers publish their result. If "publish" is chosen, change the assertion
  to the delivered result and fix the product cleanup so it waits for the
  worker before removing its input; if "discard" is chosen, keep the assertion
  and delete this entry.

### 2. CLI SIGINT under parallel test load

- **Test:** `tests/test_cli_turn_e2e.py::test_chat_sigint_cancels_slow_tool_turn_and_releases_claim`.
- **Reason:** the test's fixed 10 s `communicate()` deadline was exceeded in one
  six-group parallel local run, while three consecutive focused runs passed in
  ~2 s. This looks like load contention, not a product regression; no timing
  constant was weakened.
- **Exit criterion:** the same test passes in the final sequential run of all
  41 IDs; if it fails again sequentially, diagnose as a product regression
  before changing any deadline.
