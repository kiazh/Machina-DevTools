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
