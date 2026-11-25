# Trial A5: Claude subagents tune with both backends (2026-11-25)

**What was done.** Four fresh Claude subagents per round (optimizer, partitioner, executor,
checker), each given only its role file, its skill and the handoff prompt, ran a tuning session
with both backends (`ov` and `split`) available. Objective: lower ttft@8192 and ttft@2048, raise
decode@4. Incumbent: `plans/baseline/gpu.json`. Budget 3 rounds. OpenVINO 2026.3, Qwen3.5-2B,
Core Ultra X7 358H. Session `trial-claude-2` (round 1 only) was closed when an external GPU
workload exposed an A/B flaw; the trial continued in `trial-claude-3` on the fixed tool.

**Takeaways.**
- **The agents found both available wins from the wiki and levers, unprompted**, and stopped with
  a reasoned argument when the remaining levers had no predicted gain above noise.

| Round | Change | Primary | Guards | Verdict |
|---|---|---|---|---|
| 1 | `decode_batch` 4 (whole model on GPU as a one-stage split plan) | decode@4 +280.9% [278.3, 283.5] | ttft@8192 ok (+0.18% at 16 slices, after an inconclusive 8-slice run), ttft@2048 ok | accept |
| 2 | + `prefill_chunk` 2048 | ttft@8192 +4.58% [4.35, 4.80] | decode@4 ok, ttft@2048 ok | accept |
| 3 | not opened: no defensible hypothesis (chunk 4096/1024, NPU MLPs, CPU stages, replicas, THROUGHPUT hint all argued from records) | | | stop |

  Final plan: `plans/examples/split-gpu-batch4-chunk2048.json`.
- **The checker protected the result twice.** In `trial-claude-2` it held the same round 1 because
  ttft@8192 read -8.1%; an A/A test then showed the -8% came from a vLLM workload sharing the GPU,
  which led to `hov ab` checking idle devices around every slice. In `trial-claude-3` it reran an
  inconclusive guard with 16 slices instead of guessing.
- **Knowledge written back with evidence**: two candidate wiki notes
  (`split-chunk2048-batch4-20261125.md`, `split-ttft8192-run-variance-20261125.md`) and one
  placement-rule row, each citing records.
- **Friction.**
  - Claude Code's auto-mode classifier blocked the checker's `hov ledger mark` in round 2; the
    owner approved running it. Allow `uv run hov` for unattended sessions.
  - Agents running `hov guard` for their own reassurance wrote records into decided rounds; only
    `--round` runs write records now.
  - The optimizer had to edit `report.md` by hand for its stop reasoning; closing notes now go in
    `closing.md`, which `hov report` includes.
  - Instruction gaps (fixed in the same commit): round-0 records location and baseline mark,
    backend re-expression vs "one change", which metrics are guards, restating numbers next to
    record paths, A/B records outside sessions as evidence, executor inputs when the hand-off
    omits the plan path.

| | Claude, HETERO only (2026-11-20) | Copilot, HETERO only (2026-11-20) | Claude, both backends (this trial) |
|---|---|---|---|
| rounds / budget | 1 / 2 | 1 / 8 | 2 / 3 (stopped itself) |
| accepted | 0 (hold) | 0 (hold; accept after tool fix) | 2 |
| decode@4 vs GPU baseline | +3% (trade-off, not accepted) | unchanged | +281% |
| ttft@8192 vs GPU baseline | - | +4.7% (re-measured) | +4.6% |
| manual interventions | 0 | 0 (terminal approvals) | 1 (ledger mark permission) |

## Reproduce

Session files: `runs/trial-claude-3/` (ledger, rounds 01-02, report with closing notes),
`runs/trial-claude-2/` (round 1, contaminated guard), A/A records in `runs/ab/`.
