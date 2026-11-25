---
name: ov-hetero-execute
description: Compile a plan, run the correctness check and the benchmarks with results recorded in the session, and report failures as results. Use when you are the executor, or when a plan needs its check and bench records. Not for writing or fixing plans (use `ov-hetero-partition`) or for accepting them (use `ov-hetero-check`).
---

# Check and benchmark a plan

Produces `round-NN/check-<plan>.json`, `round-NN/bench-<plan>.json` and their ledger rows.
Needs a validated plan from the partitioner.

## Scope

- **Reads**: `runs/<session>/`: the plan, `runs/<session>/round-<NN>/hypothesis.md`, `runs/<session>/state.json`;
  `docs/protocol.md`.
- **Writes**: `runs/<session>/round-<NN>/`: records written by `hov check` / `hov bench`. Anything
  else is out of scope: stop and say why.
- **Never changes**: the plan file, `plans/baseline/`, `configs/`, `assets/`, `hov/`: if the plan
  fails, the partitioner changes it in a new round.
- **Outside the repository**: a few minutes of device time per plan (longer with CPU or NPU
  segments and `ttft@8192`).

## Inputs

- Session, round and plan path: from the partitioner's hand-off; otherwise the round from
  `runs/<session>/state.json` and the plan from the `Candidate plan` line of `hypothesis.md`.
- Metrics: the primary and guard metrics in `hypothesis.md` (e.g. primary `decode@4`, guards
  `ttft@8192` -> `--ttft 8192 --decode 4`); if it names none, the default
  `--ttft 512,2048,8192 --decode 1,4`.

## Steps

### 1. Smoke-test the plan

```bash
uv run hov run runs/<session>/plans/<name>.json --max-new 16
```

**Check**: the output has `text` that reads as a sensible answer, and `engine.execution_devices`
lists the devices the plan intends. An `error` here is the round's result: go to step 4.
Skip this step for `static_seq` plans (they cannot generate). The smoke test is not recorded:
report only whether it worked, not its timings.

### 2. Correctness

```bash
uv run hov check runs/<session>/plans/<name>.json --session <session>
```

**Check**: the record path is printed; `passed` and `fusion_ok` are its verdict. Do not retry a
failed check with other settings: report it.

### 3. Benchmarks

```bash
uv run hov bench runs/<session>/plans/<name>.json --session <session> --ttft <lengths> --decode <streams>
```

For `backend: split` plans add `--trace`: one Chrome trace per metric lands next to the record
(`trace` field), for the optimizer to find the critical stage.

**Check**: the record path is printed and `quiet_before.quiet` is true. If the bench refused
because devices were busy, wait and rerun; never pass `--no-quiet` in a tuning session.

### 4. Hand off

Report to the checker: the plan path, the record paths, `passed`/`fusion_ok`, and any `error`
line verbatim. You may quote a value from a record next to its path; never compare it with
another run or call it a speedup: the checker measures speedups itself with `hov ab`.

**Check**: every number you mention is visible in a record you name.

## Returns

- Plan path; check and bench record paths; correctness and fusion flags; errors verbatim.
- Execution devices and compile time from the check record's `engine` field.

## Pitfalls

- Changing the plan "to make it work" during execution hides the failure from the ledger and
  breaks the one-change-per-round rule. Report and hand back.
