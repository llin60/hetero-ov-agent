---
name: ov-hetero-baseline
description: Measure the OpenVINO baseline plan matrix (single devices, HETERO automatic, pipeline-parallel and manual splits) for correctness, TTFT and multi-stream decode, and pick the incumbent per metric. Use when a model, driver or OpenVINO version is new, or before the first tuning round. Not for judging a candidate against the incumbent; use `ov-hetero-check`.
---

# Measure the baseline matrix

Produces ledger rows for every plan in `plans/baseline/` and names the incumbent plan for each
target metric. Needs an open session (`ov-hetero-preflight`).

## Scope

- **Reads**: `plans/baseline/`: the protected baseline plans; `docs/plan-format.md`.
- **Writes**: `runs/<session>/`: check and bench records, ledger rows, `runs/<session>/state.json` incumbent.
  Anything else is out of scope: stop and say why.
- **Never changes**: `plans/baseline/`, `configs/`, `assets/`: the baseline is what candidates
  are compared against.
- **Outside the repository**: about 30-60 minutes of GPU/NPU/CPU time for the whole matrix.
  Confirm with the owner before starting.

## Inputs

- Session: from `ov-hetero-preflight`.
- Target metrics: from the person; default `ttft@512,2048,8192` and `decode@1,4`.

## Steps

### 1. Validate the baseline plans

```bash
uv run hov plan validate plans/baseline/*.json
```

**Check**: every plan is `valid`. Warnings about NPU static shapes are expected for the HETERO
automatic plans that list NPU.

### 2. Check and benchmark every plan

For each plan file `P` in `plans/baseline/`:

```bash
uv run hov check P --session <session>
uv run hov bench P --session <session> --ttft 512,2048,8192 --decode 1,4
```

**Check**: each command printed a `record` path. A non-zero exit with an `error` field is a
result (the plan does not compile or run here), already in the ledger; keep going.

### 3. Read the table and pick incumbents

```bash
uv run hov ledger show <session>
```

For each target metric, the incumbent is the fastest plan with `correct = yes`. Look at the
`engine.execution_devices` in each record: HETERO automatic plans often put everything on one
device, which makes them the same plan as that device's single-device baseline.

**Check**: every incumbent has a check record with `passed: true` and `fusion_ok: true`.

### 4. Record the decision

```bash
uv run hov ledger mark <session> --plan <name> --status baseline --reason "<metric>: fastest correct baseline" \
  --evidence runs/<session>/bench-<name>.json runs/<session>/check-<name>.json --incumbent plans/baseline/<name>.json
```

**Check**: `uv run hov session status <session>` shows the incumbent.

## Returns

- The ledger table (`hov ledger show`), with failures and their errors.
- Incumbent per metric and why; plans that failed to compile and the error line.
- What the HETERO automatic modes actually did (execution devices), in one line each.

## Pitfalls

- Comparing two baseline medians from different runs is not a speedup claim; it only orders
  candidates for the first hypothesis. Claims need `hov ab`.
- `npu-static256` is prefill-only: it has no decode numbers and no correctness check by design.
