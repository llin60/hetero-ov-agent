---
name: ov-hetero-check
description: Independently verify one tuning round (guard, correctness record, paired A/B against the incumbent per target metric) and write the schema-checked verdict that goes back to the optimizer. Use when you are the checker, or when a round's claims need verifying. Not for proposing changes (use `ov-hetero-optimize`) or producing check/bench records (use `ov-hetero-execute`).
---

# Verify a round and write the verdict

Produces `round-NN/verdict.json` (validated by `hov verdict validate`), A/B and guard records,
and a ledger decision. Start from a fresh context: read the files, not the other agents' summaries.

## Scope

- **Reads**: `runs/<session>/`: hypothesis, plan, check and bench records, ledger;
  `assets/verdict.schema.json`; `configs/check.yaml`.
- **Writes**: `runs/<session>/round-<NN>/verdict.json`, records from `hov ab` / `hov guard`, a
  `hov ledger mark` row, and the incumbent in `runs/<session>/state.json` when accepting. Anything else is out of
  scope: stop and say why.
- **Never changes**: the plan, the other records, `configs/`, `assets/`, `hov/`: a checker that
  edits what it judges is not a check.
- **Outside the repository**: device time for the A/B runs (about 1-5 minutes per metric).

## Inputs

- Session and round: from the executor's hand-off or `uv run hov session status <session>`.
- Target metrics: from `hypothesis.md`.

## Steps

### 1. Guard

```bash
uv run hov guard <session> --round <N>
```

**Check**: `ok: true`, and note the printed `record` path (guard records are timestamped; only
runs with `--round` write one; cite yours). If false, the round is `invalid`: write the verdict with the guard evidence, list
`protected_changed` / `ledger_problems` in the notes, and stop.

### 2. Read the correctness record

Open `round-<NN>/check-<plan>.json`. If it is missing, run
`uv run hov check <plan> --session <session>` yourself.

**Check**: note `passed`, `fusion_ok`, `engine.execution_devices`, and `coverage` (chunk
boundaries are verified only if `max_chunks_in_one_prefill` > 1). For split plans `per_path` lists
each replica path; the worst one sets `overall`. If `passed` or `fusion_ok` is false, the
decision is `reject` (A/B is still useful to explain the miss but not required).

### 3. A/B against the incumbent, per target metric

```bash
uv run hov ab <incumbent plan> <candidate plan> --metric <metric> --session <session>
```

**Check**: each run prints `decision.action` and a `record` path. For a `static_seq` candidate
use only `ttft@N` metrics whose N is a multiple of its `static_seq`.

### 4. Write and validate the verdict

Choose the decision from the table in `docs/protocol.md` ("Decisions"): hov guard failed ->
invalid; correctness or fusion failed -> reject; primary A/B accept and every guard metric's
`guard.status` `ok` -> accept; a guard `regressed` -> hold (trade-off); a guard `inconclusive` ->
rerun that A/B with `--slices 16`, then decide; primary hold -> hold; primary reject -> reject.
Guard metrics are judged by `guard.status` in their A/B record, not by `decision.action`.

Write `round-<NN>/verdict.json` following `assets/verdict.schema.json`. `measured` is the
record's `decision.candidate_median`; `role` is `primary` or `guard` as the hypothesis names them; `claimed` is a number the hypothesis or executor stated for
that metric, or null; quote verbal claims ("a few percent") in the notes instead. `notes` is a message to the optimizer: what the numbers say, why (devices busy,
fusion lost, bottleneck moved), what not to retry.

```bash
uv run hov verdict validate runs/<session>/round-<NN>/verdict.json
```

**Check**: `valid: true`. The validator compares every number and decision with the cited
records; fix the verdict, never the records.

### 5. Record the decision

```bash
uv run hov ledger mark <session> --plan <name> --status <accepted|rejected|held|invalid> \
  --reason "<one line>" --evidence <verdict and records> [--incumbent <candidate plan file>]
```

Add `--incumbent` only for `accepted`.

**Check**: `uv run hov ledger show <session>` shows the new status.

## Returns

- The decision, the validated verdict path, and the notes text.
- Per metric: incumbent median, candidate median, mean gain with its interval, A/B action.

## Pitfalls

- A guard metric's `decision.action` can say `reject` for a loss of ~1% that is within noise
  and tool bias (an A/A test of identical plans once rejected at -0.66%); judge guards by
  `guard.status`, which applies the 2% margin.
- The bench columns of `hov ledger show` are single runs; the A/B column is the evidence. A
  candidate can look fine in its bench row and still lose the A/B (seen in trial-claude-1).
- An A/B `hold` with a large mean gain usually means noisy slices: rerun with more `--slices`
  before concluding, and say so in the notes.
