---
name: ov-hetero-optimize
description: Run the heterogeneous-inference tuning loop as the optimizer, choosing one evidence-backed change per round, handing off to partitioner, executor and checker, reading their verdicts, and writing back what was learned. Use when asked to tune or optimize heterogeneous OpenVINO inference, or to continue a tuning session. Not for a single measurement (use `ov-hetero-execute`) or the first baseline (use `ov-hetero-baseline`).
---

# Run the tuning loop

Produces a sequence of rounds in `runs/<session>/`, each ending in a validated verdict, then the
session report and wiki notes. Needs an open session with an incumbent (`ov-hetero-preflight`,
`ov-hetero-baseline`).

## Scope

- **Reads**: `runs/<session>/`: state, ledger, verdicts; `wiki/`;
  [references/levers.md](references/levers.md); `skills/ov-hetero-partition/references/placement-rules.md`.
- **Writes**: `runs/<session>/round-<NN>/hypothesis.md`, `runs/<session>/report.md`, new notes in
  `wiki/experience/`, and evidence-backed rule edits in
  `skills/ov-hetero-partition/references/placement-rules.md`. Anything else is out of scope: stop
  and say why.
- **Never changes**: `configs/`, `assets/`, `plans/baseline/`, `hov/`, `tests/`, other agents'
  records and verdicts: the optimizer improves plans and playbook, not the judge.
- **Outside the repository**: device time for each round (minutes); the round budget in
  `runs/<session>/state.json` caps it.

## Inputs

- Session: from the person or `uv run hov session status <session>`.
- Objective: target metrics and their priority, e.g. "ttft@8192 first, decode@4 must not regress".
  Ask the person if it is not stated.

## Steps

### 1. Read the state before deciding anything

```bash
uv run hov session next <session>
uv run hov session status <session>
uv run hov ledger show <session>
```

If `session next` names another role, the session is mid-round: hand off to that role with the
printed prompt instead of starting a new round.

Read the last round's `verdict.json` notes first, then the wiki notes that match the idea.

**Check**: you can name the incumbent, its numbers on the target metrics (with record paths in
this session: round 0 or an accepting round), and the last verdict's decision. If the incumbent
has no records in this session, run step 4 of `ov-hetero-preflight` first; if the last round has
no verdict, finish that round first.

### 2. Choose one hypothesis

Pick one lever from [references/levers.md](references/levers.md) that the evidence points to: the
bottleneck in the busy fractions (`busy` in bench records), a failed rule you can route around, a
verdict note. Prefer changes with a predicted effect larger than the noise (the A/B interval).
Do not repeat a rejected change unless something it depended on has changed.

```bash
uv run hov round new <session>
```

Fill `round-<NN>/hypothesis.md`: one change, one primary metric, the guard metrics (the other
objective metrics), expected effect and why, evidence, what is ruled out, risk. With several
objectives, alternate the primary metric across rounds rather than changing two things at once.

**Check**: the hypothesis cites at least one record path or wiki note as evidence.

### 3. Hand off and wait for the verdict

Hand off in order: partitioner (`ov-hetero-partition`), executor (`ov-hetero-execute`), checker
(`ov-hetero-check`). With Copilot, use the handoff buttons; with Claude Code, call the subagents
by name. Do not do their steps yourself: a separate checker is the point.

**Check**: `round-<NN>/verdict.json` exists and `uv run hov verdict validate` says `valid: true`.

### 4. Learn from the verdict

- Accepted: the incumbent changed; the next hypothesis starts from it.
- Rejected or held: write in the next hypothesis what the verdict ruled out.
- A measured lesson that will matter again (a rule, a dead end, a lever that works) becomes a
  note in `wiki/experience/` with `status: candidate` and the record paths. A rule that the
  evidence now settles is added to `placement-rules.md` with its evidence.

**Check**: every new note or rule cites a record under `runs/<session>/`.

### 5. Stop or loop

Stop when the round budget is used, two consecutive rounds were held/rejected without new
information, or no hypothesis has evidence behind it. Otherwise go to step 1.

Write the stop reason, the final versus starting incumbent (citing the accepting A/B records),
new knowledge and open levers in `runs/<session>/closing.md`; `hov report` includes it (do not
edit `report.md` by hand: it is regenerated).

```bash
uv run hov report <session>
```

**Check**: `runs/<session>/report.md` exists, ends with your closing notes, and its integrity
lines say the ledger is intact and no round file changed after its decision.

## Returns

- The report path and its results table; the final incumbent versus the starting incumbent per
  target metric, citing the accepting A/B records.
- Rounds that failed and why; levers that need the split runtime (milestone A4).
- New wiki notes and rule edits, with their evidence.

## Pitfalls

- Several changes in one round make the verdict uninterpretable; split them.
- Busy fractions are system-wide: a GPU at 1.0 in a CPU-heavy plan can mean another tenant.
  Check `quiet_before` in the record before reading a bottleneck from them.
