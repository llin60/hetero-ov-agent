---
name: ov-hetero-partition
description: Turn a round's hypothesis into one valid plan file (device placement of model units, device properties, chunking) that differs from the incumbent in exactly the stated way. Use when you are the partitioner, or when a hypothesis needs a plan. Not for running or judging the plan; use `ov-hetero-execute` and `ov-hetero-check`.
---

# Write the plan for a hypothesis

Produces `runs/<session>/plans/rNN-<slug>.json`, validated, with `parent` set to the incumbent.
Needs `round-NN/hypothesis.md` from the optimizer.

## Scope

- **Reads**: `runs/<session>/`: hypothesis, incumbent plan, ledger; `docs/plan-format.md`;
  `wiki/pitfalls/`; [references/placement-rules.md](references/placement-rules.md).
- **Writes**: `runs/<session>/plans/rNN-<slug>.json`. Anything else is out of scope: stop and say why.
- **Never changes**: `plans/baseline/`, `configs/`, `hov/`: a plan is data, not a code change.
- **Outside the repository**: none (validation compiles nothing).

## Inputs

- Session and round: from the optimizer's hand-off or `uv run hov session status <session>`.
- The hypothesis: `runs/<session>/round-NN/hypothesis.md`.

## Steps

### 1. Read the hypothesis and the incumbent

```bash
uv run hov session status <session>
cat runs/<session>/round-<NN>/hypothesis.md
```

**Check**: you can state the one change in a sentence (e.g. "move the GPU/CPU cut from layer 12
to layer 16"). If the hypothesis changes several things, or none, hand it back to the optimizer.

### 2. Look up the units and the rules

```bash
uv run hov units
```

Read [references/placement-rules.md](references/placement-rules.md) for what compiles, what is
numerically wrong on which device, and which properties exist. Choose the backend: `ov` (one
compiled model; HETERO needs one contiguous segment per device) or `split` (stages with
replicas, NPU MLP stages, pipelined prefill; format in `docs/plan-format.md`, examples in
`plans/examples/`). Keep the incumbent's backend unless the hypothesis is about changing it.

**Check**: the change does not hit a rule marked "fails" there; if it does, return to the
optimizer with the rule and its wiki note instead of writing the plan.

### 3. Write the plan

Copy the incumbent plan, set a new `name` of the form `rNN-<slug>` (round number, short slug), set
`parent` to `incumbent_plan_name` from `hov session status`, write a `notes` line that restates
the hypothesis, then make the change. Save it as `runs/<session>/plans/rNN-<slug>.json`.

```bash
uv run hov plan diff <incumbent plan file> runs/<session>/plans/rNN-<slug>.json
```

**Check**: `changes_besides_name_notes_parent` lists only the keys the stated change touches.
If the change needs another backend (e.g. `decode_batch` needs `split`), `backend`, `device` and
`stages` also appear; that is one change when the stages re-express the incumbent's placement
exactly (`docs/protocol.md`, "What counts as one change").

### 4. Validate

```bash
uv run hov plan validate runs/<session>/plans/<name>.json
```

**Check**: `valid: true` with no warnings. For HETERO plans `segments` shows each device once (a
segment warning means HETERO will fail to compile it: fix the placement or hand back to the
optimizer); for single-device plans `segments` is null, which passes.

## Returns

- The plan path, its segments line from `hov plan validate`, and the diff against the incumbent.
- Any rule from the references that the hypothesis came close to, so the checker knows.

## Pitfalls

- A device in two segments (GPU -> CPU -> GPU) does not compile with HETERO on this model; give
  each device one contiguous run of units, or use the split backend.
- Split stages must tile the units in order: `["L0-L11", "L12.mixer"]` then `"L12.mlp"` then
  `["L13-L23", "head"]`; a range with `.mlp` selects only MLP units.
- `prelude` follows `L0.mixer`; moving layer 0 moves the shared shape work with it.
- Plans with `static_seq` are prefill-only; say so in `notes` so the executor skips decode.
