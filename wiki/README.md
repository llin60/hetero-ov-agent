# Wiki

Notes are markdown with YAML frontmatter:

```yaml
id: pitfall.hetero.one-segment-per-device   # kind.area.slug
kind: pitfall | experience
summary: one sentence
status: candidate | verified | refuted        # refuted notes stay, with the evidence
verified_on: 2026-11-20 OpenVINO 2026.3, Core Ultra X7 358H, Qwen3.5-2B   # when verified
applies_to: [hetero, npu, gpu, cpu, qwen3.5]
sources: [record paths, commits, URLs]
```

`pitfalls/` hold what failed and how it was worked around; `experience/` hold measured lessons.
A note becomes `verified` with a reproducible record; a rule settled twice moves into
`skills/ov-hetero-partition/references/placement-rules.md`.
