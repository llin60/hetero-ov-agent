# Skills

Each skill is one task with steps and checks. Rules for writing them: `docs/agent-files.md`;
template: [SKILL_TEMPLATE.md](SKILL_TEMPLATE.md).

| Skill | Role | Use it to |
|---|---|---|
| [ov-hetero-preflight](ov-hetero-preflight/SKILL.md) | any | check the machine and open a session |
| [ov-hetero-baseline](ov-hetero-baseline/SKILL.md) | executor | measure the baseline plan matrix and pick the incumbent |
| [ov-hetero-partition](ov-hetero-partition/SKILL.md) | partitioner | turn a hypothesis into one valid plan |
| [ov-hetero-execute](ov-hetero-execute/SKILL.md) | executor | compile, check and benchmark a plan |
| [ov-hetero-check](ov-hetero-check/SKILL.md) | checker | verify a round and write the verdict |
| [ov-hetero-optimize](ov-hetero-optimize/SKILL.md) | optimizer | run the tuning loop and write back lessons |
