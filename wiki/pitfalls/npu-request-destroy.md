---
id: pitfall.npu.request-destroy
kind: pitfall
summary: Destroying an NPU infer request makes every NPU request created afterwards fail with "L0 pfnAppendGraphExecute ... ZE_RESULT_ERROR_UNINITIALIZED (driver is not initialized)"; the split backend pools stateless NPU requests instead of freeing them.
status: verified
verified_on: 2026-11-20 OpenVINO 2026.3.0, NPU driver 1.28.0.20251218, Core Ultra X7 358H
applies_to: [npu, split]
sources: [hov/split.py (SplitEngine.borrow / give_back)]
---

Repro: compile a stage on the NPU, create a stream (infer requests), run it, drop the stream,
create a new one: the first inference of the new request fails. Keeping the old requests alive
avoids it. `hov bench` never hit it (its streams are alive together); `hov check`, which creates
one stream per prompt, did. Fix: stateless NPU stage requests come from an engine-owned pool;
streams borrow them and return them when released.
