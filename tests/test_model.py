"""Tests on the real model graph (no device inference beyond the CPU embeddings check)."""

from pathlib import Path

import numpy as np
import openvino as ov
import pytest

from hov import graph, plan, units
from hov.model import Bundle
from hov.paths import default_model

pytestmark = pytest.mark.skipif(not Path(default_model()).exists(), reason="model not on this machine")


@pytest.fixture(scope="module")
def bundle():
    return Bundle(default_model())


def test_every_op_has_a_unit_and_states_pair(bundle):
    m = bundle.read_lm()
    u = units.assign_units(m)
    assert set(u) == {op.get_friendly_name() for op in m.get_ops()}
    reads = {op.get_variable_id(): u[op.get_friendly_name()] for op in m.get_ops() if op.get_type_name() == "ReadValue"}
    for sink in m.get_sinks():
        assert u[sink.get_friendly_name()] == reads[sink.get_variable_id()]
    head = [r for r in units.summary(m, bundle.layer_types) if r["unit"] == "head"][0]
    assert head["weight_mb"] > 900  # the tied lm_head weight belongs to the head, not the prelude


def test_last_token_slice_and_embedding(bundle):
    m = bundle.read_lm()
    assert m.outputs[0].get_partial_shape()[1].get_max_length() == 1
    ids = bundle.tokenize("The capital of France is")
    emb = ov.Core().compile_model(bundle.dir / "openvino_text_embeddings_model.xml", "CPU")(ids[None])[0]
    assert np.array_equal(emb, bundle.embed(ids))


def test_localize_leaves_only_hidden_and_inputs(bundle):
    m = bundle.read_lm()
    p = plan.normalize({"schema": "plan.v1", "name": "t", "device": "HETERO:GPU,CPU",
                        "affinity": {"default": "GPU", "rules": [{"select": "L12.mlp", "device": "CPU"}]}})
    rep = graph.localize(m, units.assign_units(m), plan.unit_devices(p, bundle.layer_types),
                         bundle.layer_types, bundle.hidden_size)
    assert rep.remaining == [] and rep.rebuilt > 0


def test_split_stages_match_the_whole_model_bit_exactly(bundle):
    """CPU f32: three stage models chained (one cut inside a layer) equal the whole model."""
    from hov import stages

    plan = {"stages": [{"id": "a", "select": "L0-L5"}, {"id": "b", "select": ["L6-L10", "L11.mixer"]},
                       {"id": "c", "select": ["L11.mlp", "L12-L23", "head"]}]}
    sm = stages.extract(plan, bundle)
    assert [len(s.model.get_sinks()) for s in sm] == [12, 12, 24]
    core = ov.Core()
    cfg = {"INFERENCE_PRECISION_HINT": "f32", "KV_CACHE_PRECISION": "f32"}
    reqs = [core.compile_model(s.model, "CPU", cfg).create_infer_request() for s in sm]
    full = core.compile_model(bundle.read_lm(), "CPU", cfg).create_infer_request()
    ids, past = bundle.tokenize("The capital of France is Paris, and the capital of Germany is"), 0
    for chunk in (ids[:7], ids[7:], ids[:1], ids[1:2]):
        t = len(chunk)
        feed = {"inputs_embeds": bundle.embed(chunk), "attention_mask": np.ones((1, past + t), np.int64),
                "position_ids": np.broadcast_to(np.arange(past, past + t), (4, 1, t)).copy(),
                "beam_idx": np.zeros(1, np.int32)}
        full.infer(feed)
        h = None
        for s, r in zip(sm, reqs):
            inp = {k: v for k, v in feed.items() if k in s.inputs}
            if h is not None:
                inp[stages.HIDDEN_IN] = h
            r.infer(inp)
            h = r.get_output_tensor(0).data.copy()
        assert np.array_equal(h, full.get_output_tensor(0).data)
        past += t


def test_batch_group_matches_single_streams(bundle):
    """CPU f32: streams of different lengths merged into one batch (left-padded KV) decode exactly
    as they do alone."""
    from hov.engine import make_engine

    plan = {"schema": "plan.v1", "name": "b", "backend": "split", "decode_batch": 2,
            "config": {"INFERENCE_PRECISION_HINT": "f32", "KV_CACHE_PRECISION": "f32"},
            "stages": [{"id": "a", "select": "L0-L11", "replicas": [{"device": "CPU"}]},
                       {"id": "b", "select": ["L12-L23", "head"], "replicas": [{"device": "CPU"}]}]}
    e = make_engine(plan, bundle)
    prompts = [bundle.tokenize("The capital of France is"), bundle.tokenize("One, two, three, four, five, six,")]
    alone = []
    for ids in prompts:
        s = e.stream()
        out = [s.prefill(ids)]
        for tok in (11, 22, 33):
            out.append(s.forward([tok]))
        alone.append(np.stack(out))
    streams = [e.stream() for _ in prompts]
    firsts = [s.prefill(ids) for s, ids in zip(streams, prompts)]
    g = e.batch(streams)
    batched = [[f] for f in firsts]
    for tok in (11, 22, 33):
        rows = g.step([tok, tok])
        for r in range(2):
            batched[r].append(rows[r])
    for r in range(2):
        np.testing.assert_allclose(np.stack(batched[r]), alone[r], rtol=0, atol=1e-4)
