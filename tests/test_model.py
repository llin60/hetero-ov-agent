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
