"""Load the text path of an exported OpenVINO VLM/LLM directory (Qwen3.5 layout).

The language model takes `inputs_embeds`, so token embedding is a table lookup done in numpy:
the exported embeddings model is only Gather(Convert(table), ids), and doing it on the host keeps
it identical across every plan. `read_lm` returns a fresh ov.Model each call with a Slice
inserted before lm_head, so prefill returns logits for the last position only (as OpenVINO
GenAI's LLM pipelines do); without it an 8k-token prefill would produce 8 GB of f32 logits.
"""

from __future__ import annotations

import json
import re
from functools import cached_property
from pathlib import Path

import numpy as np
import openvino as ov
from openvino import opset13 as ops

LM_FILES = ("openvino_language_model.xml", "openvino_model.xml")


class Bundle:
    def __init__(self, model_dir: str | Path):
        self.dir = Path(model_dir)
        self.lm_path = next((self.dir / f for f in LM_FILES if (self.dir / f).exists()), None)
        if self.lm_path is None:
            raise FileNotFoundError(f"no language model ({' or '.join(LM_FILES)}) in {self.dir}")
        self._core = ov.Core()

    @cached_property
    def config(self) -> dict:
        cfg = json.loads((self.dir / "config.json").read_text())
        return cfg.get("text_config", cfg)

    @property
    def layer_types(self) -> list[str]:
        n = self.config["num_hidden_layers"]
        return self.config.get("layer_types") or ["full_attention"] * n

    @property
    def hidden_size(self) -> int:
        return int(self.config["hidden_size"])

    @property
    def vocab_size(self) -> int:
        return int(self.config["vocab_size"])

    def read_lm(self, last_token_only: bool = True) -> ov.Model:
        model = self._core.read_model(self.lm_path)
        if last_token_only:
            slice_before_lm_head(model)
        return model

    @cached_property
    def _table(self) -> np.ndarray:
        emb = self._core.read_model(self.dir / "openvino_text_embeddings_model.xml")
        gathers = [op for op in emb.get_ops() if op.get_type_name() == "Gather"]
        if len(gathers) != 1:
            raise ValueError("embeddings model is not a single Gather; host lookup would be wrong")
        node = gathers[0].input_value(0).get_node()
        while node.get_type_name() == "Convert":
            node = node.input_value(0).get_node()
        if node.get_type_name() != "Constant":
            raise ValueError("embedding table is not a Constant")
        self._table_bf16 = node.get_element_type() == ov.Type.bf16
        # get_data() hands bf16 back as float16-typed raw bits; keep the bits, widen per lookup.
        return node.get_data().view(np.uint16) if self._table_bf16 else node.get_data()

    def embed(self, ids: np.ndarray) -> np.ndarray:
        """[T] int ids -> [1, T, hidden] float32."""
        rows = self._table[np.asarray(ids, dtype=np.int64)]
        if self._table_bf16:
            return (rows.astype(np.uint32) << 16).view(np.float32)[None]
        return rows.astype(np.float32)[None]

    @cached_property
    def _tokenizer(self):
        return self._tok_core.compile_model(self.dir / "openvino_tokenizer.xml", "CPU")

    @cached_property
    def _detokenizer(self):
        return self._tok_core.compile_model(self.dir / "openvino_detokenizer.xml", "CPU")

    @cached_property
    def _tok_core(self) -> ov.Core:
        import openvino_tokenizers

        core = ov.Core()
        core.add_extension(openvino_tokenizers._ext_path)
        return core

    def tokenize(self, text: str) -> np.ndarray:
        return np.asarray(self._tokenizer([text])["input_ids"][0], dtype=np.int64)

    def detokenize(self, ids) -> str:
        return str(self._detokenizer(np.asarray([ids], dtype=np.int64))[0][0])

    @property
    def eos_ids(self) -> set[int]:
        eos = self.config.get("eos_token_id")
        gen = self.dir / "generation_config.json"
        if gen.exists():
            eos = json.loads(gen.read_text()).get("eos_token_id", eos)
        return set(eos if isinstance(eos, list) else [eos] if eos is not None else [])


def slice_before_lm_head(model: ov.Model) -> None:
    """Make the logits output cover only the last position.

    The Slice goes on the last residual Add, before the final RMSNorm (per-token, so the result
    is the same) and is named into the last layer's MLP unit: the head unit then sees a static
    [1, 1, hidden] input, which a static-shape device (NPU) can take.
    """
    node = model.get_results()[0].input_value(0).get_node()
    while node.get_type_name() == "Convert":
        node = node.input_value(0).get_node()
    if node.get_type_name() != "MatMul":
        raise ValueError(f"expected lm_head MatMul before logits, found {node.get_type_name()}")
    adds = {}
    for op in model.get_ops():
        m = re.search(r"layers\.(\d+)/aten::add/Add_1$", op.get_friendly_name())
        if m:
            adds[int(m.group(1))] = op
    if adds:
        last = max(adds)
        src, name = adds[last].output(0), f"__module.model.model.language_model.layers.{last}.mlp/hov::last_token/Slice"
    else:  # unknown naming: slice right before lm_head
        src, name = node.input_value(0), "__module.model.lm_head/hov::last_token/Slice"
    targets = list(src.get_target_inputs())
    if any(t.get_node().get_type_name() == "Slice" for t in targets):
        return
    sl = ops.slice(src, np.array([-1], np.int64), np.array([np.iinfo(np.int64).max], np.int64),
                   np.array([1], np.int64), np.array([1], np.int64))
    sl.set_friendly_name(name)
    for t in targets:
        t.replace_source_output(sl.output(0))
    model.validate_nodes_and_infer_types()
