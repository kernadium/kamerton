"""Persisted native cache names use only the approved VOCAB/GRAPH union and block grammar."""

import hashlib
import json
import re
from dataclasses import replace
from pathlib import Path

import pytest

from kamerton_triton.configuration import (
    ConfigurationRecord,
    NumericDataType,
    parse_configuration,
    serialize_configuration,
)
from kamerton_triton.engine.cache.cache_inventory import cache_inventory
from tests.engine.graph.graph_forward_test_support import admitted_graph_configuration


@pytest.mark.parametrize(
    "dtype", (NumericDataType.FP32, NumericDataType.BF16), ids=("fp32", "bf16")
)
def should_use_the_approved_name_union_and_fixed_block_ordinals(dtype: NumericDataType) -> None:
    # Given: eleven blocks expose the decimal-versus-lexicographic ordering boundary.
    original = admitted_graph_configuration(compute_dtype=dtype, output_bias=True)
    payload = serialize_configuration(
        ConfigurationRecord(
            replace(original.model_configuration, block_count=11),
            None,
            original.execution_configuration,
            original.workload_configuration,
        )
    )
    configuration = parse_configuration(
        payload,
        expected_byte_count=len(payload),
        expected_sha256=hashlib.sha256(payload).hexdigest(),
    )
    decisions = Path(__file__).resolve().parents[6] / "spec/decisions"
    vocabulary = json.loads((decisions / "VOCAB-001.json").read_bytes())["normative_value"]
    graph = json.loads((decisions / "GRAPH-001.json").read_bytes())["normative_value"]
    stems = {stem for concept in vocabulary["semantic_concepts"] for stem in concept["stems"]}
    structural = set()
    for entry in graph["parameter_inventory"]["generation_order"]:
        for named in entry.get("ordered_entries", [entry]):
            structural.update(named["name"].split("."))
    allowed = stems | structural | set(graph["logical_shapes"])
    # When: the emitted native inventory is projected into persisted TensorPack names.
    names = [item.name for item in cache_inventory(configuration)] + [
        "activation_cache.configuration"
    ]
    block_ordinals = []
    # Then: every token is approved and ordinal spelling preserves graph order beyond block nine.
    for name in names:
        tokens = name.split(".")
        for index, token in enumerate(tokens):
            if index and tokens[index - 1] == "blocks":
                assert re.fullmatch(r"[0-9]{8}", token)
                assert int(token) < 11
                block_ordinals.append(token)
            else:
                assert token in allowed, name
    assert sorted(set(block_ordinals)) == [f"{number:08d}" for number in range(11)]
