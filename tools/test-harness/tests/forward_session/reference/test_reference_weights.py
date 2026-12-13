"""The reference streams the engines' cached weights, sized by the parameter inventory."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from kamerton_benchmark.forward_session.reference_answer import (
    cached_weight_records,
    weights_budget,
)
from kamerton_benchmark.forward_session.reference_weights import (
    cache_synthesized_weights,
    matching_weights,
)
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject, sha256_bytes
from kamerton_benchmark.storage.completion_bytes import fp32_parameter_extent
from kamerton_benchmark.storage.store_io import open_stored_directory
from kamerton_canonical.configuration import ModelConfiguration
from kamerton_canonical.engine import parameter_specs
from kamerton_canonical.tensorpack import (
    WHOLE_BYTES_ADAPTER_MAXIMUM_FILE_BYTE_COUNT,
    TensorDType,
    TensorRecord,
    encode_tensor_records,
)

# The frozen benchmark network 1 (workload_profile.py).
_NETWORK_1 = ModelConfiguration(
    input_width=32,
    model_width=512,
    intermediate_width=1376,
    block_count=4,
    output_width=1,
    output_bias=False,
    rms_epsilon=9.999999974752427e-7,
)
# Read: the size of network 1's cached FP32 weights under build/benchmark/reference-weights/.
_NETWORK_1_WEIGHTS_BYTES = 33_896_832
_SMALL_NETWORK = ModelConfiguration(
    input_width=32,
    model_width=8,
    intermediate_width=16,
    block_count=2,
    output_width=1,
    output_bias=False,
    rms_epsilon=9.999999974752427e-7,
)
# Synthetic seeded-weights bytes and the network/seed index they are cached under.
_SEEDED_PAYLOAD = b"synthetic seeded canonical weights"
_SEEDED_WORKLOAD: JsonObject = {
    "model_configuration": {"input_width": 32, "model_width": 8},
    "initialization_input": {"path": "seed.json", "byte_count": 7, "sha256": "1" * 64},
}


def _cache(directory: Path, model: ModelConfiguration) -> tuple[JsonObject, bytes]:
    """One FP32 record per canonical parameter, cached by checksum as the timed run does."""
    records = tuple(
        TensorRecord(
            name=spec.name,
            dtype=TensorDType.FP32,
            shape=spec.shape,
            payload=np.full(spec.shape, 0.25, dtype="<f4").tobytes(),
        )
        for spec in parameter_specs(model)
    )
    payload = encode_tensor_records(records, weights_budget(model))
    digest: JsonObject = {"byte_count": len(payload), "sha256": sha256_bytes(payload)}
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{digest['sha256']}.tpk").write_bytes(payload)
    return digest, payload


def test_should_decode_cached_weights_when_the_pack_exceeds_the_whole_bytes_limit(
    tmp_path: Path,
) -> None:
    # Given: network 1's cached weights, larger than the 16 MiB whole-bytes adapter.
    digest, payload = _cache(tmp_path / "weights", _NETWORK_1)
    assert len(payload) > WHOLE_BYTES_ADAPTER_MAXIMUM_FILE_BYTE_COUNT

    # When: the reference reads them.
    records = cached_weight_records(tmp_path / "weights", digest, _NETWORK_1)

    # Then: every parameter of the inventory is decoded, at its exact size.
    assert len(payload) == _NETWORK_1_WEIGHTS_BYTES
    assert sorted(record.name for record in records) == sorted(
        spec.name for spec in parameter_specs(_NETWORK_1)
    )


def test_should_refuse_cached_weights_when_their_size_differs_from_the_inventory(
    tmp_path: Path,
) -> None:
    # Given: an authentic cached pack whose size is another network's inventory.
    digest, _payload = _cache(tmp_path / "weights", _SMALL_NETWORK)

    # When: the reference reads it as network 1's weights.
    with pytest.raises(BenchmarkError) as refusal:
        cached_weight_records(tmp_path / "weights", digest, _NETWORK_1)

    # Then: it is refused by size before any byte is decoded.
    assert refusal.value.code == "BENCH_REFERENCE_WEIGHTS"
    assert "parameter inventory" in str(refusal.value)


@pytest.mark.parametrize(
    ("model_width", "intermediate_width", "block_count", "file_bytes"),
    (
        pytest.param(512, 1376, 4, 33_896_832, id="network-1"),
        pytest.param(768, 2048, 16, 302_152_064, id="network-2"),
    ),
)
def test_should_size_the_weights_with_the_one_parameter_extent_when_a_network_is_budgeted(
    model_width: int, intermediate_width: int, block_count: int, file_bytes: int
) -> None:
    # Given: a benchmark network's model configuration
    model = ModelConfiguration(
        input_width=32,
        model_width=model_width,
        intermediate_width=intermediate_width,
        block_count=block_count,
        output_width=1,
        output_bias=False,
        rms_epsilon=9.999999974752427e-7,
    )
    # When: the cached weights' budget and the forward masters' extent are derived
    extent = fp32_parameter_extent(model)
    budget = weights_budget(model)
    # Then: both come from the one FP32 parameter extent, at the network's known size
    assert extent[0] == file_bytes
    assert extent == (
        budget.maximum_file_byte_count,
        budget.maximum_tensor_count,
        budget.maximum_total_payload_byte_count,
    )


def test_should_replace_truncated_weights_when_an_interrupted_synthesis_left_partial_bytes(
    tmp_path: Path,
) -> None:
    # Given: a cache holding only a truncated <sha256>.tpk from an interrupted synthesis.
    directory = tmp_path / "reference-weights"
    directory.mkdir()
    name = sha256_bytes(_SEEDED_PAYLOAD)
    (directory / f"{name}.tpk").write_bytes(_SEEDED_PAYLOAD[:5])

    # When: the seeded weights are cached again.
    digest = cache_synthesized_weights(directory, _SEEDED_WORKLOAD, _SEEDED_PAYLOAD)

    # Then: the bytes hash to their name, the index follows them, and no staging file remains.
    assert (directory / f"{name}.tpk").read_bytes() == _SEEDED_PAYLOAD
    assert sorted(path.name for path in directory.iterdir()) == [f"{name}.json", f"{name}.tpk"]
    assert matching_weights(directory, _SEEDED_WORKLOAD) == [digest]


def test_should_refuse_synthesized_weights_when_their_index_names_another_seed(
    tmp_path: Path,
) -> None:
    # Given: weights already cached and indexed for one seed.
    directory = tmp_path / "reference-weights"
    cache_synthesized_weights(directory, _SEEDED_WORKLOAD, _SEEDED_PAYLOAD)
    other_seed: JsonObject = {
        **_SEEDED_WORKLOAD,
        "initialization_input": {"path": "seed.json", "byte_count": 7, "sha256": "2" * 64},
    }

    # When: the same bytes are cached for another seed.
    with pytest.raises(BenchmarkError) as refusal:
        cache_synthesized_weights(directory, other_seed, _SEEDED_PAYLOAD)

    # Then: the conflict is refused and the original index is kept.
    assert refusal.value.code == "BENCH_REFERENCE_WEIGHTS"
    assert len(matching_weights(directory, _SEEDED_WORKLOAD)) == 1
    assert matching_weights(directory, other_seed) == []


def test_should_refuse_a_missing_directory_when_it_is_opened_without_create(
    tmp_path: Path,
) -> None:
    # Given: a state path whose directory does not exist.
    missing = tmp_path / "absent"

    # When: it is opened without permission to create it.
    with pytest.raises(BenchmarkError) as refusal:
        open_stored_directory(missing, create=False)

    # Then: the open is refused and nothing is created.
    assert refusal.value.code == "BENCH_STATE_ROOT"
    assert not missing.exists()
