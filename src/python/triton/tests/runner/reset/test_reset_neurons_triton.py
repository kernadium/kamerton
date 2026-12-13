"""Given/When/Then physical ROCm reset-neurons through the process entry at q8 scale.

``Q8_SCALE_WIDTH`` makes every block matrix 64 x 64 = 4096 elements, so the hybrid variant keeps
its block-matrix moments as 16 blockwise-q8 blocks each and the device reset programs re-encode
real q8 blocks. The original process matrix resets initial state, whose moments are zero, so the
re-encoded blocks keep zero codes; the canonical codec oracle must produce exactly those bytes.
Every published artifact is compared with the canonical oracles: reset material and slice
digests, moments and beta products, and the neuron reset ledger. The process answer, the native
answer and a repeated process answer must be byte-identical. The later-state case first performs
a real training update and checks count preservation and selective cohort-age reset.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Final, cast

import numpy as np
import pytest
import torch
from kamerton_canonical.engine import NeuronResetSliceAddress, materialize_neuron_reset_weights
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_ledger import (
    advance_neuron_reset_generation_ledger,
    decode_neuron_reset_generation_ledger,
    encode_neuron_reset_generation_ledger,
)
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_material import reset_slice_sha256
from kamerton_canonical.optimizer.state_persistence.codec import (
    BlockwiseMomentEncoding,
    decode_moment,
)
from numpy.typing import NDArray

from kamerton_triton.configuration import LossIdentity, NumericDataType, OptimizerVariant
from kamerton_triton.runner._ordinary_artifacts import FORWARD_RESOURCE_BUDGET
from kamerton_triton.runner.reset.reset_neurons import execute_reset_neurons
from kamerton_triton.runner.training.ordinary_train_step import execute_ordinary_train_step
from kamerton_triton.tensorpack import read_tensor_pack
from tests.optimizer.reset.optimizer_reset_material_test_support import canonical_plan
from tests.optimizer.reset.optimizer_reset_physical_test_support import (
    MomentKind,
    reencode_touched_blocks,
)
from tests.optimizer.reset.optimizer_reset_test_support import canonical_model_configuration
from tests.random_number_generation.initialization_authority_test_support import (
    initialization_input,
)
from tests.random_number_generation.parameter_initialization_test_support import require_gpu_anchor
from tests.runner.ordinary.continuation.ordinary_continuation_test_support import advance_document
from tests.runner.ordinary.forward.ordinary_forward_test_support import request_document
from tests.runner.ordinary.train.ordinary_train_step_test_support import (
    complete_training_document,
    configuration_for,
)
from tests.runner.reset.reset_neurons_test_support import (
    Q8_SCALE_WIDTH,
    encoded,
    reset_document,
    reset_from_state,
)

pytestmark = pytest.mark.rocm

type _Document = dict[str, object]
type _Floats = NDArray[np.float32]

_PARAMETER_SEED: Final = 123  # contract: the fixture initialization record's parameter seed.
# Two neurons in different blocks; each down column crosses all 16 q8 blocks of its matrix.
_SELECTION: Final = (
    b'{"selected_coordinates":[{"block_number":"0","intermediate_index":"1"},'
    b'{"block_number":"1","intermediate_index":"63"}]}'
)
_COORDINATES: Final = ((0, 1), (1, 63))
_ROLES: Final = ("up_projection", "gate_projection", "down_projection")
_SLICE_KEYS: Final = {
    "up_projection": "up_projection_row",
    "gate_projection": "gate_projection_row",
    "down_projection": "down_projection_column",
}
_ARTIFACTS: Final = [
    "neuron_reset_event.json",
    "next_neuron_reset_ledger.json",
    "next_optimizer_state.json",
    "next_optimizer_state_tensorpack.tpk",
    "next_parameters.tpk",
    "report.json",
]


@pytest.mark.parametrize(
    "dtype", (NumericDataType.FP32, NumericDataType.BF16), ids=("fp32", "bf16")
)
@pytest.mark.parametrize("variant", tuple(OptimizerVariant), ids=("adamw32", "hybrid-q8"))
def should_preserve_later_update_count_when_first_reset_follows_real_device_training(
    tmp_path: Path, dtype: NumericDataType, variant: OptimizerVariant
) -> None:
    # Given: a real device training update at q8 scale, with its published later-state report.
    require_gpu_anchor()
    single = complete_training_document(
        tmp_path,
        request_document(
            tmp_path, loss=LossIdentity.MEAN_SQUARED_ERROR, dtype=dtype, width=Q8_SCALE_WIDTH
        ),
        variant,
    )
    trained = execute_ordinary_train_step(
        encoded(single), tmp_path, tmp_path / "outputs/report.json"
    )
    assert trained.status == "success", trained.error
    document = reset_from_state(tmp_path, advance_document(tmp_path, single, trained, "later"))
    state_reference = next(
        item for item in document["inputs"] if item["name"] == "optimizer_state_tensorpack"
    )
    before = read_tensor_pack(
        (tmp_path / state_reference["path"]).read_bytes(),
        state_reference["sha256"],
        FORWARD_RESOURCE_BUDGET,
    )
    # When: the ordinary reset adopts all four actual later artifacts and runs existing kernels.
    reset = execute_reset_neurons(encoded(document), tmp_path, tmp_path / "reset/report.json")
    # Then: reset preserves count and every unselected cohort's exact products.
    assert reset.status == "success", reset.error
    outputs = {item.name: item for item in reset.outputs}
    assert len(outputs) == 5
    reference = outputs["next_optimizer_state_tensorpack"]
    after = read_tensor_pack(
        (tmp_path / reference.path).read_bytes(), reference.sha256, FORWARD_RESOURCE_BUDGET
    )
    assert (
        before.find("optimizer_state.update_count").payload
        == after.find("optimizer_state.update_count").payload
        == struct.pack("<Q", 1)
    )
    event = json.loads((tmp_path / outputs["neuron_reset_event"].path).read_bytes())
    selected = {int(item["update_cohort_ordinal"]) for item in event["selected_slices"]}
    assert selected
    for name in ("optimizer_state.first_beta_product", "optimizer_state.second_beta_product"):
        previous = tuple(struct.iter_unpack("<I", before.find(name).payload))
        current = tuple(struct.iter_unpack("<I", after.find(name).payload))
        assert len(previous) == len(current)
        assert all(
            value == ((0x3F800000,) if ordinal in selected else previous[ordinal])
            for ordinal, value in enumerate(current)
        )
    descriptor = next(item for item in document["inputs"] if item["name"] == "optimizer_state")
    incoming = json.loads((tmp_path / descriptor["path"]).read_bytes())
    outgoing = json.loads((tmp_path / outputs["next_optimizer_state"].path).read_bytes())
    assert event["pre_parameter_generation_id"] == incoming["parameter_generation_id"]
    assert event["post_parameter_generation_id"] == outgoing["parameter_generation_id"]
    assert incoming["parameter_generation_id"] != outgoing["parameter_generation_id"]


@dataclass(frozen=True, slots=True)
class _Answer:
    """One variant's request, its inputs and the three answers to it."""

    variant: OptimizerVariant
    document: _Document
    inputs: dict[str, bytes]
    process: tuple[int, bytes, bytes]
    published: dict[str, bytes]
    native: dict[str, bytes]
    repeated: dict[str, bytes]


def _prepare(directory: Path, variant: OptimizerVariant, dtype: NumericDataType) -> _Document:
    directory.mkdir()
    document = reset_document(
        directory, variant=variant, selection=_SELECTION, dtype=dtype, width=Q8_SCALE_WIDTH
    )
    (directory / "request.json").write_bytes(encoded(document))
    return document


def _outputs(directory: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in sorted((directory / "outputs").iterdir())}


def _process(directory: Path) -> tuple[int, bytes, bytes]:
    completed = subprocess.run(
        (
            sys.executable,
            "-m",
            "kamerton_triton.runner",
            "reset-neurons",
            "--request",
            "request.json",
            "--report",
            "outputs/report.json",
        ),
        cwd=directory,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        capture_output=True,
        check=False,
    )
    # A failing child writes no outputs; its exit code and stderr say why.
    assert completed.returncode == 0, completed.stderr.decode(errors="replace")
    return completed.returncode, completed.stdout, completed.stderr


@pytest.fixture(
    scope="module",
    params=(
        pytest.param((OptimizerVariant.ADAMW32, NumericDataType.FP32), id="adamw32-fp32"),
        pytest.param(
            (OptimizerVariant.HYBRID_BLOCKWISE_ADAMW8BIT, NumericDataType.FP32), id="q8-fp32"
        ),
        pytest.param(
            (OptimizerVariant.HYBRID_BLOCKWISE_ADAMW8BIT, NumericDataType.BF16), id="q8-bf16"
        ),
    ),
)
def answer(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> _Answer:
    if not torch.cuda.is_available():
        pytest.skip("an executable Torch CUDA/ROCm device is required")
    variant, dtype = cast(tuple[OptimizerVariant, NumericDataType], request.param)
    root = tmp_path_factory.mktemp(f"reset-{variant.value}-{dtype.value}")
    document = _prepare(root / "process", variant, dtype)
    assert _prepare(root / "native", variant, dtype) == document
    assert _prepare(root / "repeated", variant, dtype) == document
    process = _process(root / "process")
    payload = (root / "native/request.json").read_bytes()
    execute_reset_neurons(payload, root / "native", root / "native/outputs/report.json")
    _process(root / "repeated")
    inputs = {
        item["name"]: (root / "process" / item["path"]).read_bytes()
        for item in cast(list[dict[str, str]], document["inputs"])
    }
    return _Answer(
        variant,
        document,
        inputs,
        process,
        _outputs(root / "process"),
        _outputs(root / "native"),
        _outputs(root / "repeated"),
    )


def _records(payload: bytes) -> dict[str, tuple[tuple[int, ...], bytes]]:
    pack = read_tensor_pack(payload, hashlib.sha256(payload).hexdigest(), FORWARD_RESOURCE_BUDGET)
    return {record.name: (record.shape, record.payload) for record in pack.records}


def _floats(record: tuple[tuple[int, ...], bytes]) -> _Floats:
    return np.frombuffer(record[1], dtype="<f4").reshape(record[0])


def _selected(role: str, index: int, shape: tuple[int, ...]) -> list[int]:
    rows, columns = shape
    if role == "down_projection":
        return [row * columns + index for row in range(rows)]
    return list(range(index * columns, (index + 1) * columns))


def _selected_by_matrix() -> dict[str, list[int]]:
    shape = (Q8_SCALE_WIDTH, Q8_SCALE_WIDTH)
    selected: dict[str, list[int]] = {}
    for block, index in _COORDINATES:
        for role in _ROLES:
            name = f"blocks.{block:08d}.{role}.weight"
            selected.setdefault(name, []).extend(_selected(role, index, shape))
    return selected


def _q8(
    records: dict[str, tuple[tuple[int, ...], bytes]], name: str, kind: MomentKind
) -> BlockwiseMomentEncoding:
    shape, codes = records[f"{name}.moment_code"]
    return BlockwiseMomentEncoding(
        kind=kind,
        moment_code=np.frombuffer(codes, dtype=np.uint8).reshape(shape),
        moment_scale=_floats(records[f"{name}.moment_scale"]),
    )


class WhenTheProcessResetsQ8ScaleMatricesOnTheGpu:
    def should_answer_silently_with_identical_process_native_and_repeated_bytes(
        self, answer: _Answer
    ) -> None:
        # Given: one initial-state reset at q8 scale answered three times on the device
        report = json.loads(answer.published["report.json"])

        # When: the answers are compared
        artifacts = sorted(answer.published)

        # Then: silent success, five artifacts plus the report, and no byte differs anywhere
        assert answer.process == (0, b"", b"")
        assert (report["status"], report["exit_code"]) == ("success", 0)
        assert artifacts == _ARTIFACTS
        assert answer.native == answer.published == answer.repeated

    def should_write_the_canonical_material_into_exactly_the_selected_slices(
        self, answer: _Answer
    ) -> None:
        # Given: the input parameters, the published parameters and the published event
        before = _records(answer.inputs["parameters"])
        after = _records(answer.published["next_parameters.tpk"])
        event = json.loads(answer.published["neuron_reset_event.json"])
        configuration = canonical_model_configuration(configuration_for(answer.document))

        # When: the canonical provider materializes each selected slice at its generation
        slices = {
            (int(cast(str, item["block_number"])), int(cast(str, item["intermediate_index"]))): item
            for item in cast(list[dict[str, object]], event["selected_slices"])
        }
        selected = _selected_by_matrix()

        # Then: selected slices equal the oracle material and its digests, all else is unchanged
        assert set(slices) == set(_COORDINATES) and set(after) == set(before)
        for (block, index), item in slices.items():
            material = materialize_neuron_reset_weights(
                configuration=configuration,
                initialization_input=initialization_input(_PARAMETER_SEED),
                slice_address=NeuronResetSliceAddress(
                    block_number=block,
                    intermediate_index=index,
                    neuron_reset_generation=cast(int, item["neuron_reset_generation"]),
                ),
            )
            for role in _ROLES:
                name = f"blocks.{block:08d}.{role}.weight"
                published = _floats(after[name]).reshape(-1)[_selected(role, index, after[name][0])]
                expected = np.asarray(getattr(material, _SLICE_KEYS[role]), dtype=np.float32)
                np.testing.assert_array_equal(published, expected.reshape(-1))
                digests = cast(dict[str, str], item["reset_slice_sha256"])
                assert digests[_SLICE_KEYS[role]] == reset_slice_sha256(name, published)
        for name, record in after.items():
            unchanged = np.ones(_floats(record).size, dtype=bool)
            unchanged[selected.get(name, [])] = False
            np.testing.assert_array_equal(
                _floats(record).reshape(-1)[unchanged], _floats(before[name]).reshape(-1)[unchanged]
            )

    def should_zero_only_the_selected_moments_and_reencode_only_their_q8_blocks(
        self, answer: _Answer
    ) -> None:
        # Given: the input and published state TensorPacks and the event's selected cohorts
        before = _records(answer.inputs["optimizer_state_tensorpack"])
        after = _records(answer.published["next_optimizer_state_tensorpack.tpk"])
        event = json.loads(answer.published["neuron_reset_event.json"])
        cohorts = [
            int(cast(str, item["update_cohort_ordinal"]))
            for item in cast(list[dict[str, object]], event["selected_slices"])
        ]

        # When: the canonical rule zeroes each selected moment and re-encodes intersecting blocks
        hybrid = answer.variant is OptimizerVariant.HYBRID_BLOCKWISE_ADAMW8BIT
        expected = dict(before)
        for name, selected in _selected_by_matrix().items():
            for moment, kind in (
                ("first_moment", "signed_first_moment"),
                ("second_moment", "unsigned_second_moment"),
            ):
                moment_name = f"{name}.{moment}"
                if hybrid:
                    prior = _q8(before, moment_name, cast(MomentKind, kind))
                    logical = np.array(decode_moment(prior), dtype=np.float32, copy=True)
                    logical.reshape(-1)[selected] = np.float32(0.0)
                    encoding = reencode_touched_blocks(prior, logical, selected)
                    code_name, scale_name = (
                        f"{moment_name}.moment_code",
                        f"{moment_name}.moment_scale",
                    )
                    expected[code_name] = (before[code_name][0], encoding.moment_code.tobytes())
                    expected[scale_name] = (
                        before[scale_name][0],
                        np.asarray(encoding.moment_scale, dtype="<f4").tobytes(),
                    )
                else:
                    values = np.array(_floats(before[moment_name]), copy=True)
                    values.reshape(-1)[selected] = np.float32(0.0)
                    expected[moment_name] = (before[moment_name][0], values.astype("<f4").tobytes())
        for product in ("first_beta_product", "second_beta_product"):
            name = f"optimizer_state.{product}"
            values = np.array(_floats(before[name]), copy=True)
            values[cohorts] = np.float32(1.0)
            expected[name] = (before[name][0], values.astype("<f4").tobytes())

        # Then: the published state is exactly that, with real q8 records for the hybrid variant
        assert after == expected
        q8_records = [name for name in after if name.endswith(".moment_code")]
        assert len(q8_records) == (12 if hybrid else 0)

    def should_advance_the_canonical_neuron_reset_ledger(self, answer: _Answer) -> None:
        # Given: the prior ledger of the request and the published event
        plan = canonical_plan(configuration_for(answer.document))
        prior = decode_neuron_reset_generation_ledger(plan, answer.inputs["neuron_reset_ledger"])
        event = json.loads(answer.published["neuron_reset_event.json"])

        # When: the canonical ledger advances by the selected coordinates
        expected = encode_neuron_reset_generation_ledger(
            plan, advance_neuron_reset_generation_ledger(plan, prior, _COORDINATES)
        )

        # Then: the published ledger equals it and the event binds both ledger identities
        published = answer.published["next_neuron_reset_ledger.json"]
        assert published == expected
        assert event["post_neuron_reset_generation_ledger_sha256"] == (
            hashlib.sha256(published).hexdigest()
        )
        assert event["pre_neuron_reset_generation_ledger_sha256"] == (
            hashlib.sha256(answer.inputs["neuron_reset_ledger"]).hexdigest()
        )
