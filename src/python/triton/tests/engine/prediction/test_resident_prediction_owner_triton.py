"""Physical resident-owner correctness, separate from any ordinary sequence or timing API."""

import json
from hashlib import sha256
from pathlib import Path

import pytest
import torch

from kamerton_triton._internal import tile_choices, torch_backend
from kamerton_triton.configuration import NumericDataType
from kamerton_triton.data_type import ElementDataType, TensorView
from kamerton_triton.engine import initialize, predict
from kamerton_triton.engine.prediction._prediction_owner import ResidentPredictionOwner
from kamerton_triton.kernels.dense._strided_product import (
    StridedOperand,
    StridedProduct,
    launch_strided_product,
)
from kamerton_triton.kernels.matrix import _matrix_multiplication_support as matrix_support
from kamerton_triton.runner._registered_routes import REGISTERED_EXECUTION_ROUTES
from kamerton_triton.runner.capabilities._resident_forward_sequence import (
    resident_forward_sequence_rows,
)
from tests.engine.graph.graph_forward_test_support import admitted_graph_configuration
from tests.engine.graph.graph_tolerance_test_support import graph_output_check
from tests.engine.prediction.test_prediction_operator_contract import forbid_backward_caches
from tests.random_number_generation.initialization_authority_test_support import (
    initialization_configuration,
    initialization_input,
)
from tests.random_number_generation.parameter_initialization_test_support import (
    require_gpu_anchor,
    torch_engine_device,
)

pytestmark = pytest.mark.rocm


def _distinct_inputs(device: torch.device) -> tuple[TensorView, ...]:
    literals = (
        ((0.25, -0.5, 0.75), (0.125, 0.5, -0.25)),
        ((-0.25, 0.5, 0.125), (0.75, -0.5, 0.25)),
        ((0.5, 0.25, -0.75), (0.125, -0.25, 0.5)),
        ((-0.5, -0.25, 0.75), (0.125, 0.25, -0.5)),
    )
    return tuple(
        torch_backend.admit_contiguous_tensor(
            torch.tensor(values, dtype=torch.float32, device=device)
        )
        for values in literals
    )


def should_advertise_resident_support_when_every_registered_route_executes_its_owner() -> None:
    # Given: the actual physical device and the complete existing ordinary-route roster.
    anchor = require_gpu_anchor()
    # When: capability discovery executes each route's distinct-input library-owner probe.
    rows = resident_forward_sequence_rows(anchor)
    # Then: no static source flag or engine-name list supplies affirmative support.
    assert len(rows) == len(REGISTERED_EXECUTION_ROUTES)
    assert all(row["status"] == "implemented" for row in rows)


def should_keep_capability_probes_on_default_tile_when_store_is_cold_or_populated(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Given: a physical GPU with KAMERTON_TRITON_TILE_TUNING=1 and a cold tuning store
    anchor = require_gpu_anchor()
    device = torch_backend.logical_tensor(anchor).device
    store_dir = tmp_path / "store"
    monkeypatch.setenv(tile_choices.TUNING_STORE_SETTING, str(store_dir))
    monkeypatch.setenv(tile_choices.TUNING_SETTING, "1")
    monkeypatch.setenv(tile_choices.EVIDENCE_PATH_SETTING, str(tmp_path / "probe-evidence.json"))
    tile_choices._STORES.clear()
    tile_choices.reset_observed_launch_choices()
    dense_triton = matrix_support.load_kernel_module()
    left = torch_backend.admit_contiguous_tensor(
        torch.full((1, 32), 0.25, dtype=torch.bfloat16, device=device)
    )
    right = torch_backend.admit_contiguous_tensor(
        torch.full((768, 32), 0.25, dtype=torch.bfloat16, device=device)
    )
    product = StridedProduct(
        left=StridedOperand(left, 32, 1),
        right=StridedOperand(right, 32, 1),
        bias=None,
        result=torch.empty((1, 768), dtype=torch.bfloat16, device=device),
        result_dtype=ElementDataType.BF16,
        nonfinite_flag=torch.zeros((1,), dtype=torch.int32, device=device),
        extents=(1, 768, 32),
    )

    # When: capability probes run on the cold store, a real product autotunes all 13 candidates,
    # a non-default tile is seeded for the probe's own launch keys, and probes run again
    cold_rows = resident_forward_sequence_rows(anchor)
    cold_observed = tile_choices.observed_launch_choices()
    cold_store_exists = store_dir.exists()
    tuned = launch_strided_product(dense_triton, product)
    store_file = store_dir / tuned.store_path
    non_default_tile = next(
        tile for tile in dense_triton.TILE_CANDIDATES if tile != dense_triton.DEFAULT_TILE
    )
    document = json.loads(store_file.read_bytes())
    for probe_key in cold_observed:
        document["choices"][probe_key] = non_default_tile
    store_file.write_bytes(tile_choices._canonical(document))
    before_sha = sha256(store_file.read_bytes()).hexdigest()
    tile_choices._STORES.clear()
    tile_choices.reset_observed_launch_choices()
    populated_rows = resident_forward_sequence_rows(anchor)
    populated_observed = tile_choices.observed_launch_choices()

    # Then: cold probes write nothing, bounded autotune saves one of the 13 candidates,
    # and populated-store probes stay on DEFAULT_TILE with choice_source=="default"
    assert len(dense_triton.TILE_CANDIDATES) == 13
    assert len(cold_rows) == len(REGISTERED_EXECUTION_ROUTES)
    assert all(row["status"] == "implemented" for row in cold_rows)
    assert cold_store_exists is False
    assert cold_observed
    assert tuned.choice_source == "tuned"
    assert tuned.tile in dense_triton.TILE_CANDIDATES
    assert len(populated_rows) == len(REGISTERED_EXECUTION_ROUTES)
    assert all(row["status"] == "implemented" for row in populated_rows)
    assert set(populated_observed) == set(cold_observed)
    assert all(row["choice_source"] == "default" for row in populated_observed.values())
    assert all(row["tile"] == dense_triton.DEFAULT_TILE for row in populated_observed.values())
    assert sha256(store_file.read_bytes()).hexdigest() == before_sha


@pytest.mark.parametrize(
    "dtype",
    (
        pytest.param(NumericDataType.FP32, id="fp32-resident"),
        pytest.param(NumericDataType.BF16, id="bf16-resident"),
    ),
)
@pytest.mark.parametrize(
    "output_bias",
    (pytest.param(False, id="biasless"), pytest.param(True, id="biased")),
)
class WhenResidentPredictionExecutesOnGpu:
    def should_match_existing_math_and_cold_prediction_on_every_complete_cycle(
        self, monkeypatch: pytest.MonkeyPatch, dtype: NumericDataType, output_bias: bool
    ) -> None:
        # Given: actual initialized weights, four literal batches and forbidden backward caches.
        anchor = require_gpu_anchor()
        configuration = admitted_graph_configuration(
            compute_dtype=dtype, output_bias=output_bias, loss_identity=None
        )
        parameters = initialize(
            initialization_configuration(configuration),
            torch_engine_device(anchor),
            initialization_input=initialization_input(),
        )
        forbid_backward_caches(monkeypatch)
        owner = ResidentPredictionOwner(configuration, parameters)
        inputs = _distinct_inputs(torch_backend.logical_tensor(anchor).device)
        storage = tuple(view.descriptor.storage_identity for view in owner._compute.views)
        checks = tuple(
            graph_output_check(
                dtype, configuration, parameters, torch_backend.logical_tensor(source)
            )
            for source in inputs
        )

        # When: two complete cycles execute on the same immutable compute-weight owner.
        for ordinal in range(8):
            source = inputs[ordinal % len(inputs)]
            result = owner.predict(source, batch_identity=f"resident-{ordinal}")
            cold = predict(
                configuration, parameters, source, target=None, batch_identity=f"cold-{ordinal}"
            )

            # Then: physical results match independent math (BF16 under TOL-001) and the
            # existing no-retain path.
            actual = torch_backend.logical_tensor(result.output)
            assert torch.equal(actual, torch_backend.logical_tensor(cold.output))
            checks[ordinal % len(inputs)](actual)
            assert result.loss is None
            assert owner.completed_forward_count == ordinal + 1
            assert (
                tuple(view.descriptor.storage_identity for view in owner._compute.views) == storage
            )
