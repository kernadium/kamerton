"""Given/When/Then physical-device tests for explicit diagnostic snapshot capture."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch
from kamerton_python_shared.diagnostics.raw import DiagnosticEvidenceDisposition

from kamerton_triton.diagnostics import inspect
from kamerton_triton.engine import initialize
from kamerton_triton.runner.diagnostic_snapshot import capture_diagnostic_inspection_request
from tests.random_number_generation.initialization_authority_test_support import (
    initialization_configuration,
    initialization_input,
)
from tests.random_number_generation.parameter_initialization_test_support import (
    admitted_configuration,
    require_gpu_anchor,
    torch_engine_device,
)

pytestmark = pytest.mark.rocm


class WhenAParameterGenerationIsInspectedOnGpu:
    def should_bulk_capture_once_when_device_snapshot_boundary_is_explicit(self) -> None:
        # Given: one authenticated physical-device parameter generation
        configuration = admitted_configuration(output_bias=False)
        parameters = initialize(
            initialization_configuration(configuration),
            torch_engine_device(require_gpu_anchor()),
            initialization_input=initialization_input(),
        )

        # When: the runner captures at the explicit inspection boundary with scalar reads forbidden
        with patch.object(
            torch.Tensor,
            "item",
            side_effect=AssertionError("diagnostics must not issue payload item() reads"),
        ):
            request = capture_diagnostic_inspection_request(configuration, parameters)
            report = inspect(request)

        # Then: parameter-derived cells are observed after one bulk snapshot, not training reads
        observed_weight_norms = tuple(
            metric
            for metric in report.metrics
            if metric.field.field_id.endswith(".weight_norm")
            and metric.disposition is DiagnosticEvidenceDisposition.OBSERVED
        )
        assert len(observed_weight_norms) == configuration.model_configuration.block_count + 1
        assert request.engine_snapshot.parameter_generation_id == parameters.parameter_generation_id
