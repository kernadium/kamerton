"""Bounded physical owner lifecycle, not calibrated accuracy or route qualification."""

from dataclasses import replace

import numpy as np
import pytest
from kamerton_canonical.configuration import WorkloadConfiguration

from engine.graph_test_support import (
    graph_configuration,
    graph_input,
    independently_rounded_bfloat16_input,
    initialize_graph_for_test,
    require_rocm_anchor,
)
from kamerton_jax._internal import jax_backend
from kamerton_jax.data_type import ElementDataType
from kamerton_jax.engine import ResidentPredictionOwner, forward


@pytest.mark.rocm
def test_should_keep_loaded_resources_when_physical_owner_finishes_three_forwards() -> None:
    # Given: the existing asymmetric fixture and explicit BF16 precision identity.
    anchor = require_rocm_anchor()
    assert jax_backend.device_identity(anchor) == ("kDLROCM", 0)
    configuration = replace(
        graph_configuration(compute_dtype="bf16"),
        workload_configuration=WorkloadConfiguration(batch_size=2, loss_identity=None),
    )
    parameters = initialize_graph_for_test(configuration, anchor)
    inputs = (
        graph_input(anchor),
        jax_backend.admit_host_array_on_device(
            np.array(((-0.1, 0.7, 0.3), (0.9, -0.2, -0.6)), dtype=np.float32), anchor
        ),
    )
    rounded_inputs = tuple(
        independently_rounded_bfloat16_input(np.asarray(jax_backend.copy_to_host(batch)))
        for batch in inputs
    )
    assert not np.array_equal(
        np.asarray(jax_backend.copy_to_host(inputs[1])).view(np.uint32),
        rounded_inputs[1].view(np.uint32),
    )
    expected = tuple(
        np.asarray(
            jax_backend.copy_to_host(
                forward(
                    configuration,
                    parameters,
                    jax_backend.admit_host_array_on_device(batch, anchor),
                    batch_identity=f"owner-ordinary-{ordinal}",
                ).output
            )
        ).view(np.uint16)
        for ordinal, batch in enumerate(rounded_inputs)
    )
    assert not np.array_equal(expected[0], expected[1])
    with ResidentPredictionOwner(configuration, parameters) as owner:
        compute, program = tuple(owner._arrays), owner._prediction
        device = next(iter(jax_backend.logical_array(anchor).devices()))
        assert all(
            str(array.dtype) == "bfloat16" and array.devices() == {device} for array in compute
        )

        # When: K2 inputs cycle through N3 actual completed calls of one loaded owner.
        retained = []  # Caller-held tiny outputs prevent allocator reuse confusing alias checks.
        for ordinal in range(3):
            output = owner.predict(inputs[ordinal % 2])
            retained.append(output)
            assert owner.completed_forward_count == ordinal + 1
            assert output.descriptor.element_dtype is ElementDataType.BF16
            assert jax_backend.device_identity(output) == ("kDLROCM", 0)
            observed = np.asarray(jax_backend.copy_to_host(output))
            assert np.isfinite(observed).all()
            np.testing.assert_array_equal(observed.view(np.uint16), expected[ordinal % 2])
            assert owner._prediction is program
            assert all(
                actual is before for actual, before in zip(owner._arrays, compute, strict=True)
            )

        # Then: physical compute/program identities persist, but every live output is fresh.
        assert len({output.descriptor.storage_identity for output in retained}) == 3
        print(
            {
                "scope": "physical_owner_lifecycle_not_qualification",
                "completed": 3,
                "device": str(device),
            }
        )
