"""Executed resident forward-sequence rows (PROTOCOL-001), never support inferred from a name.

Each route on the process's admitted route runs the two-input, three-call cycle through the
ordinary loaded prediction owner. A route this process did not admit cannot execute here: one
process serves one route, so that route's row is not_started in this process. Any failure of an
executed route propagates; it is never turned into not_started.
"""

import hashlib
from dataclasses import asdict, replace
from functools import partial

import numpy as np
from kamerton_canonical.configuration import ExecutionConfiguration, decode_initialization_input
from kamerton_canonical.runner.protocol.request_records import RequestedExecution
from kamerton_python_shared.route_selection import RouteIdentity
from kamerton_python_shared.training.residency import observe_selected_forward_routes

from ... import engine
from ..._internal import jax_backend
from ...configuration import ConfigurationRecord, ModelConfiguration, WorkloadConfiguration
from ...data_type import TensorView
from .prepared_capability_roster import PREPARED_EXECUTION_ROUTES

# Specified: the ordinary canonical seed-input bytes, decoded as initialization decodes them.
_PROBE_SEED = b'{"parameter_seed":"0x0000000000000123"}'
# Derived probe inputs: two distinct one-example rows, exact in BF16, so both precisions
# execute the same values. Support observation only, not workload or accuracy evidence.
_PROBE_INPUTS = ((0.25, -0.5), (-0.75, 0.125))


def resident_forward_sequence_rows(
    anchor: TensorView, admitted_route: RouteIdentity
) -> list[dict[str, object]]:
    """One row per prepared route, in route-digest order; execute the admitted route's rows."""
    return observe_selected_forward_routes(
        PREPARED_EXECUTION_ROUTES, admitted_route, partial(_observe_route, anchor)
    )


def _observe_route(anchor: TensorView, execution: RequestedExecution) -> None:
    """Use the ordinary initializer and loaded owner, never surrogate math."""
    configuration = ConfigurationRecord(
        contract_id="kamerton:configuration:1.0",
        model_configuration=ModelConfiguration(
            input_width=2,
            model_width=2,
            intermediate_width=3,
            block_count=1,
            output_width=1,
            output_bias=False,
            rms_epsilon=0.25,
        ),
        workload_configuration=WorkloadConfiguration(batch_size=1, loss_identity=None),
        optimizer_configuration=None,
        execution_configuration=ExecutionConfiguration(**asdict(execution)),
    )
    initialization = decode_initialization_input(
        _PROBE_SEED,
        expected_byte_count=len(_PROBE_SEED),
        expected_sha256=hashlib.sha256(_PROBE_SEED).hexdigest(),
    )
    parameters = engine.initialize(
        replace(configuration, workload_configuration=None),
        anchor,
        initialization_input=initialization,
    )
    inputs = tuple(
        jax_backend.admit_host_array_on_device(np.array((values,), dtype=np.float32), anchor)
        for values in _PROBE_INPUTS
    )
    engine.resident_forward_sequence_supported(configuration, parameters, inputs)
