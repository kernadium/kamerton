"""One ordinary JAX forward/reverse, captured without expected/reference execution."""

import hashlib
from io import BytesIO

from kamerton_canonical.tensorpack import encode_tensor_records
from kamerton_python_shared.selftest.graph_stores import project_selftest_forward

from kamerton_jax import engine
from kamerton_jax._internal import ordinary_runtime
from kamerton_jax.engine._configuration import require_graph_workload
from kamerton_jax.engine.cache.cache_persistence import capture_cache_records
from kamerton_jax.engine.differentiation.autodiff_configuration import (
    backward_with_jax_grad,
    require_jax_grad_configuration,
)

from .._ordinary_admission import ORDINARY_BUDGET
from .._ordinary_graph import backward_payloads, bind_record, tensor_records
from .selftest_graph_inputs import PreparedGraphSelftest


def capture_graph_selftest(prepared: PreparedGraphSelftest) -> dict[str, bytes]:
    """Device creation remains physical-only; no CPU fallback or foreign producing code."""
    configuration, inputs = prepared.configuration, prepared.inputs
    workload = require_graph_workload(configuration, loss_required=True)
    if inputs.target is None or workload.loss_identity is None:
        raise ValueError("selftest graph composition needs its authenticated selected-loss target")
    require_jax_grad_configuration(configuration)
    anchor = ordinary_runtime.create_device_anchor()
    registry = engine.load_state(
        configuration,
        BytesIO(inputs.parameters),
        inputs.parameter_artifact,
        anchor,
        resource_budget=ORDINARY_BUDGET,
    ).parameters
    produced = engine.forward(
        configuration,
        registry,
        bind_record(anchor, inputs.input_tensor),
        batch_identity=prepared.batch_identity,
    )
    cache = capture_cache_records(configuration, registry, produced.activation_cache)
    forward = project_selftest_forward(cache, workload.loss_identity)
    reverse = backward_with_jax_grad(
        configuration, registry, produced, bind_record(anchor, inputs.target)
    )
    captured = backward_payloads(
        configuration, reverse, registry.parameter_generation_id, prepared.batch_identity
    )
    reverse_records = tuple(
        record
        for role in ("backward_output", "gradient_snapshot")
        for record in tensor_records(captured[role], hashlib.sha256(captured[role]).hexdigest())
    )
    return {
        "forward": encode_tensor_records(forward, ORDINARY_BUDGET),
        "backward": encode_tensor_records(reverse_records, ORDINARY_BUDGET),
    }
