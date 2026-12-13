"""One ordinary-startup known-byte capacity preflight, not a per-forward/step observer."""

from kamerton_python_shared.data_type.storage import parameter_plan_extent

from kamerton_triton import engine
from kamerton_triton.configuration import AdmittedConfiguration, NumericDataType
from kamerton_triton.engine import EngineDevice
from kamerton_triton.optimizer.inventory import known_state_materialization_extent


def require_materialization_capacity(
    configuration: AdmittedConfiguration, device: EngineDevice, *, initialization: bool
) -> None:
    """Account known host and device copies separately; unified storage has one domain."""
    host_limit = engine.query_host_limit()
    information = engine.device_capacity(device)
    if host_limit is None and information is None:
        return
    model = configuration.model_configuration
    _count, primary = parameter_plan_extent(model)
    optimizer = configuration.optimizer_configuration
    moments, metadata = (
        known_state_materialization_extent(model, optimizer.optimizer_variant)
        if optimizer is not None
        else (0, 0)
    )
    if initialization:
        # Parameter capture bytes and three simultaneous host moment captures
        # coexist with device masters/moments during the final lineage dump.
        host = primary + 3 * moments + metadata
        device_bytes = primary + moments
        first_host = engine.known_host_parameter_bytes(model, device.anchor)
        first_device = primary
    else:
        # Current/next masters and moments, FP32 gradients and separate BF16
        # compute storage. Input/final-artifact byte owners also coexist.
        compute = (
            primary // 2
            if configuration.execution_configuration.compute_data_type is NumericDataType.BF16
            else 0
        )
        device_bytes = 3 * primary + 2 * moments + compute
        host = 2 * primary + 3 * moments + metadata
        first_host, first_device = 0, 0
    if information is not None:
        device_limit, integrated = information
        if integrated:
            host += device_bytes
            first_host += first_device
        else:
            engine.require_known_capacity(
                max(device_bytes, first_device), device_limit, "ordinary device state"
            )
    engine.require_known_capacity(max(host, first_host), host_limit, "ordinary host state")
