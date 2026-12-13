"""The complete eager comparison routes, shared by command admission and discovery."""

from kamerton_canonical.runner.protocol.request_records import RequestedExecution

_TARGETS = ("cpu", "rocm")
_PRECISIONS = ("bf16", "fp32")


def route(target: str, mode: str) -> RequestedExecution:
    if target not in _TARGETS or mode not in _PRECISIONS:
        raise ValueError("PyTorch supports cpu/rocm and fp32/bf16 only")
    return RequestedExecution(
        engine_id="python_pytorch",
        backend_id="pytorch",
        provider_id="torch",
        configuration_id=f"pytorch_{target}_{mode}",
        target_id=target,
        device_id="cpu" if target == "cpu" else "gpu0",
        master_dtype="fp32",
        compute_dtype=mode,
        accumulation_dtype="fp32",
        storage_dtype=mode,
        materialization_permission="forbid",
    )


EAGER_ROUTES = tuple(route(target, mode) for target in _TARGETS for mode in _PRECISIONS)
