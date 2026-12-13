"""A framework comparison has timings, but no engine rank or head-to-head score."""

from typing import NamedTuple

from ..jsonio import BenchmarkError, JsonObject

PYTORCH_ENGINE_ID = "python_pytorch"
PINNED_TORCH_VERSION = "2.15.0+rocm10.2.0"
UNRANKED_STATUS = "unranked_comparison"


class PyTorchDeviceIdentity(NamedTuple):
    runtime_device: str
    scheme: str
    runtime_api: str


def pytorch_device_identity(execution: JsonObject) -> PyTorchDeviceIdentity:
    """The only admitted device, scheme and native evidence source for this comparator."""
    if (execution.get("engine_id"), execution.get("backend_id"), execution.get("provider_id")) == (
        PYTORCH_ENGINE_ID,
        "pytorch",
        "torch",
    ):
        selected = (execution.get("target_id"), execution.get("device_id"))
        if selected == ("cpu", "cpu"):
            return PyTorchDeviceIdentity(
                "cpu", "torch_cpu_capability", "torch.backends.cpu.get_cpu_capability"
            )
        if selected == ("rocm", "gpu0"):
            return PyTorchDeviceIdentity(
                "cuda:0", "torch_gcn_arch_name", "torch.cuda.get_device_properties.gcnArchName"
            )
    raise BenchmarkError("BENCH_ROUTE_IDENTITY", "target differs from the unranked PyTorch device")


def is_comparison_report(report: JsonObject) -> bool:
    """Check the execution and its independent route evidence, not the output folder's name."""
    execution = report.get("requested_execution")
    identity = report.get("route_identity")
    return (isinstance(execution, dict) and execution.get("engine_id") == PYTORCH_ENGINE_ID) or (
        isinstance(identity, dict)
        and (
            identity.get("engine_id") == PYTORCH_ENGINE_ID
            or identity.get("result_class") == UNRANKED_STATUS
        )
    )
