"""The CPU and features IREE resolves for the CPU route's host target on this machine."""

import re
from pathlib import Path
from tempfile import TemporaryDirectory

from .._internal.iree_compiler_api import compiler_api
from .runtime_identity import _LLVM_CPU_COMPILER_ARGUMENTS

# The smallest module whose one executable carries the resolved llvm-cpu target attributes.
_PROBE_MODULE = """
func.func @host_cpu_probe(%value: tensor<4xf32>) -> tensor<4xf32> {
  %sum = arith.addf %value, %value : tensor<4xf32>
  return %sum : tensor<4xf32>
}
"""
# The executable target's printed attribute dictionary: cpu = "...", cpu_features = "...".
_TARGET_ATTRIBUTES = re.compile(r'\bcpu = "([^"]*)", cpu_features = "([^"]*)"')


def resolved_host_cpu_target() -> dict[str, str]:
    """Compile the probe for the route's host target and read the CPU IREE resolved for it.

    runtime_query: the host CPU detection inside IREE's own compiler on the executing machine,
    read from the executable configuration IREE dumps for that same compile; never a table of
    CPU names, a compiler flag or a host CPU label.
    """
    with TemporaryDirectory(prefix="iree-host-cpu-target-") as directory:
        compiler_api().compile_str(
            _PROBE_MODULE,
            extra_args=[
                *_LLVM_CPU_COMPILER_ARGUMENTS,
                f"--iree-hal-dump-executable-configurations-to={directory}",
            ],
        )
        observed = {
            match
            for path in sorted(Path(directory).rglob("*.mlir"))
            for match in _TARGET_ATTRIBUTES.findall(path.read_text(encoding="utf-8"))
        }
    if len(observed) != 1:
        raise RuntimeError("IREE did not resolve exactly one host CPU target for the probe")
    cpu, features = observed.pop()
    if not cpu or cpu == "host":
        raise RuntimeError("IREE did not resolve the host CPU name for the probe")
    return {
        "cpu": cpu,
        "cpu_features": features,
        "provenance_class": "runtime_query",
        "source": "iree-hal-dump-executable-configurations of an llvm-cpu target-cpu=host compile",
    }
