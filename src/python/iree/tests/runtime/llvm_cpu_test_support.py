"""Load owned StableHLO modules in a fresh runtime context, for module-level controls.

The pinned LLVM-CPU control target never stands for an engine route. A route's own compiler
arguments and HAL driver load a module as that route runs it.
"""

from collections.abc import Sequence
from importlib.metadata import version

from kamerton_iree._internal.iree_compiler_api import compiler_api
from kamerton_iree._internal.iree_runtime_api import kernel_runtime_api
from kamerton_iree.kernels.native_ports import NativeBoundModule

# A generic target CPU without microkernels keeps the emitted controls independent of the
# host's instruction-set extensions.
_LLVM_CPU_COMPILER_ARGUMENTS = (
    "--iree-input-type=stablehlo",
    "--iree-hal-target-backends=llvm-cpu",
    "--iree-llvmcpu-target-cpu=generic",
    "--iree-llvmcpu-enable-ukernels=none",
)


def load_module(
    source: str, compiler_arguments: Sequence[str], driver_name: str
) -> NativeBoundModule:
    """Compile with the pinned SDK and bind the module on the first device of one HAL driver."""
    assert version("iree-base-compiler") == version("iree-base-runtime") == "3.14.0"
    compiled = compiler_api().compile_str(source, extra_args=list(compiler_arguments))
    runtime = kernel_runtime_api()
    driver = runtime.get_driver(driver_name)
    device = driver.create_device(driver.query_available_devices()[0]["device_id"])
    context = runtime.SystemContext(config=runtime.Config(device=device))
    context.add_vm_module(runtime.VmModule.copy_buffer(context.instance, compiled))
    return context.modules.module


def load_llvm_cpu_module(source: str) -> NativeBoundModule:
    """Compile for the pinned generic LLVM-CPU control target and bind it on local-task."""
    return load_module(source, _LLVM_CPU_COMPILER_ARGUMENTS, "local-task")
