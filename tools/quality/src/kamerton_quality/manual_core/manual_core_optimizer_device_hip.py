"""HIP-language rules for the native HIP optimizer-device consumer approved by ARCH-001.

ARCH-001 lets the cpp_hip device program include exactly ``hip/hip_runtime.h`` and states that
this header "grants no permission to call hipMalloc, hipMemcpy, stream/event APIs, launch wrappers
or other runtime functions; those remain adapter-owned". Its program rule admits only fixed HIP
device entry points, ``__global__``/``__device__`` declarations and compiler-provided device
primitives. These rules apply only to roles whose authenticated compiler allowlist names a
``hip/`` header, so every other C++ role keeps the existing scan unchanged.
"""

from __future__ import annotations

import re

from ._manual_core_scopes import OptimizerDeviceRole
from .manual_core_optimizer_device import OptimizerDeviceSourceFinding

_HIP_HEADER_PREFIX = "hip/"
_ENGINE_SOURCE_ROOT = ("src", "cpp")
# The host view of the ROCm 10.2.0 hip/hip_runtime.h declares only host-callable
# hip[A-Z]* functions and no device-only ones, so the prefix is the runtime surface. Its twelve
# hip{Thread,Block}Idx/hip{Block,Grid}Dim coordinate macros alias the threadIdx/blockIdx/blockDim/
# gridDim device primitives. The other names are that header's host runtime and launch entry points
# outside the prefix; ``<<<`` is the language form of a runtime kernel launch.
_HIP_RUNTIME_REFERENCE = re.compile(
    r"\b(?!hip(?:ThreadIdx|BlockIdx|BlockDim|GridDim)_[xyz]\b)hip[A-Z]\w*"
    r"|\b(?:hip_init|__hipPushCallConfiguration|__hipPopCallConfiguration|__hipGetPCH|"
    r"make_hip[A-Z]\w*|amd_dbgapi_\w+)\b"
    r"|<<<",
    flags=re.ASCII,
)
_TOKEN_PASTING = re.compile(r"##")
_KERNEL_DECLARATION = re.compile(r"\b__global__\b[^;{}]*", flags=re.ASCII)
_PROGRAM_REFERENCE = re.compile(r"\bdevice_program\s*::\s*([A-Za-z_]\w*)", flags=re.ASCII)
_PROGRAM_QUALIFIER = re.compile(r"\bdevice_program\s*::\s*\Z", flags=re.ASCII)
# Derived look-behind: the 16-character "device_program::" lexeme plus 48 characters of layout
# whitespace; a wider gap cannot be the qualifier of the kernel name that follows it.
_QUALIFIER_WINDOW = 64
_INSTANTIATION_FOLLOW = frozenset(("", "(", ")", ",", "{", ";", ">"))
# rocBLAS/hipBLAS are the native backend's permitted tuned-GEMM provider, not optimizer policy.
HIP_ADAPTER_POLICY_REFERENCE = re.compile(
    r"\b(?:AdamW|OptimizerConfiguration|OptimizerState|OptimizerVariant|"
    r"hybrid_blockwise_adamw8bit|optax|q8_eligible)\b",
    flags=re.IGNORECASE,
)


def is_hip_role(role: OptimizerDeviceRole) -> bool:
    """Return whether the authenticated device compiler allowlist names a HIP header."""

    return any(
        namespace.startswith(_HIP_HEADER_PREFIX)
        for namespace in role.device_permitted_compiler_namespaces
    )


def _blank(match: re.Match[str]) -> str:
    return "".join("\n" if value == "\n" else " " for value in match.group())


def without_own_engine_namespace(role: OptimizerDeviceRole, code: str) -> str:
    """Blank a C++ role's own ``kamerton::<engine>`` qualifier, which names no vendor runtime.

    The HIP consumer's engine namespace is ``kamerton::hip``; for every other C++ role the
    blanked qualifier contains no forbidden runtime token, so its host findings are unchanged.
    """

    selectors = (role.host_optimizer_selector, role.device_program_selector, role.adapter_selector)
    paths = tuple(path for selector in selectors for path in (*selector.files, *selector.roots))
    root_length = len(_ENGINE_SOURCE_ROOT)
    engines = {path.parts[root_length] for path in paths if len(path.parts) > root_length}
    if len(engines) != 1 or any(
        path.parts[:root_length] != _ENGINE_SOURCE_ROOT or len(path.parts) <= root_length
        for path in paths
    ):
        return code
    engine = re.escape(engines.pop())
    return re.sub(rf"\bkamerton\s*::\s*{engine}\b", _blank, code, flags=re.ASCII)


def _subject(relative: str, code: str, offset: int) -> str:
    line_number = code.count("\n", 0, offset) + 1
    return f"{relative}:{line_number}"


def hip_program_findings(relative: str, code: str) -> tuple[OptimizerDeviceSourceFinding, ...]:
    """Reject adapter-owned HIP runtime use and identifiers the lexical scan cannot resolve."""

    runtime = tuple(
        OptimizerDeviceSourceFinding(
            "MCORE_OPTIMIZER_DEVICE_PROGRAM_CYCLE",
            _subject(relative, code, match.start()),
            "optimizer device program uses HIP runtime owned by its backend adapter",
        )
        for match in _HIP_RUNTIME_REFERENCE.finditer(code)
    )
    pasted = tuple(
        OptimizerDeviceSourceFinding(
            "MCORE_OPTIMIZER_DEVICE_SCOPE",
            _subject(relative, code, match.start()),
            "optimizer device program pastes tokens the lexical scan cannot resolve",
        )
        for match in _TOKEN_PASTING.finditer(code)
    )
    return (*runtime, *pasted)


def _declared(symbol: str, code: str, kernels: tuple[re.Match[str], ...]) -> bool:
    functor = re.compile(rf"\b(?:class|struct)\s+{re.escape(symbol)}\b")
    kernel_name = re.compile(rf"\b{re.escape(symbol)}\s*\(")
    return functor.search(code) is not None or any(
        kernel_name.search(kernel.group()) for kernel in kernels
    )


def hip_entry_findings(
    relative: str, code: str, bindings: tuple[str, ...]
) -> tuple[OptimizerDeviceSourceFinding, ...]:
    """Require every registered program unit and register every HIP kernel entry point.

    A registered unit is a closed functor type, as for the Kokkos consumer, or a ``__global__``
    kernel. Kernels are the launchable entry points, so each one must itself be registered.
    """

    symbols = tuple(binding.rsplit("::", 1)[-1] for binding in bindings)
    kernels = tuple(_KERNEL_DECLARATION.finditer(code))
    absent = tuple(
        OptimizerDeviceSourceFinding(
            "MCORE_OPTIMIZER_DEVICE_SCOPE",
            relative,
            f"registered optimizer device symbol {binding} is absent",
        )
        for binding, symbol in zip(bindings, symbols, strict=True)
        if not _declared(symbol, code, kernels)
    )
    unregistered = tuple(
        OptimizerDeviceSourceFinding(
            "MCORE_OPTIMIZER_DEVICE_SCOPE",
            _subject(relative, code, kernel.start()),
            "optimizer device kernel is not an exact static registry binding",
        )
        for kernel in kernels
        if not any(re.search(rf"\b{re.escape(symbol)}\s*\(", kernel.group()) for symbol in symbols)
    )
    return (*absent, *unregistered)


def _template_arguments(code: str, start: int) -> tuple[str, ...] | None:
    """Return the explicit template arguments opening after ``start``, or None if there are none.

    ``<<`` (shift) and ``<<<`` (launch) never open an argument list. A list that reaches ``;``,
    ``{`` or ``}`` before closing, or whose closing ``>`` is not followed by a launch, call,
    argument separator, brace initializer, scope or nested close, was a comparison.
    """

    opening = len(code) - len(code[start:].lstrip())
    if code[opening : opening + 1] != "<" or code[opening : opening + 2] == "<<":
        return None
    depth = 0
    arguments: list[str] = []
    current = ""
    previous = ""
    for offset, character in enumerate(code[opening:], opening + 1):
        if character in ";{}":
            return None
        closing = character == ")" or (character == ">" and previous != "-")
        depth += (character in "<(") - closing
        previous = character
        if depth == 0:
            follow = code[offset:].lstrip()
            if follow[:1] not in _INSTANTIATION_FOLLOW and not follow.startswith(("<<<", "::")):
                return None
            return (*arguments, current.strip())
        if character == "," and depth == 1:
            arguments.append(current.strip())
            current = ""
        elif not (character == "<" and depth == 1):
            current += character
    return None


def _scope(relative: str, code: str, offset: int, message: str) -> OptimizerDeviceSourceFinding:
    return OptimizerDeviceSourceFinding(
        "MCORE_OPTIMIZER_DEVICE_SCOPE", _subject(relative, code, offset), message
    )


def _generic_kernels(bindings: tuple[str, ...], programs: dict[str, str]) -> frozenset[str]:
    generic: set[str] = set()
    for binding in bindings:
        path, _, qualified = binding.partition("#")
        name = re.escape(qualified.rsplit("::", 1)[-1])
        declaration = rf"\btemplate\b[^;{{}}]*\b__global__\b[^;{{}}]*\b{name}\s*\("
        if re.search(declaration, programs.get(path, "")) is not None:
            generic.add(qualified.rsplit("::", 1)[-1])
    return frozenset(generic)


def hip_launch_findings(
    bindings: tuple[str, ...],
    programs: tuple[tuple[str, str], ...],
    adapters: tuple[tuple[str, str], ...],
) -> tuple[OptimizerDeviceSourceFinding, ...]:
    """Close the functor units a HIP adapter launches through generic program kernels.

    Every explicit template argument on a ``device_program::`` reference must be a registered
    program unit, so an unregistered program functor, an adapter-local functor or a lambda type
    cannot be launched through a registered generic kernel. Every reference to a registered
    ``template`` kernel must carry such an argument list, so a deduced, aliased or imported launch
    cannot hide its functor from this check.
    """

    lawful = {
        form
        for binding in bindings
        for form in (binding.partition("#")[2], f"device_program::{binding.rsplit('::', 1)[-1]}")
    }
    generic = _generic_kernels(bindings, dict(programs))
    findings: list[OptimizerDeviceSourceFinding] = []
    for relative, code in adapters:
        for match in _PROGRAM_REFERENCE.finditer(code):
            for argument in _template_arguments(code, match.end()) or ():
                if re.sub(r"\s+", "", argument).removeprefix("::") not in lawful:
                    message = f"optimizer device template argument {argument!r} is not registered"
                    findings.append(_scope(relative, code, match.start(), message))
        for name in sorted(generic):
            for match in re.finditer(rf"\b{re.escape(name)}\b", code):
                window = max(0, match.start() - _QUALIFIER_WINDOW)
                qualified = _PROGRAM_QUALIFIER.search(code, window, match.start()) is not None
                if not qualified or _template_arguments(code, match.end()) is None:
                    message = f"generic optimizer device kernel {name} hides its program unit"
                    findings.append(_scope(relative, code, match.start(), message))
    return tuple(findings)


__all__: list[str] = []
