"""Shape-limited executed-program library observations, independent of matrix ISA."""

import hashlib
import re
from dataclasses import dataclass

from kamerton_jax.data_type import ElementDataType

from .capability_assessment import ExecutedDTypeObservation

# The pinned ROCm PJRT image contains these XLA target identifiers despite their
# cublas spelling. They are not substituted NVIDIA runtime/provider identities.
_VENDOR_GEMM_TARGET = re.compile(r'custom_call_target="(__cublas\$(?:lt\$matmul|gemm))"')
LIBRARY_PROBE_NOT_CLAIMED = "library_acceleration_not_claimed_by_shape_limited_2x2_probe"


@dataclass(frozen=True, slots=True)
class LibraryRouteObservation:
    """A claim about the retained executed 2x2 program, not hardware-wide support."""

    dtype: ElementDataType
    executed_program_sha256: str
    vendor_custom_call_targets: tuple[str, ...]

    @property
    def library_accelerated(self) -> bool:
        return bool(self.vendor_custom_call_targets)

    @property
    def unclaimed_reason(self) -> str | None:
        return None if self.library_accelerated else LIBRARY_PROBE_NOT_CLAIMED


def observe_executed_library_route(
    observation: ExecutedDTypeObservation,
) -> LibraryRouteObservation:
    """Project only the HLO retained after this native probe executed and synchronized.

    This emitted-program evidence is admitted under the Reactant HLO probe contract. A
    missing target means this small program does not claim a library route; it
    does not establish that this dtype/hardware lacks library acceleration.
    No architecture, cost estimate, separate unexecuted lowering or ISA mnemonic
    supplies a vendor call. The native adapter owns execution/readback custody.
    """
    if type(observation) is not ExecutedDTypeObservation:
        raise ValueError("library observation requires an exact executed native record")
    if observation.result_dtype is not ElementDataType.FP32:
        raise ValueError("library probe requires its actual FP32 matrix result storage")
    if not observation.compiler_text.startswith("HloModule "):
        raise ValueError("library probe requires retained executed-program HLO")
    targets = tuple(sorted(set(_VENDOR_GEMM_TARGET.findall(observation.compiler_text))))
    return LibraryRouteObservation(
        observation.dtype,
        hashlib.sha256(observation.compiler_text.encode("utf-8")).hexdigest(),
        targets,
    )
