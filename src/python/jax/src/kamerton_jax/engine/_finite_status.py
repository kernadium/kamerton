"""One device wait and read of a combined finite status, refused with the caller's texts."""

import jax

from kamerton_jax.kernels import KernelError, KernelErrorCode


def require_finite_status(finite: jax.Array, nonfinite_message: str, failure_prefix: str) -> None:
    """Wait for one combined status and refuse a nonfinite value or a failed status read.

    A false status raises ``NONFINITE`` with ``nonfinite_message``. Any other failure while
    waiting or reading raises ``KERNEL_EXECUTION_FAILED`` with ``failure_prefix`` and the error.
    """

    try:
        # Reading the scalar on the host already waits for its device computation.
        if not bool(jax.device_get(finite)):
            raise KernelError(KernelErrorCode.NONFINITE, nonfinite_message)
    except KernelError:
        raise
    except Exception as error:
        raise KernelError(
            KernelErrorCode.KERNEL_EXECUTION_FAILED, f"{failure_prefix}: {error}"
        ) from error
