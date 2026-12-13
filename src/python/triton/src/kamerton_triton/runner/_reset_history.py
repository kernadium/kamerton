"""Authenticate historical reset evidence without re-executing or mutating a reset.

The shared codec owns closed representation. Triton owns generation, sparse-ledger predecessor
and reset-material joins. A later optimizer generation is deliberately not the event generation.
"""

from kamerton_python_shared.training.reset_execution import ResetHistoryAuthenticator

from kamerton_triton.configuration import AdmittedConfiguration
from kamerton_triton.optimizer.reset_records import derive_post_generation

from ._ordinary_errors import invalid
from ._state_configuration import target_configuration
from ._update_evidence import _reader


def _optimizer_variant(configuration: AdmittedConfiguration) -> str:
    optimizer = configuration.optimizer_configuration
    assert optimizer is not None
    return optimizer.optimizer_variant.wire_value


_history = ResetHistoryAuthenticator[AdmittedConfiguration](
    _reader,
    lambda configuration: target_configuration(configuration).model_configuration,
    _optimizer_variant,
    derive_post_generation,
    invalid,
    (
        "reset event generation differs from its authenticated python_triton projection",
        "reset event material digest differs from python_triton rematerialization",
    ),
)

authenticate_reset_event = _history.authenticate_reset_event
require_reset_ledger = _history.require_reset_ledger

__all__ = ["authenticate_reset_event", "require_reset_ledger"]
