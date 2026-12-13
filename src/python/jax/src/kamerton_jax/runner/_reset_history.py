"""Authenticate historical reset evidence without re-executing or mutating a reset.

The shared codec owns closed representation. python_jax owns generation, sparse-ledger predecessor
and reset-material joins. A later optimizer generation is deliberately not the event generation.
"""

from kamerton_python_shared.training.reset_execution import ResetHistoryAuthenticator

from kamerton_jax.configuration import ConfigurationRecord
from kamerton_jax.optimizer.reset_records import derive_post_generation

from ._ordinary_errors import invalid
from ._update_evidence import _reader


def _optimizer_variant(configuration: ConfigurationRecord) -> str:
    optimizer = configuration.optimizer_configuration
    assert optimizer is not None
    return optimizer.optimizer_variant


_history = ResetHistoryAuthenticator[ConfigurationRecord](
    _reader,
    lambda configuration: configuration.model_configuration,
    _optimizer_variant,
    derive_post_generation,
    invalid,
    (
        "reset event generation differs from its authenticated python_jax projection",
        "reset event material digest differs from JAX rematerialization",
    ),
)

authenticate_reset_event = _history.authenticate_reset_event
require_reset_ledger = _history.require_reset_ledger

__all__ = ["authenticate_reset_event", "require_reset_ledger"]
