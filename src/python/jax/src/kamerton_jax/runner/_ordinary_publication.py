"""JAX error-policy adapter over the pending single family artifact transaction."""

from kamerton_canonical.runner.protocol.protocol_records import (
    ArtifactTransactionError,
    OrdinaryArtifactTransaction,
)
from kamerton_python_shared.runner.report_projection import (
    ArtifactPublicationAdapter,
    ArtifactTransactionPolicy,
)

from ._ordinary_errors import invalid


class OrdinaryPublication(ArtifactPublicationAdapter):
    """Delegate byte staging and report-last publication; retain engine error policy."""

    _policy = ArtifactTransactionPolicy(
        open_transaction=OrdinaryArtifactTransaction,
        transaction_error=ArtifactTransactionError,
        invalid=invalid,
    )
