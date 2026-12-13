"""python_triton error-policy adapter over the designated artifact transaction."""

from kamerton_canonical.runner.protocol.protocol_records import (
    ArtifactTransactionError,
    OrdinaryArtifactTransaction,
)
from kamerton_python_shared.runner.report_projection import (
    ArtifactPublicationAdapter,
    ArtifactTransactionPolicy,
)

from ._ordinary_errors import invalid


class ForwardPublication(ArtifactPublicationAdapter):
    """Delegate byte publication while retaining engine-owned error policy."""

    _policy = ArtifactTransactionPolicy(
        open_transaction=OrdinaryArtifactTransaction,
        transaction_error=ArtifactTransactionError,
        invalid=invalid,
    )
