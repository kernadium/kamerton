"""Engine-private deterministic update generation from phase-stable authenticated transaction identities."""

from std.collections import List
from kamerton_mojo.optimizer.errors import OptimizerStateError
from kamerton_mojo.optimizer.update_generation import (
    _derive_update_generation,
)
from kamerton_mojo.runner.operation_failure import (
    OperationFailure,
    _io,
    _usage,
)
from kamerton_mojo.runner.snapshot.snapshot_inventory import (
    _append_content_identity,
)
from kamerton_mojo.runner.types import ArtifactReference


def _phase_content_identity(
    reference: ArtifactReference, logical_role: String
) -> List[UInt8]:
    # Role normalization applies only to this private phase derivation; reported identities stay unchanged.
    var body = List[UInt8]()
    _append_content_identity(
        body,
        ArtifactReference(
            logical_role,
            reference.contract_id(),
            reference.media_type(),
            reference.path(),
            reference.byte_count(),
            reference.sha256(),
        ),
    )
    return body^


def derive_update_generation(
    configuration_sha256: String,
    source_generation: String,
    source_update_count: UInt64,
    original_input: ArtifactReference,
    original_target: ArtifactReference,
    freeze_selection: ArtifactReference,
    initialization_sha256: String,
) raises OperationFailure -> String:
    """Same isolated/monolithic phase inputs yield one generation; request IDs, paths and verb hashes never enter.

    The authenticated incoming generation and existing update receipt bind the live predecessor.
    Complete state authentication belongs to admission and typed optimizer validation, not an
    artifact serialization on every train step. Successive all-frozen transactions remain distinct.
    Exact source input/target contents and freeze authority bind the transaction before compute rounding.
    Caller proves all input/state/gradient/lineage joins; this is no universal formula or new wire object.
    """
    try:
        return _derive_update_generation(
            configuration_sha256,
            source_generation,
            source_update_count,
            _phase_content_identity(original_input, "input"),
            _phase_content_identity(original_target, "target"),
            _phase_content_identity(freeze_selection, "freeze_selection"),
            initialization_sha256,
        )
    except error:
        if error == OptimizerStateError.invalid_parameter_generation_id:
            raise _usage("invalid_optimizer_phase_identity_digest")
        raise _io("optimizer_phase_generation_derivation_failed")
