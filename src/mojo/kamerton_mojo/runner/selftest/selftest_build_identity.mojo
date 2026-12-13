"""Validate generator inputs and actual consumed meanings before numerical use."""

from kamerton_mojo.runner.native.native_snapshot_context import (
    actual_generation_versions,
    actual_consumed_versions,
)
from kamerton_mojo.runner.operation_failure import OperationFailure, _io
from kamerton_mojo.runner.selftest.selftest_fixtures import (
    _AuthenticatedSelftestFixtures,
    _authenticate_fixture_bytes,
    _require_current_generation_shape,
)
from kamerton_mojo.runner.snapshot.snapshot_json import (
    array,
    canonical,
    field,
    text,
)
from kamerton_mojo.runner.snapshot.snapshot_producer_identity import (
    _relative_path,
)
from kamerton_mojo.runner.snapshot.snapshot_consumed_versions import (
    require_generation_versions,
    SnapshotConsumedVersions,
)
from kamerton_mojo.runner.types import RunnerJsonValue


def authenticate_build_owned_selftest_generation(
    fixtures: _AuthenticatedSelftestFixtures,
    decisions: SnapshotConsumedVersions,
    core_versions: Optional[SnapshotConsumedVersions] = None,
) raises OperationFailure:
    var generation = field(fixtures.manifest, "generation_identity")
    _authenticate_generation_record(
        generation,
        "canonical_golden_generator_v1",
        Optional(decisions),
        core_versions,
    )


def _authenticate_generation_record(
    generation: RunnerJsonValue,
    generator_id: String,
    decisions: Optional[SnapshotConsumedVersions],
    core_versions: Optional[SnapshotConsumedVersions],
) raises OperationFailure:
    _require_current_generation_shape(generation)
    if (
        text(field(generation, "canonical_numerics_id"))
        != "canonical_r32_pinned_numpy_2_5_5_v1"
        or text(field(generation, "generator_id")) != generator_id
    ):
        raise _io("selftest_build_generation_identity_invalid")
    var core = (
        core_versions.value() if core_versions else actual_generation_versions()
    )
    var consumed = (
        decisions.value() if decisions else actual_consumed_versions()
    )
    require_generation_versions(generation, consumed, core)
    _require_generation_input_files(generation)


def _require_generation_input_files(
    generation: RunnerJsonValue,
) raises OperationFailure:
    var inputs = array(field(generation, "input_files"))
    if len(inputs) == 0:
        raise _io(
            "selftest_generation_inputs_empty: the fixture generation record declares no consumed inputs. "
            + "Regenerate the selftest inventory through the governed generator with its complete current input_files list; do not patch checksums or add compatibility fields. This input-declaration invariant is non-waivable; repair the generator declarations and regenerate before retrying."
        )
    var previous = String("")
    for index in range(len(inputs)):
        var path = text(inputs[index])
        if not _relative_path(path) or path <= previous:
            raise _io(
                "selftest_generation_inputs_not_canonical_unique_ordered: input_files must contain unique, sorted repository-relative paths without traversal. "
                + "Correct the generator input declarations and regenerate the selftest inventory through the governed generator; do not hand-edit the generated record. This input-path invariant is non-waivable; repair the declarations rather than bypassing validation."
            )
        previous = path


def authenticate_scalar_selftest_generation(
    fixtures: _AuthenticatedSelftestFixtures,
    input: RunnerJsonValue,
    input_sha256: String,
    decisions: Optional[SnapshotConsumedVersions] = None,
    core_versions: Optional[SnapshotConsumedVersions] = None,
) raises OperationFailure:
    var captured = fixtures.content(input_sha256)
    _authenticate_fixture_bytes(
        canonical(input), UInt64(len(captured)), input_sha256
    )
    _authenticate_generation_record(
        field(input, "generation_identity"),
        "canonical_scalar_conversion_kat_generator_v1",
        decisions,
        core_versions,
    )
