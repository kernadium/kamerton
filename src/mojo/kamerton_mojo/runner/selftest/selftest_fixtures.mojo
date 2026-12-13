"""Read current selftest definitions and authenticate their runtime payloads.

Generated inventory bytes are checked by regenerate-and-compare in CI. Each
referenced data object keeps its runtime checksum and extent. Reading these
definitions grants neither public route expansion nor numerical admission.
"""

from std.collections import List

from kamerton_mojo.runner.graph.graph_snapshot import _json_value
from kamerton_mojo.runner.native.native_files import read_file
from kamerton_mojo.runner.native.native_paths import (
    absolute_path,
    answer_directory,
)
from kamerton_mojo.runner.native.native_snapshot_context import _digest
from kamerton_mojo.runner.operation_failure import OperationFailure, _io
from kamerton_mojo.runner.request.request_parsing import _TokenCursor
from kamerton_mojo.cryptography import _is_lowercase_sha256
from kamerton_mojo.runner.snapshot.snapshot_json import (
    array,
    canonical,
    closed,
    digest,
    field,
    text,
)
from kamerton_mojo.runner.types import RunnerJsonValue


comptime _SELFTEST_ROOT = "tests/conformance/selftest-fixtures"
comptime _SELFTEST_COMMON_COUNT = 4
# Resource bound, not an expected file extent or a repository change detector.
comptime _MAX_SELFTEST_INVENTORY_BYTES = UInt64(16 * 1024 * 1024)


def _cas_path(sha256: String) -> String:
    return (
        "objects/sha256/"
        + sha256[codepoint=0]
        + sha256[codepoint=1]
        + "/"
        + sha256
    )


def _require_current_generation_shape(
    generation: RunnerJsonValue,
) raises OperationFailure:
    closed(
        generation,
        [
            "canonical_numerics_id",
            "generator_id",
            "input_files",
            "spec_versions",
            "file_format_versions",
            "protocol_versions",
        ],
    )


def _decimal_extent(value: String) raises OperationFailure -> UInt64:
    var bytes = value.as_bytes()
    if len(bytes) == 0 or len(bytes) > 20 or bytes[0] == UInt8(ord("0")):
        raise _io("selftest_fixture_byte_count_invalid")
    var result = UInt64(0)
    for byte in bytes:
        if byte < UInt8(ord("0")) or byte > UInt8(ord("9")):
            raise _io("selftest_fixture_byte_count_invalid")
        var digit = UInt64(byte - UInt8(ord("0")))
        if result > (UInt64.MAX - digit) // UInt64(10):
            raise _io("selftest_fixture_byte_count_invalid")
        result = result * UInt64(10) + digit
    return result


def _integer_extent(value: RunnerJsonValue) raises OperationFailure -> UInt64:
    var number: String
    var complete: Bool
    try:
        var cursor = _TokenCursor(value.tokens())
        number = cursor.take_number()
        complete = cursor.at_end()
    except _:
        raise _io("selftest_fixture_byte_count_invalid")
    if not complete:
        raise _io("selftest_fixture_byte_count_invalid")
    return _decimal_extent(number)


def _authenticate_fixture_bytes(
    bytes: List[UInt8],
    count: UInt64,
    sha256: String,
) raises OperationFailure:
    if UInt64(len(bytes)) != count or _digest(bytes) != sha256:
        raise _io("selftest_fixture_identity_mismatch")


def _authenticate_selected_inventory_bytes(
    bytes: List[UInt8], count: UInt64, sha256: String
) raises OperationFailure -> RunnerJsonValue:
    # A runtime caller-supplied reference still authenticates before parsing.
    if count == 0 or not _is_lowercase_sha256(sha256):
        raise _io("selftest_inventory_selection_invalid")
    _authenticate_fixture_bytes(bytes, count, sha256)
    return _authenticate_inventory_bytes(bytes)


def _authenticate_inventory_bytes(
    bytes: List[UInt8],
) raises OperationFailure -> RunnerJsonValue:
    var manifest = _json_value(bytes)
    closed(
        manifest,
        [
            "contract_id",
            "artifact_set_kind",
            "generation_identity",
            "common_rows",
            "common_output_encoding",
            "artifacts",
            "retained_suite",
            "route_sources",
            "route_templates",
        ],
    )
    if (
        canonical(manifest) != bytes
        or text(field(manifest, "contract_id"))
        != "kamerton:engine_protocol:1.0"
        or text(field(manifest, "artifact_set_kind"))
        != "selftest_fixture_inventory"
    ):
        raise _io("selftest_inventory_contract_mismatch")
    _require_current_generation_shape(field(manifest, "generation_identity"))
    return manifest^


@fieldwise_init
struct _SelftestFixtureArtifact(Movable):
    var reference: RunnerJsonValue
    var sha256: String
    var bytes: List[UInt8]


@fieldwise_init
struct _AuthenticatedSelftestFixtures(Movable):
    """One immutable captured CAS closure, including independent expected bytes."""

    var manifest: RunnerJsonValue
    var artifacts: List[_SelftestFixtureArtifact]

    def content(self, sha256: String) raises OperationFailure -> List[UInt8]:
        for index in range(len(self.artifacts)):
            if self.artifacts[index].sha256 == sha256:
                return self.artifacts[index].bytes.copy()
        raise _io("selftest_fixture_not_in_authenticated_inventory")

    def referenced_content(
        self, reference: RunnerJsonValue
    ) raises OperationFailure -> List[UInt8]:
        closed(
            reference,
            [
                "role",
                "contract_id",
                "media_type",
                "path",
                "byte_count",
                "sha256",
                "provenance",
            ],
        )
        var sha256 = digest(field(reference, "sha256"))
        for index in range(len(self.artifacts)):
            if self.artifacts[index].sha256 == sha256:
                # Parent and child artifacts separately authenticate provenance;
                # their runtime content identity is the selected data reference.
                var names: List[String] = [
                    "role",
                    "contract_id",
                    "media_type",
                    "path",
                    "byte_count",
                    "sha256",
                ]
                for name in names:
                    if canonical(field(reference, name)) != canonical(
                        field(self.artifacts[index].reference, name)
                    ):
                        raise _io(
                            "selftest_nested_reference_not_in_authenticated_inventory"
                        )
                return self.artifacts[index].bytes.copy()
        raise _io("selftest_fixture_not_in_authenticated_inventory")

    def common_rows(self) raises OperationFailure -> List[RunnerJsonValue]:
        return array(field(self.manifest, "common_rows"))

    def inventory_sha256(self) raises OperationFailure -> String:
        # Per-result identity of this captured inventory, never a static pin.
        return _digest(canonical(self.manifest))

    def route_templates(self) raises OperationFailure -> List[RunnerJsonValue]:
        return array(field(self.manifest, "route_templates"))


def _selftest_template_row(
    templates: List[RunnerJsonValue],
    numeric_mode: String,
    purpose: String,
    duplicate_refusal: String,
    missing_refusal: String,
) raises OperationFailure -> RunnerJsonValue:
    """Select the one route template row of a numeric mode and purpose."""
    var found = -1
    for index in range(len(templates)):
        if (
            text(field(templates[index], "numeric_mode")) == numeric_mode
            and text(field(field(templates[index], "row"), "purpose"))
            == purpose
        ):
            if found != -1:
                raise _io(duplicate_refusal)
            found = index
    if found == -1:
        raise _io(missing_refusal)
    return field(templates[found], "row")


def _selftest_numeric_modes(
    selected_mode: String, missing_refusal: String
) raises OperationFailure -> List[String]:
    """Both numeric modes, or only the selected one when it is admitted."""
    var modes: List[String] = ["bf16", "fp32"] if selected_mode == "" else [
        selected_mode
    ]
    if (
        selected_mode != ""
        and selected_mode != "fp32"
        and selected_mode != "bf16"
    ):
        raise _io(missing_refusal)
    return modes^


def _case_reference(
    manifest: RunnerJsonValue, role: String
) raises OperationFailure -> RunnerJsonValue:
    var references = array(field(manifest, "artifacts"))
    var found = -1
    for index in range(len(references)):
        if text(field(references[index], "role")) == role:
            if found != -1:
                raise _io("selftest_case_role_duplicate:" + role)
            found = index
    if found == -1:
        raise _io("selftest_case_role_missing:" + role)
    return references[found].copy()


def _retained_fixture_content(
    repository_root: String, reference: RunnerJsonValue
) raises OperationFailure -> List[UInt8]:
    """Read one child of an authenticated case manifest, never an arbitrary locator."""
    closed(
        reference,
        [
            "role",
            "contract_id",
            "media_type",
            "path",
            "byte_count",
            "sha256",
            "provenance",
        ],
    )
    var sha256 = digest(field(reference, "sha256"))
    if text(field(reference, "path")) != _cas_path(sha256):
        raise _io("selftest_case_child_not_cas")
    var count = _decimal_extent(text(field(reference, "byte_count")))
    var root = answer_directory(repository_root, "docs/evidence/goldens/v1")
    var bytes = read_file(absolute_path(root, _cas_path(sha256)), count)
    _authenticate_fixture_bytes(bytes, count, sha256)
    return bytes^


def capture_build_owned_selftest_fixtures(
    repository_root: String,
    fixture_root: String,
) raises OperationFailure -> _AuthenticatedSelftestFixtures:
    """Capture a build-owned inventory through the regular/no-symlink reader.
    The private locator is never request-selected. Retained numerical packs
    remain at the pinned suite root; reading grants no numerical comparison.
    """
    var root = absolute_path(repository_root, fixture_root)
    var manifest = _authenticate_inventory_bytes(
        read_file(
            absolute_path(root, "manifest.json"),
            _MAX_SELFTEST_INVENTORY_BYTES,
        ),
    )
    var references = array(field(manifest, "artifacts"))
    var artifacts = List[_SelftestFixtureArtifact]()
    var previous = String("")
    for index in range(len(references)):
        var reference = references[index].copy()
        closed(
            reference,
            [
                "role",
                "contract_id",
                "media_type",
                "path",
                "byte_count",
                "sha256",
                "provenance",
            ],
        )
        var sha256 = digest(field(reference, "sha256"))
        var path = text(field(reference, "path"))
        var count = _decimal_extent(text(field(reference, "byte_count")))
        if path != _cas_path(sha256) or sha256 <= previous:
            raise _io("selftest_fixture_catalog_not_unique_ordered_cas")
        var bytes = read_file(absolute_path(root, path), count)
        _authenticate_fixture_bytes(bytes, count, sha256)
        artifacts.append(
            _SelftestFixtureArtifact(reference.copy(), sha256, bytes^)
        )
        previous = sha256
    # The loaded record authenticates its retained data locator at runtime.
    var retained = field(manifest, "retained_suite")
    closed(retained, ["root", "manifest"])
    var locator = field(retained, "manifest")
    closed(locator, ["path", "byte_count", "sha256"])
    var locator_sha = digest(field(locator, "sha256"))
    var locator_count = _integer_extent(field(locator, "byte_count"))
    var retained_root = text(field(retained, "root"))
    if retained_root != "docs/evidence/goldens/v1" or text(
        field(locator, "path")
    ) != retained_root + "/" + _cas_path(locator_sha):
        raise _io("selftest_retained_suite_locator_mismatch")
    var suite = read_file(
        absolute_path(
            answer_directory(repository_root, retained_root),
            _cas_path(locator_sha),
        ),
        locator_count,
    )
    _authenticate_fixture_bytes(suite, locator_count, locator_sha)
    return _AuthenticatedSelftestFixtures(
        manifest^,
        artifacts^,
    )


def capture_selftest_fixtures(
    repository_root: String,
) raises OperationFailure -> _AuthenticatedSelftestFixtures:
    # Both build-owned readers use the actual current emitted selection.
    # Route admission and numerical qualification remain separate.
    return capture_build_owned_selftest_fixtures(
        repository_root,
        String(_SELFTEST_ROOT),
    )
