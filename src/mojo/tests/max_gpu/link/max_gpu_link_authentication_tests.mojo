"""Synthetic private-v2 refusal rules only, never physical authentication."""

from std.testing import assert_equal, TestSuite
from kamerton_mojo.runner.graph.graph_snapshot import _json_value
from kamerton_mojo.runner.capability.max_gpu_link_authentication import (
    require_mapped_file_authentication,
    _require_authentication_transport_census,
)
from tests.max_gpu.link.max_gpu_link_unit_fixtures import (
    _schema_only_authentication_record,
    _schema_only_current_link,
)


def _expect_authentication_refusal(current: String, expected: String) raises:
    var refused = False
    try:
        require_mapped_file_authentication(
            _json_value(List(current.as_bytes()))
        )
    except error:
        refused = True
        assert_equal(error.exit_code(), 4)
        assert_equal(error.is_unimplemented(), False)
        assert_equal(error.message(), expected)
    assert_equal(refused, True)


def test_should_refuse_columns_when_extent_or_unsigned_spelling_is_invalid() raises:
    # Given: a schema-only positive with asymmetric device namespace values.
    var record = _schema_only_authentication_record()
    var old: List[String] = [
        '"file_offset":"0"',
        '"byte_count":"8"',
        '"filesystem_type":"2435016766"',
        '["11","37"]',
        '["11","37"]',
    ]
    var new: List[String] = [
        '"file_offset":"17"',
        '"byte_count":"0"',
        '"filesystem_type":"4294967296"',
        '["11","4294967296"]',
        '["011","37"]',
    ]
    var reasons: List[String] = [
        "load_extent_invalid",
        "empty_immutable_load",
        "filesystem_column_invalid",
        "device_column_invalid",
        "unsigned_column_invalid:device",
    ]
    # When: each named rule alone is damaged.
    for index in range(len(old)):
        # Then: the exact typed rule, not just any parser error, must refuse.
        _expect_authentication_refusal(
            _schema_only_current_link(record.replace(old[index], new[index])),
            "max_link_authentication_" + reasons[index],
        )


def test_should_refuse_record_when_snapshot_or_closed_shape_is_invalid() raises:
    # Given: a complete schema-only record; no physical claim is involved.
    var record = _schema_only_authentication_record()
    var current = _schema_only_current_link(record)
    # When: a required snapshot guard, device pair or closed shape is damaged.
    var damaged: List[String] = [
        _schema_only_current_link(
            record.replace("inode_extent_mtime_ctime_before_after", "none")
        ),
        _schema_only_current_link(record.replace('["11","37"]', '["11"]')),
        _schema_only_current_link(
            record.replace('"path":', '"extra":0,"path":')
        ),
        current.replace('"byte_count":"16"', '"extra":0,"byte_count":"16"'),
        current.replace(
            '"failure_stage":null', '"failure_stage":"unit-failure"'
        ),
    ]
    var expected: List[String] = [
        "max_link_authentication_snapshot_guard_invalid",
        "max_link_authentication_device_column_invalid",
        "incomplete_or_unknown_snapshot_json_object",
        "incomplete_or_unknown_snapshot_json_object",
        "max_link_authentication_failed_capture_cannot_qualify",
    ]
    for index in range(len(damaged)):
        # Then: each exact closed-record or typed failure requirement is enforced.
        _expect_authentication_refusal(damaged[index], expected[index])


def test_should_refuse_catalog_when_duplicate_backings_leave_record_unjoined() raises:
    # Given: two duplicate A backings and A/X records.
    var record = _schema_only_authentication_record()
    var current = _schema_only_current_link(
        record + "," + record.replace("/fixture/backing", "/fixture/unjoined")
    )
    var backing = (
        '{"byte_count":"16","path":"/fixture/backing","sha256":"'
        + String("0") * 64
        + '"}'
    )
    current = current.replace(
        '"loaded_files":[' + backing + "]",
        '"loaded_files":[' + backing + "," + backing + "]",
    )
    # When: the actual reader must join every backing exactly once.
    # Then: duplicate observed names cannot hide an unvalidated extra record.
    _expect_authentication_refusal(
        current, "max_link_authentication_file_identity_ambiguous"
    )


def test_should_refuse_identity_when_record_has_no_matching_backing_path() raises:
    # Given: one complete synthetic record naming a different backing path.
    var record = _schema_only_authentication_record().replace(
        "/fixture/backing", "/fixture/wrong"
    )
    # When: the mandatory reader reaches its original unique-path join.
    # Then: no matched backing record is a specific identity ambiguity refusal.
    _expect_authentication_refusal(
        _schema_only_current_link(record),
        "max_link_authentication_file_identity_ambiguous",
    )


def test_should_refuse_transport_when_load_census_is_outside_native_bound() raises:
    # Given: the actual production transport census owner and invalid unit counts.
    var invalid: List[UInt64] = [0, 65]
    # When: each violates the same bound before record serialization.
    for count in invalid:
        var refused = False
        try:
            _require_authentication_transport_census(count)
        except error:
            refused = True
            assert_equal(
                error.message(),
                "max_link_authentication_segment_census_invalid",
            )
        # Then: both missing and oversized transport census refuse specifically.
        assert_equal(refused, True)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
