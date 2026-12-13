"""Synthetic producer joins; no shipping PID or registration admission."""

from std.testing import assert_equal, TestSuite
from kamerton_mojo.runner.capability.max_gpu_current_producer import (
    _authenticate_max_capability_producer_columns,
    _authenticate_max_capability_publication_columns,
    _MAX_CAPABILITY_ENGINE_PROTOCOL,
)
from kamerton_mojo.runner.snapshot.snapshot_producer_identity import (
    admit_mojo_snapshot_producer,
    MojoSnapshotProducerIdentity,
)
from tests.runner.runner_snapshot_producer_identity_tests import (
    _fixture,
    _value,
)


def _unit_producer_variants() -> List[String]:
    var candidate = _fixture()
    return [
        candidate,
        candidate.replace('"engine_id":null', '"engine_id":"mojo"').replace(
            '"registered":false', '"registered":true'
        ),
    ]


def _unit_producer(source: String) raises -> MojoSnapshotProducerIdentity:
    var value = _value(source)
    try:
        return admit_mojo_snapshot_producer(value)
    except error:
        raise Error("synthetic_producer_shape_refused:" + error.message())


def test_should_preserve_identity_when_candidate_and_registered_columns_match() raises:
    # Given: synthetic self-consistent candidate and selected producer columns.
    var variants = _unit_producer_variants()
    # When: the exact production pure identity join receives corresponding bytes.
    for index in range(len(variants)):
        var producer = _unit_producer(variants[index])
        var status: Bool
        try:
            status = _authenticate_max_capability_producer_columns(
                producer, producer.bytes(), _MAX_CAPABILITY_ENGINE_PROTOCOL
            )
        except error:
            raise Error("synthetic_producer_join_refused:" + error.message())
        # Then: only producer identity differs; fixtures never become admission.
        assert_equal(status, index == 1)


def test_should_refuse_identity_when_candidate_or_registered_source_is_forged() raises:
    # Given: both synthetic modes with a different actual-image column.
    var variants = _unit_producer_variants()
    # When: the production identity join observes each altered source binding.
    for source in variants:
        var producer = _unit_producer(source)
        var actual = List(
            source.replace(
                "schema-fixture/source", "schema-fixture/other"
            ).as_bytes()
        )
        var refused = False
        try:
            _ = _authenticate_max_capability_producer_columns(
                producer, actual, _MAX_CAPABILITY_ENGINE_PROTOCOL
            )
        except error:
            refused = True
            assert_equal(
                error.message(),
                "max_query_registered_producer_not_actual_current_image",
            )
        # Then: neither false nor true registration authenticates forged bytes.
        assert_equal(refused, True)


def test_should_refuse_composition_when_unsupported_protocol_is_bound_in_either_mode() raises:
    # Given: Both synthetic modes and unsupported semantic, malformed and digest-shaped values.
    var variants = _unit_producer_variants()
    var unsupported: List[String] = [
        "unit:engine_protocol:1.0",
        "not_a_protocol",
        "",
        String("a") * 64,
        String("0") * 64,
    ]
    # When: The same current-image guard receives each unsupported protocol value.
    for source in variants:
        var producer = _unit_producer(source)
        for protocol in unsupported:
            var refused = False
            try:
                _ = _authenticate_max_capability_producer_columns(
                    producer, producer.bytes(), protocol
                )
            except error:
                refused = True
                assert_equal(
                    error.message(),
                    "max_selected_capability_protocol_not_supported",
                    protocol,
                )
            # Then: Neither producer mode can substitute an unsupported composition.
            assert_equal(refused, True, protocol)


def test_should_preserve_publication_columns_when_both_unit_modes_match() raises:
    # Given: two explicitly synthetic identity modes, never a current PID proof.
    var variants = _unit_producer_variants()
    # When: the production publication join receives each unchanged mode.
    for index in range(len(variants)):
        var producer = _unit_producer(variants[index])
        try:
            _authenticate_max_capability_publication_columns(
                producer,
                producer.bytes(),
                _MAX_CAPABILITY_ENGINE_PROTOCOL,
                index == 1,
            )
        except error:
            raise Error(
                "synthetic_publication_columns_refused:" + error.message()
            )
        # Then: candidate and registered unit columns retain their original mode.
        assert_equal(variants[index].find('"registered":true') >= 0, index == 1)


def test_should_refuse_publication_columns_when_either_unit_mode_is_forged() raises:
    # Given: self-consistent synthetic columns with the opposite retained flag.
    var variants = _unit_producer_variants()
    # When: the same production publication join reaches its mode-equality rule.
    for index in range(len(variants)):
        var producer = _unit_producer(variants[index])
        var refused = False
        try:
            _authenticate_max_capability_publication_columns(
                producer,
                producer.bytes(),
                _MAX_CAPABILITY_ENGINE_PROTOCOL,
                index == 0,
            )
        except error:
            refused = True
            assert_equal(error.exit_code(), 2)
            assert_equal(error.is_unimplemented(), False)
            assert_equal(error.message(), "max_query_retained_binding_changed")
        # Then: both directions fire their own rule without toolchain defines.
        assert_equal(refused, True)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
