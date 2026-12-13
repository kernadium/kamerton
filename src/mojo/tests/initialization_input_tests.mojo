"""Current ordinary seed input KAT and authentication-order controls."""

from std.collections import List
from std.testing import assert_equal, TestSuite

from kamerton_mojo.configuration.initialization_input import (
    decode_initialization_input,
    serialize_initialization_input,
)
from kamerton_mojo.configuration.records import (
    AuthenticatedInitializationInput,
)
from tests.byte_support import _bytes
from kamerton_mojo.configuration.admission import _configuration_sha256


def _refusal(bytes: List[UInt8], count: UInt64, digest: String) -> String:
    try:
        _ = decode_initialization_input(bytes, count, digest)
    except error:
        return error.identifier()
    return "not_refused"


def test_should_decode_exact_unsigned_seed_when_canonical_bytes_authenticate() raises:
    # Given: Independently SHA-256-pinned full-width uint64 seed bytes.
    var bytes = _bytes('{"parameter_seed":"0xffffffffffffffff"}')
    var digest = String(
        "53d8c1acaaac7930dc43c64a7fdadf2d3169ffcd2a75a8facfc93d1343b89584"
    )
    var seed: UInt64
    # When: The exact artifact authenticates and decodes without float mediation.
    try:
        seed = decode_initialization_input(
            bytes, UInt64(len(bytes)), digest
        ).parameter_seed()
    except error:
        raise Error("unexpected_seed_refusal:" + error.identifier())
    # Then: Every bit survives and serialization returns the exact known answer.
    assert_equal(seed, UInt64.MAX)
    assert_equal(
        serialize_initialization_input(AuthenticatedInitializationInput(seed)),
        bytes,
    )
    assert_equal(
        serialize_initialization_input(AuthenticatedInitializationInput(0)),
        _bytes('{"parameter_seed":"0x0000000000000000"}'),
    )


def test_should_reject_identity_before_syntax_when_seed_artifact_is_corrupt() raises:
    # Given: One malformed seed artifact and independently declared wrong identity.
    var bytes = _bytes('{"parameter_seed":"0xFFFFFFFFFFFFFFFF"}')
    var digest = String(
        "53d8c1acaaac7930dc43c64a7fdadf2d3169ffcd2a75a8facfc93d1343b89584"
    )
    # When: Byte count or digest is wrong; then the malformed bytes have their own digest.
    var wrong_count = _refusal(bytes, UInt64(len(bytes) + 1), digest)
    var wrong_digest = _refusal(bytes, UInt64(len(bytes)), digest)
    var authenticated_digest: String
    try:
        authenticated_digest = _configuration_sha256(bytes)
    except error:
        raise Error("unexpected_seed_hash_refusal:" + error.identifier())
    var malformed = _refusal(bytes, UInt64(len(bytes)), authenticated_digest)
    # Then: Authentication wins before lowercase canonical syntax admission.
    assert_equal(wrong_count, "authentication")
    assert_equal(wrong_digest, "authentication")
    assert_equal(malformed, "syntax")


def test_should_reject_extended_seed_document_when_artifact_authenticates() raises:
    # Given: Correctly authenticated extra-key, trailing, escaped and short seed documents.
    var documents: List[String] = [
        '{"parameter_seed":"0x0000000000000000","unexpected":0}',
        '{"parameter_seed":"0x0000000000000000"} ',
        '{"parameter_seed":"0x000000000000000"}',
        '{"parameter_seed":"0x000000000000000\\u0030"}',
    ]
    # When: Each adjacent document passes artifact authentication and reaches the closed decoder.
    for document in documents:
        var bytes = _bytes(document)
        var digest: String
        try:
            digest = _configuration_sha256(bytes)
        except error:
            raise Error("unexpected_seed_hash_refusal:" + error.identifier())
        # Then: Unrecognized spellings, aliases, escapes and unknown fields are rejected.
        assert_equal(_refusal(bytes, UInt64(len(bytes)), digest), "syntax")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
