"""Independent-byte controls for the shared selftest fixture materialization."""

import hashlib
import json
from pathlib import Path

import pytest

from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.runner.artifacts.content_store import object_path_for_sha256
from kamerton_canonical.runner.protocol.artifact_identity import GenerationIdentity
from kamerton_canonical.runner.protocol.consumed_versions import current_consumed_versions
from kamerton_canonical.runner.selftest.selftest_common_material import (
    SCALAR_ASSET_PATH,
    authenticated_fixture_bytes,
    normal_row,
    permutation_row,
    scalar_row,
)
from kamerton_canonical.runner.suite.suite_artifact_writer import SuiteObjectWriter

_ROOT = Path(__file__).resolve().parents[3]
_OFFICIAL_PERMUTATION_VECTOR_COUNT = 3


def _writer() -> SuiteObjectWriter:

    return SuiteObjectWriter(
        GenerationIdentity(
            consumed_versions=current_consumed_versions(),
            generator_id="canonical_golden_generator_v1",
            canonical_numerics_id="canonical_r32_pinned_numpy_2_5_5_v1",
            input_files=("spec/assets/consumed-versions.json",),
        )
    )


class WhenCommonSelftestMaterialIsGenerated:
    def should_retain_the_three_official_permutation_answers_without_running_philox(self) -> None:
        # Given: the existing CAS writer and independently published Philox4x32-10 answers
        writer = _writer()
        expected_words = (
            "6627e8d5e169c58dbc57ac4c9b00dbd8"
            "408f276d41c83b0ea20bc7c66d5451fd"
            "d16cfe0994fdcceb5001e42024126ea1"
        )
        expected = b"".join(
            bytes.fromhex(expected_words[offset : offset + 8])[::-1]
            for offset in range(0, len(expected_words), 8)
        )

        # When: the common permutation fixture is materialized without a numerical engine
        row = permutation_row(writer)
        image = writer.bundle.snapshot()

        # Then: the closed roster row authenticates all twelve official output words
        assert set(row) == {"fixture_id", "purpose", "contract_id", "input_sha256", "comparison"}
        assert row["comparison"] == {
            "kind": "exact_bytes",
            "expected_sha256": hashlib.sha256(expected).hexdigest(),
        }
        assert image[object_path_for_sha256(hashlib.sha256(expected).hexdigest())] == expected
        source = json.loads(image[object_path_for_sha256(str(row["input_sha256"]))])
        assert len(source["vectors"]) == _OFFICIAL_PERMUTATION_VECTOR_COUNT
        assert source["vectors"][2]["key_words"] == ["a4093822", "299f31d0"]

    def should_copy_four_independent_normal_outputs_and_their_retained_word_pairs(self) -> None:
        # Given: the retained MPFR-generated strict-math asset, including the accepted N rows
        writer = _writer()
        expected = bytes.fromhex("6b2d9ebe9690873ff2540c40e78f03bf")

        # When: fixture generation extracts word-pair inputs and copies expected bits
        row = normal_row(writer, _ROOT)
        image = writer.bundle.snapshot()

        # Then: all four answers and both words of every independent input are retained
        assert row["comparison"] == {
            "kind": "exact_bytes",
            "expected_sha256": hashlib.sha256(expected).hexdigest(),
        }
        source = json.loads(image[object_path_for_sha256(str(row["input_sha256"]))])
        assert [
            (item["first_word_bits"], item["second_word_bits"]) for item in source["vectors"]
        ] == [
            ("4e4c7310", "e59d3cbb"),
            ("dd0dfa81", "6b30eef3"),
            ("89a19106", "89135c28"),
            ("60e27952", "34bee993"),
        ]
        assert image[object_path_for_sha256(hashlib.sha256(expected).hexdigest())] == expected

    def should_copy_scalar_answers_in_declared_route_and_vector_order(self) -> None:
        # Given: independently retained BF16 and FP32 scalar destination words
        writer = _writer()
        expected = bytes.fromhex(
            "00000080803f803f813f823f80bf000001007f00800080000040807f"
            "00000000000000800000803f0000803f0100803f0200803f000080bf"
            "0000000001000000ffff7f00000080000000800000000040ffff7f7f0000807f"
        )

        # When: materialization copies bits without interpreting any floating-point source value
        row = scalar_row(writer, _ROOT)
        image = writer.bundle.snapshot()

        # Then: the original asset remains the input and every declared scalar answer is present
        source = (_ROOT / SCALAR_ASSET_PATH).read_bytes()
        digest = hashlib.sha256(source).hexdigest()
        assert row["input_sha256"] == digest
        assert row["comparison"] == {
            "kind": "exact_bytes",
            "expected_sha256": hashlib.sha256(expected).hexdigest(),
        }
        assert image[object_path_for_sha256(digest)] == source
        assert image[object_path_for_sha256(hashlib.sha256(expected).hexdigest())] == expected

    @pytest.mark.parametrize(
        "fault",
        ["missing", "directory", "symlink", "digest", "length"],
        ids=("missing", "directory", "symlink", "digest", "length"),
    )
    def should_refuse_unavailable_or_changed_independent_source_bytes(
        self,
        tmp_path: Path,
        fault: str,
    ) -> None:
        # Given: a valid source identity with exactly one path or content-identity defect
        path = tmp_path / "fixture"
        payload = b"retained expected bytes"
        count = len(payload)
        digest = hashlib.sha256(payload).hexdigest()
        if fault == "directory":
            path.mkdir()
        elif fault == "symlink":
            path.symlink_to(tmp_path / "absent")
        elif fault != "missing":
            path.write_bytes(payload)
        if fault == "digest":
            digest = "0" * 64
        if fault == "length":
            count += 1
        message = (
            "selftest fixture identity mismatch: fixture"
            if fault in {"digest", "length"}
            else "selftest fixture is not a regular file: fixture"
        )

        # When: generation authenticates the source before extracting expected values
        # Then: no changed or unauthenticated fixture bytes can be used as expected answers
        with pytest.raises(CanonicalReferenceError, match=f"^{message}$"):
            authenticated_fixture_bytes(tmp_path, "fixture", count, digest)
