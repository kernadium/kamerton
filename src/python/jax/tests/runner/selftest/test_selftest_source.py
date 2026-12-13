"""Actual retained common-row execution and closed request/source custody, CPU only."""

import dataclasses
import json
from pathlib import Path
from typing import Never
from unittest.mock import patch

import pytest
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.runner.protocol.request_records import ParsedRequest
from kamerton_python_shared.selftest import case_sources as selftest_case_sources

from kamerton_jax.runner._ordinary_errors import OrdinaryRequestError
from kamerton_jax.runner.selftest import selftest_common
from kamerton_jax.runner.selftest.selftest_admission import admit_selftest_request
from kamerton_jax.runner.selftest.selftest_common import execute_prepared_common_selftests
from kamerton_jax.runner.selftest.selftest_fixtures import (
    BuildSelftestFixtures,
    load_build_selftest_fixtures,
)
from runner.capabilities.test_current_capability_observation import _capability_request


def _request(tmp_path: Path) -> ParsedRequest:
    return dataclasses.replace(_capability_request(tmp_path), verb="selftest", expected_outputs=())


class WhenPreparedSelftestAuthenticatesItsOrdinaryEnvelope:
    def should_admit_only_the_empty_existing_request_before_fixture_work(
        self, tmp_path: Path
    ) -> None:
        # Given: the existing actual JAX route and the closed selftest request shape.
        request = _request(tmp_path)
        # When: the prepared source admits the exact envelope without any SDK allocation.
        admit_selftest_request(request)
        # Then: the caller has no fixture, answer, output or substitution control.
        assert request.configuration_json == b"{}"
        assert (
            not request.inputs and not request.expected_outputs and not request.allow_substitution
        )

    @pytest.mark.parametrize(
        "field,value",
        (
            pytest.param("verb", "inspect", id="wrong-verb"),
            pytest.param("allow_substitution", True, id="route-substitution"),
            pytest.param("configuration_json", b'{"fixture":"invented"}', id="caller-fixture"),
        ),
    )
    def should_refuse_caller_selected_fixture_or_operation_fields(
        self, tmp_path: Path, field: str, value: object
    ) -> None:
        # Given: a valid envelope with one discriminating forbidden field replacement.
        request = _request(tmp_path)
        if field == "verb":
            assert type(value) is str
            request = dataclasses.replace(request, verb=value)
        elif field == "allow_substitution":
            assert type(value) is bool
            request = dataclasses.replace(request, allow_substitution=value)
        else:
            assert field == "configuration_json" and type(value) is bytes
            request = dataclasses.replace(request, configuration_json=value)
        # When: native admission sees the malformed public request.
        with pytest.raises(OrdinaryRequestError) as caught:
            admit_selftest_request(request)
        # Then: it is a request error, never fixture execution or partial selftest success.
        assert caught.value.exit_code == 2

    def should_refuse_before_resource_reads_when_the_request_selects_a_fixture(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a malformed request and a resource seam that must never execute.
        request = dataclasses.replace(_request(tmp_path), configuration_json=b'{"fixture":"other"}')

        def fixture_work_forbidden(*_arguments: object) -> Never:
            raise AssertionError("fixture work preceded closed request admission")

        monkeypatch.setattr(selftest_common, "load_build_selftest_fixtures", fixture_work_forbidden)
        # When: the real prepared executor joins request admission and retained fixtures.
        with pytest.raises(OrdinaryRequestError) as caught:
            execute_prepared_common_selftests(request, tmp_path)
        # Then: no common-only success, resource read or caller-provided fixture is consumed.
        assert caught.value.exit_code == 2


class WhenBuildOwnedCommonRowsActuallyExecute:
    def should_bind_consumed_meanings_when_the_retained_inventory_is_loaded(
        self, tmp_path: Path
    ) -> None:
        # Given: the native producer's consumed meanings, not the decision file's serialization.
        root = Path(__file__).resolve().parents[6]
        layout = json.loads((root / "spec/python-package-layout.json").read_bytes())
        declaration = layout["consumed_inputs"]["python_jax"]
        versions = json.loads((root / declaration["versions_path"]).read_bytes())
        # When: the actual loader selects and authenticates the retained inventory.
        fixtures = load_build_selftest_fixtures(root, _request(tmp_path).requested_execution)
        generation = fixtures.inventory["generation_identity"]
        # Then: all three semantic categories agree with the actual nonempty native read set.
        assert set(declaration["version_keys"]) == {
            "spec_versions",
            "file_format_versions",
            "protocol_versions",
        }
        for category, keys in declaration["version_keys"].items():
            assert keys
            assert {key: generation[category][key] for key in keys} == {
                key: versions[category][key] for key in keys
            }
        assert generation["input_files"]

    def should_reuse_the_closed_decode_when_the_shared_inventory_owner_is_supplied(
        self, tmp_path: Path
    ) -> None:
        # Given: one actual closed decode and its immutable source bytes.
        root = Path(__file__).resolve().parents[6]
        inventory = selftest_case_sources.read_selftest_inventory(root)
        execution = _request(tmp_path).requested_execution
        # When: the engine constructor receives that owner, a second decode is forbidden.
        with patch.object(
            selftest_case_sources,
            "decode_selftest_fixture_manifest",
            side_effect=AssertionError("the already-owned inventory was decoded twice"),
        ):
            fixtures = BuildSelftestFixtures(root, inventory, execution)
            exposed = fixtures.inventory
            exposed["generation_identity"]["generator_id"] = "caller mutation"
        # Then: shared construction retains bytes/route and publishes only fresh mutable views.
        assert fixtures.inventory_bytes is inventory.payload
        assert fixtures.execution == execution
        assert fixtures.inventory["generation_identity"]["generator_id"] != "caller mutation"

    def should_match_all_four_independently_retained_common_payloads(self, tmp_path: Path) -> None:
        # Given: the actual immutable build-owned inventory, not a synthetic golden substitute.
        root = Path(__file__).resolve().parents[6]
        # When: actual conversion, initialization and shared PRNG product mechanisms execute.
        results = execute_prepared_common_selftests(_request(tmp_path), root)
        # Then: each actual payload has its own observed identity; only these four rows are claimed.
        assert len(results) == 4
        assert all(row["verdict"] == "passed" for row in results)
        assert all(row["expected_identity"] == row["observed_identity"] for row in results)
        assert all(row["comparison_kind"] == "exact_bytes" for row in results)

    def should_refuse_payloads_outside_the_authenticated_build_inventory(
        self, tmp_path: Path
    ) -> None:
        # Given: the authentic inventory and a digest that names no retained member.
        root = Path(__file__).resolve().parents[6]
        fixtures = load_build_selftest_fixtures(root, _request(tmp_path).requested_execution)
        # When: the actual resource adapter resolves that foreign expected/input identity.
        with pytest.raises(OSError, match="unique authenticated inventory member"):
            fixtures.artifact("0" * 64)
        # Then: the unmodified authenticated inventory remains retained for future source work.
        assert fixtures.inventory_bytes

    def should_refuse_inventory_bytes_when_the_json_opening_byte_is_changed(
        self, tmp_path: Path
    ) -> None:
        # Given: authentic retained declarations with their opening JSON byte corrupted.
        root = Path(__file__).resolve().parents[6]
        fixtures = load_build_selftest_fixtures(root, _request(tmp_path).requested_execution)
        altered = bytes((fixtures.inventory_bytes[0] ^ 1,)) + fixtures.inventory_bytes[1:]
        # When: the raw-byte constructor independently validates the current inventory schema.
        with pytest.raises(
            CanonicalReferenceError,
            match="selftest fixture manifest JSON or field values are invalid",
        ):
            dataclasses.replace(fixtures, inventory_bytes=altered)
        # Then: the original build-owned declaration bytes remain unchanged.
        assert fixtures.inventory_bytes[0] != altered[0]

    def should_refuse_a_symlink_when_a_retained_payload_is_resolved(self, tmp_path: Path) -> None:
        # Given: a fresh test-owned resource tree with a foreign file at an authentic CAS name.
        root = Path(__file__).resolve().parents[6]
        fixtures = load_build_selftest_fixtures(root, _request(tmp_path).requested_execution)
        reference = fixtures.inventory["artifacts"][0]
        replacement = dataclasses.replace(fixtures, source_root=tmp_path)
        path = tmp_path / "tests/conformance/selftest-fixtures" / reference["path"]
        path.parent.mkdir(parents=True)
        target = tmp_path / "foreign-payload"
        target.write_bytes(b"not retained fixture bytes")
        path.symlink_to(target)
        # When: the actual artifact adapter authenticates the retained member path.
        with pytest.raises(OSError, match="escapes its build-owned resource directory"):
            replacement.artifact(reference["sha256"])
        # Then: nothing consumed, modified or removed the test-owned foreign data.
        assert target.read_bytes() == b"not retained fixture bytes"
