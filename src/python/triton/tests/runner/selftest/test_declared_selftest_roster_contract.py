"""The real shared fixture inventory is bound once to every finite python_triton execution route."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import pytest
import rfc8785
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.runner.protocol.protocol_records import decode_selftest_fixture_manifest
from kamerton_python_shared.selftest import case_sources as selftest_case_sources
from suite.fixture_rejection_test_support import rejected_fixture_manifest

from kamerton_triton.runner import _selftest_roster
from kamerton_triton.runner._registered_routes import REGISTERED_EXECUTION_ROUTES
from kamerton_triton.runner._selftest_roster import (
    SELFTEST_INVENTORY_PATH,
    build_selftest_roster_sha256,
    declared_selftest_roster,
)
from kamerton_triton.runner.capabilities.ordinary_capabilities import execute_capabilities
from tests.runner.capabilities.capability_test_support import (
    capabilities_request,
    install_capability_device_boundary,
)

_ROOT = Path(__file__).resolve().parents[6]


class WhenTheBuildOwnedRosterIsExpanded:
    def should_reuse_one_closed_decode_when_a_factory_passes_the_immutable_inventory(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: the real closed decoder observed without changing its validation or source bytes.
        decoder = decode_selftest_fixture_manifest
        decoded_payloads = []

        def observed(payload: bytes, *, expected_byte_count: int, expected_sha256: str) -> object:
            decoded_payloads.append(payload)
            return decoder(
                payload, expected_byte_count=expected_byte_count, expected_sha256=expected_sha256
            )

        monkeypatch.setattr(selftest_case_sources, "decode_selftest_fixture_manifest", observed)
        # When: a factory reads once, projects its roster and separately supplies raw bytes.
        inventory = selftest_case_sources.read_selftest_inventory(_ROOT)
        roster = declared_selftest_roster(inventory)
        assert decoded_payloads == [inventory.payload]
        raw_roster = declared_selftest_roster(inventory.payload)
        document = inventory.document
        document["artifacts"].clear()
        # Then: typed reuse never reparses, raw bytes validate, and views cannot mutate the owner.
        assert raw_roster == roster
        assert decoded_payloads == [inventory.payload, inventory.payload]
        assert inventory.document["artifacts"]

    def should_refuse_malformed_inventory_when_the_current_format_is_required(
        self,
    ) -> None:
        # Given: authored malformed bytes, not another repository asset's fingerprint.
        payload = b"authored-not-the-source-owned-inventory"

        # When: the actual closed manifest decoder receives the malformed resource.
        with pytest.raises(CanonicalReferenceError):
            declared_selftest_roster(payload)
        # Then: the bytes have not been normalized into an accepted inventory.
        assert payload == b"authored-not-the-source-owned-inventory"

    @pytest.mark.parametrize(
        "fault",
        [
            pytest.param("missing", id="missing-generator-inputs"),
            pytest.param("extra", id="unknown-generation-field"),
        ],
    )
    def should_refuse_invalid_generation_fields_when_the_manifest_is_decoded(
        self, fault: str
    ) -> None:
        # Given: the generated current inventory with one closed-schema defect.
        document = json.loads((_ROOT / SELFTEST_INVENTORY_PATH).read_bytes())
        generation = document["generation_identity"]
        assert isinstance(generation, dict)
        if fault == "missing":
            generation.pop("input_files")
        else:
            generation["unrecognized_input"] = "unexpected"
        # When: the engine-owned reader receives canonical bytes with that defect.
        # Then: schema validation rejects it without a static fingerprint comparison.
        with pytest.raises(CanonicalReferenceError, match="generation identity fields"):
            declared_selftest_roster(rfc8785.dumps(document))

    @pytest.mark.parametrize("fault", ("namespace", "generation"), ids=("namespace", "generation"))
    def should_refuse_unsupported_metadata_when_the_current_manifest_format_is_required(
        self,
        fault: str,
    ) -> None:
        # Given: authored rejected metadata, never a current numerical answer or archived bytes.
        payload = rejected_fixture_manifest("inventory", fault)
        message = (
            "identity or output encoding is unsupported"
            if fault == "namespace"
            else "generation identity fields"
        )
        # When: the byte gate succeeds and the current decoder inspects the metadata.
        # Then: namespace and generation rejection stay distinct without archived files.
        with pytest.raises(CanonicalReferenceError, match=message):
            declared_selftest_roster(payload)

    def should_retain_all_answers_and_every_route_when_the_shared_inventory_is_authenticated(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: the exact shared producer-selected inventory, not observed python_triton output
        payload = (_ROOT / SELFTEST_INVENTORY_PATH).read_bytes()
        inventory = json.loads(payload)
        monkeypatch.chdir(tmp_path)

        # When: the engine adds its source-declared routes and hashes the full canonical array
        encoded = declared_selftest_roster(payload)
        rows = json.loads(encoded)

        # Then: common answers and every ordered numerical template survive unchanged
        assert encoded == rfc8785.dumps(rows)
        assert len(REGISTERED_EXECUTION_ROUTES) == 12
        assert len(rows) == 4 + 2 * len(REGISTERED_EXECUTION_ROUTES)
        assert len({row["fixture_id"] for row in rows}) == len(rows)
        assert [row["fixture_id"] for row in rows] == sorted(row["fixture_id"] for row in rows)
        assert [row for row in rows if "__" not in row["fixture_id"]] == inventory["common_rows"]
        by_id = {row["fixture_id"]: row for row in rows}
        for route in REGISTERED_EXECUTION_ROUTES:
            execution = asdict(route)
            digest = hashlib.sha256(rfc8785.dumps(execution)).hexdigest()
            for template in inventory["route_templates"]:
                if template["numeric_mode"] == route.compute_dtype:
                    expected = template["row"]
                    identity = expected["fixture_id"] + "__" + digest
                    assert by_id[identity] == {
                        **expected,
                        "fixture_id": identity,
                        "comparison": {**expected["comparison"], "admitted_route": execution},
                    }
        assert build_selftest_roster_sha256() == hashlib.sha256(encoded).hexdigest()

    @pytest.mark.parametrize(
        "fault",
        ["missing", "corrupt", "oversize", "symlink"],
        ids=["missing", "corrupt", "oversize", "symlink"],
    )
    def should_fail_closed_without_a_capability_claim_when_the_build_resource_is_invalid(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
    ) -> None:
        # Given: a synthetic executable device but an unavailable or unauthenticated build resource
        install_capability_device_boundary(monkeypatch)
        resource = tmp_path / SELFTEST_INVENTORY_PATH
        resource.parent.mkdir(parents=True)
        if fault == "corrupt":
            payload = (_ROOT / SELFTEST_INVENTORY_PATH).read_bytes()
            resource.write_bytes(b"X" + payload[1:])
        elif fault == "oversize":
            resource.write_bytes((_ROOT / SELFTEST_INVENTORY_PATH).read_bytes() + b" ")
        elif fault == "symlink":
            resource.symlink_to(_ROOT / SELFTEST_INVENTORY_PATH)
        monkeypatch.setattr(
            _selftest_roster,
            "read_selftest_inventory",
            lambda _root: selftest_case_sources.read_selftest_inventory(tmp_path),
        )

        # When: the actual capabilities route attempts its complete four-field publication
        report = execute_capabilities(
            json.dumps(capabilities_request(tmp_path)).encode(),
            tmp_path,
            tmp_path / "outputs/report.json",
            request_file_name="request.json",
        )

        # Then: missing/malformed retained bytes use exit4 without success or a numerical verdict
        wire = json.loads((tmp_path / "outputs/report.json").read_bytes())
        assert (report.status, report.exit_code) == ("io_or_format_error", 4)
        assert wire["error"]["message"] == (
            "build-owned selftest inventory is unavailable or invalid"
        )
        assert report.capabilities is None and report.outputs == ()
        assert not (tmp_path / "outputs/capability_evidence.json").exists()
