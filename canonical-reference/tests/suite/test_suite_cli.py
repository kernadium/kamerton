"""Focused CLI publication, check-mode, locator, and replay-refusal checks."""

import runpy
import sys
from pathlib import Path
from typing import cast

import pytest
from pytest import CaptureFixture, MonkeyPatch

import kamerton_canonical.runner.suite.suite_cli as suite_cli_module
from kamerton_canonical.runner.artifacts.content_store import ContentAddressedBundle
from kamerton_canonical.runner.protocol.artifact_identity import (
    SUITE_MANIFEST_CONTRACT,
    ArtifactProvenance,
    ArtifactReference,
    GenerationIdentity,
    SuiteManifest,
)
from kamerton_canonical.runner.suite.suite_authority import RuntimeAttestationArtifact
from kamerton_canonical.runner.suite.suite_generation import GeneratedSuite

_REVISION = "1" * 40
_TWO_REPLAYS_PER_RUN = 2
_FAILURE_EXIT = 2
_MAIN_EXIT = 7


def _generated(payload: bytes) -> GeneratedSuite:
    bundle = ContentAddressedBundle()
    identity = bundle.add_object(payload)
    reference = ArtifactReference(
        role="suite_manifest",
        path=identity.path,
        contract_id=SUITE_MANIFEST_CONTRACT,
        media_type="application/json",
        byte_count=str(identity.byte_count),
        sha256=identity.sha256,
        provenance=ArtifactProvenance(
            producer_id="suite_test_generator",
            input_sha256=(),
            input_files=("spec/assets/consumed-versions.json",),
        ),
    )
    return GeneratedSuite(
        generation_identity=cast(GenerationIdentity, object()),
        bundle=bundle,
        suite_manifest=cast(SuiteManifest, object()),
        suite_reference=reference,
        emission_order=(reference.path,),
    )


def _patch_attestation(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setattr(
        suite_cli_module,
        "capture_runtime_attestation",
        lambda: cast(RuntimeAttestationArtifact, object()),
    )
    monkeypatch.setattr(
        suite_cli_module,
        "encode_runtime_attestation",
        lambda _: b"authenticated-runtime-wrapper",
    )


class WhenTheSuiteCliPublishesAndChecks:
    def should_print_the_authenticated_content_locator(
        self,
        tmp_path: Path,
        monkeypatch: MonkeyPatch,
        capsys: CaptureFixture[str],
    ) -> None:
        # Given: a deterministic suite generator and publication destination
        _patch_attestation(monkeypatch)
        expected = _generated(b"suite-root-object")
        calls: list[tuple[Path, str | None, bytes]] = []

        def generate(
            *,
            source_root: Path,
            reference_revision: str | None,
            runtime_attestation_payload: bytes,
        ) -> GeneratedSuite:
            calls.append((source_root, reference_revision, runtime_attestation_payload))
            return expected

        monkeypatch.setattr(suite_cli_module, "generate_authenticated_suite", generate)
        output = tmp_path / "bundle"
        common = [
            "--output",
            str(output),
            "--source-root",
            str(tmp_path),
            "--reference-revision",
            _REVISION,
        ]

        # When: publication and check mode independently replay the suite
        assert suite_cli_module.run(common) == 0
        published = capsys.readouterr()
        assert suite_cli_module.run([*common, "--check"]) == 0
        checked = capsys.readouterr()

        # Then: both expose the same authenticated locator and publication is complete
        locator = (
            f"suite_manifest path={expected.suite_reference.path} "
            f"byte_count={expected.suite_reference.byte_count} "
            f"sha256={expected.suite_reference.sha256}\n"
        )
        assert published.out == locator
        assert checked.out == locator
        assert published.err == checked.err == ""
        assert len(calls) == _TWO_REPLAYS_PER_RUN * 2
        assert all(call[1:] == (_REVISION, b"authenticated-runtime-wrapper") for call in calls)
        assert expected.suite_reference.path in {
            path.relative_to(output).as_posix() for path in output.rglob("*") if path.is_file()
        }


class WhenScratchReplayDiverges:
    def should_refuse_before_publishing(
        self,
        tmp_path: Path,
        monkeypatch: MonkeyPatch,
        capsys: CaptureFixture[str],
    ) -> None:
        # Given: two scratch generations with different suite roots
        _patch_attestation(monkeypatch)
        generated = iter((_generated(b"first-suite"), _generated(b"second-suite")))
        monkeypatch.setattr(
            suite_cli_module,
            "generate_authenticated_suite",
            lambda **_: next(generated),
        )
        output = tmp_path / "must-not-exist"

        # When: publication performs its byte-clean replay check
        result = suite_cli_module.run(["--output", str(output), "--reference-revision", _REVISION])

        # Then: it refuses without publishing any output
        captured = capsys.readouterr()
        assert result == _FAILURE_EXIT
        assert "not byte-clean" in captured.err
        assert captured.out == ""
        assert not output.exists()


class WhenTheSuiteCliBoundaryIsInspected:
    def should_resolve_the_final_repository_as_its_default_source_root(self) -> None:
        # Given: the installed suite CLI module in canonical-reference/src
        # When: its zero-configuration source root is resolved
        # Then: generation authority starts at the repository root, where spec/ and
        # canonical-reference/ live.
        assert suite_cli_module.default_source_root() == Path(__file__).resolve().parents[3]

    def should_translate_main_and_module_execution_to_process_exits(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        # Given: a direct main result and an isolated module help invocation
        monkeypatch.setattr(suite_cli_module, "run", lambda: _MAIN_EXIT)

        # When: the direct and __main__ entry points execute
        # Then: both use explicit process-exit semantics
        with pytest.raises(SystemExit) as direct:
            suite_cli_module.main()
        assert direct.value.code == _MAIN_EXIT

        monkeypatch.delitem(sys.modules, suite_cli_module.__name__)
        monkeypatch.setattr(sys, "argv", [suite_cli_module.__name__, "--help"])
        with pytest.raises(SystemExit) as isolated:
            runpy.run_module(suite_cli_module.__name__, run_name="__main__")
        assert isolated.value.code == 0
