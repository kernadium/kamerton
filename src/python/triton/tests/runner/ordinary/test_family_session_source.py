"""The retained session carrier is checked in full, not trusted from environment text."""

import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import rfc8785
from kamerton_canonical.configuration.codec import canonical_bytes
from kamerton_canonical.runner.protocol.consumed_versions import ConsumedVersions
from kamerton_python_shared import source_identity
from kamerton_python_shared.source_identity import (
    ProducerFactsCollector,
    committed_sources,
    git_output,
    operative_decision_payload,
    producer_source_metadata,
    python_runtime_package_versions,
    require_declared_project_imports,
    require_fixture_generation_versions,
)


def _source_fixture(monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    versions = ConsumedVersions(
        spec_versions=(("graph", "graph-v1"),),
        file_format_versions=(("tensorpack", "tensorpack-v1"),),
        protocol_versions=(("engine", "engine-v1"),),
    )
    source = {"commit": None, "tree": "a" * 40, "roots": ["src/python/triton/src"]}
    monkeypatch.setattr(
        source_identity, "producer_source_metadata", lambda *_args: (source, versions)
    )
    monkeypatch.setattr(source_identity, "producer_source_paths", lambda *_args: ("source.py",))
    monkeypatch.setattr(source_identity, "git_output", lambda *_args: "sha1")
    return {
        "source_commit": None,
        "source_tree": "a" * 40,
        "source_object_format": "sha1",
        "source_input_paths": ["source.py"],
        **versions.document(),
    }


def _retain_carrier(
    directory: Path, monkeypatch: pytest.MonkeyPatch, document: dict[str, object]
) -> None:
    payload = canonical_bytes(document)
    (directory / "source-binding.json").write_bytes(payload)
    monkeypatch.setenv(
        "KAMERTON_SOURCE_BINDING_REFERENCE",
        rfc8785.dumps(
            {
                "path": "source-binding.json",
                "byte_count": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        ).decode(),
    )


class WhenSessionSourceIsAdmitted:
    def should_return_the_complete_actual_carrier(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: A real retained carrier matching independently supplied source facts.
        document = _source_fixture(monkeypatch)
        _retain_carrier(tmp_path, monkeypatch, document)
        # When: The shared owner checks the locator, actual file and full source projection.
        observed = source_identity.authenticate_session_source(
            tmp_path, "python_triton", ("src/python/triton/src",), tmp_path
        )
        # Then: READY receives the complete source carrier, not a versions-only substitute.
        assert observed == document

    @pytest.mark.parametrize(
        "field, replacement",
        (
            pytest.param("source_commit", "b" * 40, id="changed-public-commit"),
            pytest.param("source_tree", "b" * 40, id="changed-input-tree"),
            pytest.param("source_object_format", "sha256", id="changed-object-format"),
            pytest.param("source_input_paths", ["different.py"], id="changed-read-set"),
            pytest.param("spec_versions", {"graph": "graph-v2"}, id="changed-spec-meaning"),
            pytest.param("file_format_versions", {}, id="missing-format-meaning"),
            pytest.param("protocol_versions", {}, id="missing-protocol-meaning"),
            pytest.param("extra", "not-source", id="extra-carrier-field"),
        ),
    )
    def should_refuse_a_self_consistent_but_false_carrier(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str, replacement: object
    ) -> None:
        # Given: A mutated source claim whose byte count and digest genuinely match its file.
        document = _source_fixture(monkeypatch)
        document[field] = replacement
        _retain_carrier(tmp_path, monkeypatch, document)
        # When: The full carrier is compared with actual independently obtained source facts.
        # Then: Retained claims cannot replace source authority even with matching hashes.
        with pytest.raises(RuntimeError, match="actual consumed source"):
            source_identity.authenticate_session_source(
                tmp_path, "python_triton", ("src/python/triton/src",), tmp_path
            )

    @pytest.mark.parametrize(
        "fault",
        (
            pytest.param("missing", id="missing-reference"),
            pytest.param("digest", id="changed-payload"),
            pytest.param("symlink", id="linked-carrier"),
            pytest.param("boolean", id="boolean-byte-count"),
        ),
    )
    def should_refuse_missing_or_substituted_carrier_bytes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
    ) -> None:
        # Given: A valid source fixture with one adjacent locator or physical file fault.
        document = _source_fixture(monkeypatch)
        _retain_carrier(tmp_path, monkeypatch, document)
        carrier = tmp_path / "source-binding.json"
        if fault == "missing":
            monkeypatch.delenv("KAMERTON_SOURCE_BINDING_REFERENCE")
        elif fault == "digest":
            carrier.write_bytes(carrier.read_bytes().replace(b"graph-v1", b"graph-v2"))
        elif fault == "symlink":
            carrier.rename(tmp_path / "original.json")
            carrier.symlink_to("original.json")
        else:
            reference = json.loads(os.environ["KAMERTON_SOURCE_BINDING_REFERENCE"])
            reference["byte_count"] = True
            monkeypatch.setenv(
                "KAMERTON_SOURCE_BINDING_REFERENCE", rfc8785.dumps(reference).decode()
            )
        # When: Source authentication must resolve the actual bounded regular carrier.
        # Then: No source fallback or READY can be fabricated from the locator.
        with pytest.raises((RuntimeError, OSError)):
            source_identity.authenticate_session_source(
                tmp_path, "python_triton", ("src/python/triton/src",), tmp_path
            )

    def should_refuse_collector_and_layout_faults_when_checked(self, tmp_path: Path) -> None:
        # Given: mock collector and malformed layout files under tmp_path.
        collector: ProducerFactsCollector[dict[str, object]] = ProducerFactsCollector(
            import_guard=lambda _root: None,
            paths=lambda _root: ("a.py",),
            sources=lambda _root, _locks: ("a" * 40, {}),
            git=lambda _root, _args: "b" * 40,
            native_parts=lambda _p: {
                "implementation": {"engine_id": "python_triton"},
                "toolchain": {},
                "dependency_locks": {},
                "build_artifacts": {},
            },
            construct=lambda prod, _vers: prod,
            lock_paths=("missing.lock",),
        )
        # When: exercising missing locks, bad engine identity, tree drift, and bad layout files.
        with pytest.raises(RuntimeError, match="omits an executed dependency lock"):
            collector.collect(tmp_path, ("src/python/triton/src",))
        bad_impl = ProducerFactsCollector(
            import_guard=lambda _root: None,
            paths=lambda _root: ("a.lock",),
            sources=lambda _root, _locks: ("a" * 40, {}),
            git=lambda _root, _args: "b" * 40,
            native_parts=lambda _p: {"implementation": "bad"},
            construct=lambda prod, _vers: prod,
            lock_paths=("a.lock",),
        )
        with pytest.raises(RuntimeError, match="exact engine identity"):
            bad_impl.collect(tmp_path, ("src/python/triton/src",))
        versions = ConsumedVersions(spec_versions=(), file_format_versions=(), protocol_versions=())
        drifting = ProducerFactsCollector(
            import_guard=lambda _root: None,
            paths=lambda _root: ("a.lock",),
            sources=lambda _root, _locks: ("a" * 40, {}),
            git=lambda _root, _args: "b" * 40,
            native_parts=lambda _p: {
                "implementation": {"engine_id": "python_triton"},
                "toolchain": {},
                "dependency_locks": {},
                "build_artifacts": {},
            },
            construct=lambda prod, _vers: prod,
            lock_paths=("a.lock",),
        )
        # Then: tree drift and malformed package-layout declarations all fail closed.
        with (
            patch.object(
                source_identity,
                "producer_source_metadata",
                return_value=({"commit": None, "tree": "a" * 40, "roots": []}, versions),
            ),
            pytest.raises(RuntimeError, match="changed during source capture"),
        ):
            drifting.collect(tmp_path, ("src/python/triton/src",))
        with pytest.raises(RuntimeError, match="declaration is missing"):
            source_identity._producer_layout(tmp_path)
        layout_path = tmp_path / "spec/python-package-layout.json"
        layout_path.parent.mkdir(parents=True)
        layout_path.write_text("[]", encoding="utf-8")
        with pytest.raises(RuntimeError, match="must be an object"):
            source_identity._producer_layout(tmp_path)
        layout_path.write_text('{"consumed_inputs":{}}', encoding="utf-8")
        with pytest.raises(RuntimeError, match="declaration differs"):
            source_identity._producer_declaration(tmp_path, "python_triton")

    def should_refuse_untracked_and_source_claim_faults_when_checked(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: synthetic untracked input candidates and mismatched KAMERTON_SOURCE_* env claims.
        versions = ConsumedVersions(spec_versions=(), file_format_versions=(), protocol_versions=())
        fake_tree = SimpleNamespace(tree="c" * 40)
        # When: collecting producer source metadata under untracked files or mismatched env claims.
        # Then: untracked files and both source tree/commit claim mismatches fail closed.
        with (
            patch.object(source_identity, "producer_source_paths", return_value=("a.py",)),
            patch.object(
                source_identity,
                "untracked_input_candidates",
                return_value=("src/python/triton/src/untracked.py",),
            ),
            pytest.raises(RuntimeError, match="untracked or ignored"),
        ):
            producer_source_metadata(tmp_path, "python_triton", ("src/python/triton/src",))
        with (
            patch.object(source_identity, "producer_source_paths", return_value=("a.py",)),
            patch.object(source_identity, "untracked_input_candidates", return_value=()),
            patch.object(source_identity, "verified_input_tree", return_value=fake_tree),
            patch.object(source_identity, "_producer_declaration", return_value={}),
            patch.object(source_identity, "project_consumed_versions", return_value={}),
            patch.object(source_identity, "consumed_versions_from_document", return_value=versions),
        ):
            monkeypatch.setenv("KAMERTON_SOURCE_TREE", "d" * 40)
            with pytest.raises(RuntimeError, match="source claim differs"):
                producer_source_metadata(tmp_path, "python_triton", ("src/python/triton/src",))
            monkeypatch.delenv("KAMERTON_SOURCE_TREE")
            monkeypatch.setenv("KAMERTON_SOURCE_COMMIT", "e" * 40)
            with (
                patch.object(
                    source_identity,
                    "verified_input_tree",
                    side_effect=[fake_tree, SimpleNamespace(tree="f" * 40)],
                ),
                pytest.raises(RuntimeError, match="explicit public source differs"),
            ):
                producer_source_metadata(tmp_path, "python_triton", ("src/python/triton/src",))
            monkeypatch.delenv("KAMERTON_SOURCE_COMMIT")

    def should_refuse_import_runtime_committed_source_and_version_faults_when_checked(
        self, tmp_path: Path
    ) -> None:
        # Given: synthetic module imports, package metadata, and committed-source failure cases.
        undeclared = tmp_path / "src/python/triton/src/late.py"
        undeclared.parent.mkdir(parents=True)
        undeclared.write_text("", encoding="utf-8")
        # When: checking undeclared imports, missing/wrong runtime, git failures, and versions.
        with (
            patch.dict(sys.modules, {"_late_test_mod": SimpleNamespace(__file__=str(undeclared))}),
            pytest.raises(RuntimeError, match="undeclared project input"),
        ):
            require_declared_project_imports(tmp_path, (), ("src/python/triton/src",))
        with (
            patch.object(
                importlib.metadata,
                "version",
                side_effect=importlib.metadata.PackageNotFoundError("missing"),
            ),
            pytest.raises(RuntimeError, match="metadata is unavailable"),
        ):
            python_runtime_package_versions(("missing-pkg",))
        with (
            patch.object(platform, "python_implementation", return_value="PyPy"),
            pytest.raises(RuntimeError, match=r"CPython 3\.14"),
        ):
            python_runtime_package_versions(())
        with (
            patch.object(
                subprocess,
                "run",
                side_effect=subprocess.CalledProcessError(1, ["git"]),
            ),
            pytest.raises(RuntimeError, match="Git identity is unavailable"),
        ):
            git_output(tmp_path, ["rev-parse", "HEAD"])
        with (
            patch.object(
                subprocess,
                "run",
                side_effect=subprocess.CalledProcessError(1, ["git"]),
            ),
            pytest.raises(RuntimeError, match="absent from its commit"),
        ):
            source_identity._committed_blob(tmp_path, "a" * 40, "x.py")
        with (
            patch.object(source_identity, "git_output", return_value="not-a-sha"),
            pytest.raises(RuntimeError, match="lowercase 40-hex"),
        ):
            committed_sources(tmp_path, ("x.py",))
        with (
            patch.object(source_identity, "git_output", return_value="a" * 40),
            pytest.raises(RuntimeError, match="canonical and relative"),
        ):
            committed_sources(tmp_path, ("../escape.py",))
        with (
            patch.object(source_identity, "git_output", return_value="a" * 40),
            pytest.raises(RuntimeError, match="regular committed file"),
        ):
            committed_sources(tmp_path, ("missing.py",))
        # Then: operative decision boundary and fixture generation version drift also fail closed.
        with pytest.raises(RuntimeError, match="outside the operative pre-golden set"):
            operative_decision_payload(tmp_path, "UNKNOWN-999")
        versions = ConsumedVersions(
            spec_versions=(("graph", "graph-v1"),),
            file_format_versions=(),
            protocol_versions=(),
        )
        with (
            patch.object(
                source_identity,
                "producer_source_metadata",
                return_value=({"commit": None, "tree": "a" * 40, "roots": []}, versions),
            ),
            pytest.raises(ValueError, match="consumed semantic versions"),
        ):
            require_fixture_generation_versions(
                tmp_path, "python_triton", ("src/python/triton/src",), {"spec_versions": {}}
            )
