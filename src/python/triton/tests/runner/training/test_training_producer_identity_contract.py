"""Host-only producer facts refuse source omissions and borrowed project imports."""

import hashlib
import importlib
import importlib.machinery
import importlib.metadata
from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest
from kamerton_python_shared.producer_records.torch_runtime import installed_device_packages
from kamerton_python_shared.source_identity import producer_source_metadata
from python_producer_source_test_support import VERSIONS_PATH, source_fixture
from python_producer_source_test_support import git as _git
from python_producer_versions_test_support import synthetic_producer_versions

from kamerton_triton.runner import _producer_identity as producer
from tests.architecture.canonical_closure_test_support import (
    CANONICAL_SOURCE_ROOT,
    ENGINE_SOURCE_ROOT,
    FAMILY_SOURCE_ROOT,
    fresh_modules,
)


def _fresh_source_origins(statement: str) -> None:
    """Check the actual engine import closure, without unrelated pytest module imports."""
    fresh_modules(
        "import pytest\n"
        "from kamerton_triton.runner import _producer_identity as producer\n"
        "producer._source_bindings.require_import_roots(producer._repository_root())\n" + statement,
        (ENGINE_SOURCE_ROOT, CANONICAL_SOURCE_ROOT, FAMILY_SOURCE_ROOT),
        ("kamerton_triton",),
    )


def _source_fixture(directory: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A tiny temporary Git fixture, not a claimed engine build or provenance substitute."""

    source_fixture(directory)
    monkeypatch.setattr(producer, "_repository_root", lambda: directory)
    monkeypatch.setattr(
        producer,
        "_producer_collector",
        replace(producer._producer_collector, import_guard=lambda _root: None),
    )
    monkeypatch.setattr(
        producer, "_toolchain", lambda: [{"name": "test-runtime", "version": "test-only"}]
    )


class WhenProducerFactsBindCommittedSources:
    def should_bind_the_numeric_family_leaf_and_refuse_its_foreign_origin(
        self, tmp_path: Path
    ) -> None:
        # Given: the actual local family namespace/module is bound by the existing source guard.
        # When: the numeric leaf's origin changes in that fresh actual engine closure.
        # Then: python_triton refuses it without admitting unrelated numerical test imports.
        _fresh_source_origins(
            "from kamerton_python_shared.initialization import values as family\n"
            f"family.__file__ = {str(tmp_path / 'initialization.py')!r}\n"
            "with pytest.raises(RuntimeError, match='unbound project source'):\n"
            "    producer._source_bindings.require_import_roots(producer._repository_root())\n"
        )

    def should_authenticate_the_real_committed_optimizer_namespace_without_importing_kernels(
        self,
    ) -> None:
        # Given: the actual implicit namespace needed by the optimizer's device source leaves
        # When: the actual engine closure authenticates its namespace and every search path.
        # Then: a real non-executable namespace needs no made-up file or global module clearing.
        _fresh_source_origins(
            "import importlib.machinery\n"
            "import kamerton_triton.optimizer.device_program as namespace\n"
            "assert namespace.__file__ is None\n"
            "assert type(namespace.__loader__) is importlib.machinery.NamespaceLoader\n"
            "producer._source_bindings.require_import_roots(producer._repository_root())\n"
        )

    @pytest.mark.parametrize(
        "mutation",
        (
            pytest.param("extended", id="extended"),
            pytest.param("foreign", id="foreign"),
            pytest.param("empty", id="empty"),
            pytest.param("non_string", id="non_string"),
            pytest.param("split_paths", id="split_paths"),
            pytest.param("loader", id="loader"),
            pytest.param("origin", id="origin"),
            pytest.param("name", id="name"),
        ),
    )
    def should_refuse_a_namespace_with_foreign_paths_or_non_namespace_identity(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str
    ) -> None:
        # Given: one actual namespace whose path/spec/loader identity is tampered with
        namespace = importlib.import_module("kamerton_triton.optimizer.device_program")
        spec = namespace.__spec__
        assert spec is not None
        owned = list(namespace.__path__)
        if mutation in {"extended", "foreign", "empty", "non_string", "split_paths"}:
            path_variants: dict[str, list[object]] = {
                "extended": [*owned, str(tmp_path)],
                "foreign": [str(tmp_path)],
                "empty": [],
                "non_string": [None],
                "split_paths": [*owned],
            }
            paths = path_variants[mutation]
            monkeypatch.setattr(namespace, "__path__", paths)
            if mutation != "split_paths":
                monkeypatch.setattr(spec, "submodule_search_locations", paths)
        elif mutation == "loader":
            monkeypatch.setattr(spec, "loader", object())
        elif mutation == "origin":
            monkeypatch.setattr(spec, "origin", "generated-runtime-code")
        else:
            monkeypatch.setattr(spec, "name", "unbound.namespace")
        # When: all imported project sources are authenticated through the existing boundary
        # Then: a missing __file__ never excuses foreign portions or executable loader identity
        with pytest.raises(RuntimeError, match="unbound project source"):
            producer._source_bindings.require_import_roots(producer._repository_root())

    def should_refuse_an_executable_module_whose_file_identity_is_removed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: an ordinary source-backed module falsely presented as having no source file
        monkeypatch.setattr(producer, "__file__", None)
        root = Path(__file__).resolve().parents[6]
        # When: the loaded module's SourceFileLoader is checked instead of accepting missing paths
        # Then: executable or generated modules cannot borrow namespace admission
        with pytest.raises(RuntimeError, match="unbound project source"):
            producer._source_bindings.require_import_roots(root)

    def should_measure_actual_consumed_tree_lock_and_semantic_versions(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: committed temporary bytes and explicitly substituted runtime facts
        _source_fixture(tmp_path, monkeypatch)
        # When: real committed-source authentication and identity derivation run
        facts = producer.producer_facts()
        # Then: exact consumed Git inputs, lock and named meanings determine the facts.
        assert facts.producer["implementation"] == {
            "projection_id": "python",
            "family_id": "python_triton",
            "engine_id": "python_triton",
            "registered": True,
        }
        assert facts.producer["source"] == {
            "commit": None,
            "tree": producer_source_metadata(tmp_path, "python_triton", producer._SOURCE_ROOTS)[0][
                "tree"
            ],
            "roots": sorted(producer._SOURCE_ROOTS),
        }
        dependency = cast(dict[str, object], facts.producer["dependency_locks"])
        assert dependency["files"] == [
            {
                "path": producer._LOCK_PATH,
                "sha256": hashlib.sha256((tmp_path / producer._LOCK_PATH).read_bytes()).hexdigest(),
            }
        ]
        assert dependency["absence_reason"] is None
        assert facts.consumed_versions == synthetic_producer_versions()
        assert facts.producer["source"]["tree"] != _git(tmp_path, "rev-parse", "HEAD^{tree}")

    @pytest.mark.parametrize(
        "mutation",
        ["dirty", "missing", "untracked", "lock", "versions"],
        ids=["dirty", "missing", "untracked", "lock", "versions"],
    )
    def should_refuse_missing_or_uncommitted_consumed_bytes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str
    ) -> None:
        # Given: one source, semantic resource or lock no longer matches the committed fixture.
        _source_fixture(tmp_path, monkeypatch)
        path = tmp_path / producer._SOURCE_ROOTS[0] / "fixture.py"
        if mutation == "missing":
            path.unlink()
        elif mutation == "untracked":
            path.with_name("extra.py").write_text("# omitted imported source\n")
        else:
            if mutation == "lock":
                path = tmp_path / producer._LOCK_PATH
            elif mutation == "versions":
                path = tmp_path / VERSIONS_PATH
            path.write_bytes(path.read_bytes() + b" ")
        # When: producer facts authenticate the consumed closure through Triton-owned evidence
        # Then: missing or changed bytes cannot be synthesized from HEAD
        with pytest.raises((RuntimeError, ValueError), match=r"producer source|consumed input"):
            producer.producer_facts()

    def should_reject_a_foreign_project_import_root(self, tmp_path: Path) -> None:
        # Given: the actual loaded packages are not owned by this foreign directory
        # When: the loaded project module origins are checked
        # Then: the producer refuses an unbound source claim
        with pytest.raises(RuntimeError, match="unbound project source"):
            producer._source_bindings.require_import_roots(tmp_path)

    def should_not_accept_missing_runtime_metadata(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Given: a required provider has no installed package metadata
        def missing(_name: str) -> str:
            raise importlib.metadata.PackageNotFoundError("required-provider")

        monkeypatch.setattr(importlib.metadata, "version", missing)
        # When: exact runtime/provider versions are requested
        # Then: missing facts cannot become a successful producer identity
        with pytest.raises(RuntimeError, match="metadata is unavailable"):
            producer._toolchain()


class _Distribution:
    """An installed distribution as importlib.metadata reports it: only its name is read."""

    def __init__(self, name: str) -> None:
        self.metadata = {"Name": name}


class WhenProducerFactsReadTheInstalledDeviceLibraries:
    @pytest.mark.parametrize(
        ("installed", "expected"),
        (
            pytest.param(
                ("torch", "amd_torch_device_gfx1151", "rocm-sdk-device-gfx1151"),
                ("amd-torch-device-gfx1151", "rocm-sdk-device-gfx1151"),
                id="this-machines-gpu",
            ),
            pytest.param(
                ("amd-torch-device-gfx942", "rocm-sdk-device-gfx942", "rocm-sdk-device-gfx1201"),
                ("amd-torch-device-gfx942", "rocm-sdk-device-gfx1201", "rocm-sdk-device-gfx942"),
                id="other-and-several-gpus",
            ),
        ),
    )
    def should_record_every_installed_device_library_when_any_gpu_is_targeted(
        self,
        monkeypatch: pytest.MonkeyPatch,
        installed: tuple[str, ...],
        expected: tuple[str, ...],
    ) -> None:
        # Given: the installed distributions of a runtime built for some set of GPUs
        monkeypatch.setattr(
            importlib.metadata, "distributions", lambda: [_Distribution(name) for name in installed]
        )
        # When: the producer reads its device libraries
        selected = installed_device_packages()
        # Then: every per-GPU library is recorded, whatever GPU it is for
        assert selected == expected

    def should_refuse_when_a_device_library_kind_is_missing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a runtime with Torch's device library but no ROCm SDK device library
        monkeypatch.setattr(
            importlib.metadata,
            "distributions",
            lambda: [_Distribution("torch"), _Distribution("amd-torch-device-gfx1151")],
        )
        # When: the producer reads its device libraries
        # Then: a partial ROCm runtime is refused, not recorded
        with pytest.raises(RuntimeError, match="no ROCm device library"):
            installed_device_packages()
