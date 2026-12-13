"""Python-family source attestation, distinct from protocol and numerics.

Engines retain their source-root, dependency, and producer admission decisions.
The existing225 Git primitives are exposed only by the designated canonical
metadata facade; no numerical implementation is borrowed by this projection.
"""

import hashlib
import importlib.machinery
import importlib.metadata
import json
import os
import platform
import re
import stat
import subprocess
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import rfc8785
from kamerton_canonical.runner.protocol.artifact_identity import PRE_GOLDEN_DECISION_IDS
from kamerton_canonical.runner.protocol.consumed_versions import (
    ConsumedVersions,
    consumed_versions_from_document,
)
from kamerton_canonical.runner.suite.generation_source import (
    project_consumed_versions,
    python_project_inputs,
    untracked_input_candidates,
    verified_input_tree,
)

_REVISION = re.compile(r"[0-9a-f]{40}\Z", flags=re.ASCII)
_SOURCE_PATH = re.compile(r"[A-Za-z0-9._/-]+\Z", flags=re.ASCII)


@dataclass(frozen=True, slots=True)
class ProducerSourceBindings:
    """Native source/lock selections joined by the one shared attestation mechanism."""

    native_package: str
    source_roots: tuple[str, str, str]
    lock_paths: tuple[str, ...]
    engine_id: str

    def paths(self, root: Path) -> tuple[str, ...]:
        return producer_source_paths(root, self.engine_id)

    def require_import_roots(self, root: Path) -> None:
        require_bound_project_imports(
            root, project_import_roots(root, self.native_package, self.source_roots)
        )
        require_declared_project_imports(root, self.paths(root), self.source_roots)


@dataclass(frozen=True, slots=True)
class ProducerFactsCollector[Facts]:
    import_guard: Callable[[Path], None]
    paths: Callable[[Path], tuple[str, ...]]
    sources: Callable[[Path, tuple[str, ...]], tuple[str, dict[str, bytes]]]
    git: Callable[[Path, list[str]], str]
    native_parts: Callable[[dict[str, bytes]], dict[str, object]]
    construct: Callable[[dict[str, object], ConsumedVersions], Facts]
    lock_paths: tuple[str, ...]

    def collect(
        self, root: Path, source_roots: tuple[str, ...], *, comparison_anchor: str | None = None
    ) -> Facts:
        """Bind actual committed/import/runtime facts, retaining native lock and provider rules."""

        self.import_guard(root)
        if not set(self.lock_paths).issubset(self.paths(root)):
            raise RuntimeError("producer source declaration omits an executed dependency lock")
        revision, payloads = self.sources(root, self.lock_paths)
        native = self.native_parts(payloads)
        implementation = native["implementation"]
        owner = _implementation_source_owner(root, implementation, comparison_anchor)
        source, versions = producer_source_metadata(root, owner, source_roots)
        if self.git(root, ["rev-parse", "HEAD^{commit}"]) != revision:
            raise RuntimeError("producer inputs changed during source capture")
        producer = {
            "implementation": implementation,
            "source": source,
            "toolchain": native["toolchain"],
            "dependency_locks": native["dependency_locks"],
            "build_artifacts": native["build_artifacts"],
        }
        return self.construct(producer, versions)


def _implementation_source_owner(root: Path, implementation: object, anchor: str | None) -> str:
    if type(implementation) is not dict:
        raise RuntimeError("producer implementation lacks its exact engine identity")
    if anchor is None:
        engine_id = implementation.get("engine_id")
        if type(engine_id) is str:
            return engine_id
        raise RuntimeError("producer implementation lacks its exact engine identity")
    anchors = _producer_layout(root).get("comparison_anchors")
    if (
        implementation
        != {"projection_id": "python", "family_id": anchor, "engine_id": None, "registered": False}
        or implementation["registered"] is not False
        or type(anchors) is not list
        or not any(type(row) is dict and row.get("anchor_id") == anchor for row in anchors)
    ):
        raise RuntimeError("producer implementation is not the declared comparison anchor")
    return anchor


def _producer_layout(root: Path) -> dict[str, object]:
    path = root / "spec/python-package-layout.json"
    if path.is_symlink() or not path.is_file():
        raise RuntimeError("Python consumed-input declaration is missing")
    document = json.loads(path.read_bytes())
    if type(document) is not dict:
        raise RuntimeError("Python source layout must be an object")
    return document


def _producer_declaration(root: Path, engine_id: str) -> dict[str, object]:
    document = _producer_layout(root)
    declarations = document.get("consumed_inputs") if type(document) is dict else None
    declaration = declarations.get(engine_id) if type(declarations) is dict else None
    if type(declaration) is not dict or set(declaration) != {"versions_path", "version_keys"}:
        raise RuntimeError("Python consumed-input declaration differs")
    return declaration


def producer_source_paths(root: Path, engine_id: str) -> tuple[str, ...]:
    """Use the same owner discovery as live harness capture and retained-subset replay."""
    return python_project_inputs(root, engine_id, _producer_layout(root))


def producer_source_metadata(
    root: Path, engine_id: str, source_roots: tuple[str, ...]
) -> tuple[dict[str, object], ConsumedVersions]:
    """Capture actual input-tree identity; an environment locator never establishes proof."""
    paths = producer_source_paths(root, engine_id)
    if any(
        any(path.startswith(source + "/") for source in source_roots)
        for path in untracked_input_candidates(root)
    ):
        raise RuntimeError("producer source contains an untracked or ignored project input")
    captured = verified_input_tree(root, paths)
    declaration = _producer_declaration(root, engine_id)
    versions = consumed_versions_from_document(
        project_consumed_versions(root, paths, declaration, source_tree=captured.tree)
    )
    expected_tree = os.environ.get("KAMERTON_SOURCE_TREE")
    if expected_tree is not None and expected_tree != captured.tree:
        raise RuntimeError("source claim differs from the actual consumed-input tree")
    claimed_commit = os.environ.get("KAMERTON_SOURCE_COMMIT")
    if (
        claimed_commit is not None
        and verified_input_tree(root, paths, revision=claimed_commit, verify_worktree=False).tree
        != captured.tree
    ):
        raise RuntimeError("explicit public source differs from actual consumed inputs")
    return {
        "commit": claimed_commit,
        "tree": captured.tree,
        "roots": sorted(set(source_roots)),
    }, versions


def require_declared_project_imports(
    root: Path, paths: tuple[str, ...], source_roots: tuple[str, ...]
) -> None:
    """Refuse a late loaded project module absent from its declared actual input closure."""
    selected = frozenset(paths)
    roots = tuple(root / name for name in source_roots)
    for module in tuple(sys.modules.values()):
        origin = getattr(module, "__file__", None)
        if not isinstance(origin, str):
            continue
        path = Path(origin).resolve()
        if any(path.is_relative_to(source) for source in roots):
            relative = path.relative_to(root).as_posix()
            if relative not in selected:
                raise RuntimeError(f"producer imported an undeclared project input: {relative}")


def python_runtime_package_versions(packages: tuple[str, ...]) -> dict[str, str]:
    """Read measured package/host facts; engines independently check their executed provider."""

    try:
        versions = {name: importlib.metadata.version(name) for name in packages}
    except importlib.metadata.PackageNotFoundError as error:
        raise RuntimeError("producer runtime/provider metadata is unavailable") from error
    if platform.python_implementation() != "CPython" or sys.version_info[:2] != (3, 14):
        raise RuntimeError("producer requires the existing CPython 3.14 runtime")
    return versions


def git_output(root: Path, arguments: list[str]) -> str:
    try:
        result = subprocess.run(
            ["git", "--no-optional-locks", "--no-replace-objects", "-C", str(root), *arguments],
            check=True,
            capture_output=True,
            text=True,
            encoding="ascii",
            env={name: value for name, value in os.environ.items() if not name.startswith("GIT_")},
        )
    except subprocess.SubprocessError as error:
        raise RuntimeError("producer Git identity is unavailable") from error
    return result.stdout.strip()


def _committed_blob(root: Path, revision: str, relative: str) -> bytes:
    try:
        result = subprocess.run(
            [
                "git",
                "--no-optional-locks",
                "--no-replace-objects",
                "-C",
                str(root),
                "cat-file",
                "blob",
                f"{revision}:{relative}",
            ],
            check=True,
            capture_output=True,
            env={name: value for name, value in os.environ.items() if not name.startswith("GIT_")},
        )
    except subprocess.SubprocessError as error:
        raise RuntimeError(f"producer source is absent from its commit: {relative}") from error
    return result.stdout


def committed_sources(root: Path, paths: tuple[str, ...]) -> tuple[str, dict[str, bytes]]:
    """Read each consumed file once and admit it only when it equals its HEAD blob.

    This family-owned exact-byte check replaces borrowing a canonical generator verifier.
    """

    revision = git_output(root, ["rev-parse", "--verify", "HEAD^{commit}"])
    if _REVISION.fullmatch(revision) is None:
        raise RuntimeError("producer Git revision is not lowercase 40-hex")
    payloads: dict[str, bytes] = {}
    for relative in paths:
        parsed = PurePosixPath(relative)
        if (
            _SOURCE_PATH.fullmatch(relative) is None
            or parsed.is_absolute()
            or str(parsed) != relative
            or any(part in ("", ".", "..") for part in parsed.parts)
        ):
            raise RuntimeError(f"producer source path is not canonical and relative: {relative}")
        path = root / relative
        if path.is_symlink() or not path.is_file():
            raise RuntimeError(f"producer source is not a regular committed file: {relative}")
        payload = path.read_bytes()
        if _committed_blob(root, revision, relative) != payload:
            raise RuntimeError(f"producer source differs from its committed blob: {relative}")
        payloads[relative] = payload
    return revision, payloads


def project_import_roots(
    root: Path, native_package: str, source_roots: tuple[str, str, str]
) -> tuple[tuple[str, Path], ...]:
    """Project the existing native/family/reference package tuple; caller selects all roots."""

    reference_root, native_root, family_root = source_roots
    return (
        (native_package, root / native_root / native_package),
        ("kamerton_python_shared", root / family_root / "kamerton_python_shared"),
        ("kamerton_canonical", root / reference_root / "kamerton_canonical"),
    )


def require_bound_project_imports(root: Path, packages: tuple[tuple[str, Path], ...]) -> None:
    """Check actual imports against native-selected package roots, not candidate aliases."""

    for name, module in tuple(sys.modules.items()):
        expected = next(
            (
                package
                for package_name, package in packages
                if name == package_name or name.startswith(package_name + ".")
            ),
            None,
        )
        if expected is None:
            continue
        origin = getattr(module, "__file__", None)
        bound = (
            Path(origin).resolve().is_relative_to(expected)
            if isinstance(origin, str)
            else bound_namespace(root, expected, name, module)
        )
        if not bound:
            raise RuntimeError(f"producer imports an unbound project source: {name}")


def bound_namespace(root: Path, package: Path, name: str, module: object) -> bool:
    """Admit only a genuine non-executable namespace over its exact owned source directory."""

    spec = getattr(module, "__spec__", None)
    paths = getattr(module, "__path__", None)
    if (
        type(spec) is not importlib.machinery.ModuleSpec
        or getattr(module, "__file__", None) is not None
        or getattr(module, "__name__", None) != name
        or getattr(module, "__package__", None) != name
        or spec.name != name
        or spec.origin is not None
        or spec.has_location
        or type(spec.loader) is not importlib.machinery.NamespaceLoader
        or getattr(module, "__loader__", None) is not spec.loader
        or paths is not spec.submodule_search_locations
        or paths is None
    ):
        return False
    expected = package.joinpath(*name.split(".")[1:])
    locations = tuple(paths)
    if not locations or any(
        not isinstance(path, str) or Path(path).resolve() != expected or not Path(path).is_dir()
        for path in locations
    ):
        return False
    # The ordinary committed-source reader below authenticates every consumed file's bytes.
    # A directory with no tracked project source cannot supply a namespace identity.
    return bool(git_output(root, ["ls-files", "--", expected.relative_to(root).as_posix()]))


def operative_decision_payload(root: Path, decision_id: str) -> bytes:
    """Retain the existing exact committed-file check over the fixed decision set."""

    if decision_id not in PRE_GOLDEN_DECISION_IDS:
        raise RuntimeError(f"decision is outside the operative pre-golden set: {decision_id}")
    relative = f"spec/decisions/{decision_id}.json"
    _revision, payloads = committed_sources(root, (relative,))
    return payloads[relative]


def require_fixture_generation_versions(
    root: Path, engine_id: str, source_roots: tuple[str, ...], generation: Mapping[str, object]
) -> None:
    """Check actual-used meanings, not equality to historical rule or producer identities."""
    _source, versions = producer_source_metadata(root, engine_id, source_roots)
    for category, expected in versions.document().items():
        observed = generation.get(category)
        if not isinstance(observed, Mapping) or any(
            observed.get(key) != meaning for key, meaning in expected.items()
        ):
            raise ValueError("selftest generation differs from consumed semantic versions")


def authenticate_session_source(
    root: Path,
    engine_id: str,
    source_roots: tuple[str, ...],
    request_directory: Path,
) -> dict[str, object]:
    """Bind the complete retained carrier to actual committed Python inputs and meanings.

    The environment supplies only a locator and byte identity, never source authority.
    Missing proof is refused; the ordinary committed-source checks admit no mutable fallback.
    """
    # Contract: ordinary request/frame byte ceiling, shared with the retained carrier.
    maximum_bytes = 16 * 1024 * 1024
    encoded_reference = os.environ.get("KAMERTON_SOURCE_BINDING_REFERENCE")
    if encoded_reference is None or len(encoded_reference.encode("utf-8")) > maximum_bytes:
        raise RuntimeError("ordinary session requires its retained source binding reference")
    reference = json.loads(encoded_reference)
    if (
        type(reference) is not dict
        or set(reference) != {"path", "byte_count", "sha256"}
        or rfc8785.dumps(reference) != encoded_reference.encode("utf-8")
        or reference["path"] != "source-binding.json"
        or type(reference["byte_count"]) is not int
        or not 1 <= reference["byte_count"] <= maximum_bytes
    ):
        raise RuntimeError("ordinary session source binding reference differs")
    descriptor = os.open(
        request_directory / "source-binding.json", os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW
    )
    with os.fdopen(descriptor, "rb") as stream:
        metadata = os.fstat(stream.fileno())
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_size != reference["byte_count"]:
            raise RuntimeError("ordinary session source carrier is not its bounded regular file")
        payload = stream.read(maximum_bytes + 1)
    if (
        len(payload) != reference["byte_count"]
        or hashlib.sha256(payload).hexdigest() != reference["sha256"]
    ):
        raise RuntimeError("ordinary session source carrier differs from its retained bytes")
    source, versions = producer_source_metadata(root, engine_id, source_roots)
    commit, tree = source["commit"], source["tree"]
    if (commit is not None and not isinstance(commit, str)) or not isinstance(tree, str):
        raise RuntimeError("ordinary session producer source has malformed commit/tree identities")
    expected: dict[str, str | list[str] | dict[str, str] | None] = {
        "source_commit": commit,
        "source_tree": tree,
        "source_object_format": git_output(root, ["rev-parse", "--show-object-format"]),
        "source_input_paths": list(producer_source_paths(root, engine_id)),
        **versions.document(),
    }
    if rfc8785.dumps(expected) != payload:
        raise RuntimeError("ordinary session carrier differs from actual consumed source")
    return dict(expected)


__all__ = [
    "authenticate_session_source",
    "bound_namespace",
    "committed_sources",
    "git_output",
    "operative_decision_payload",
    "project_import_roots",
    "require_bound_project_imports",
    "require_fixture_generation_versions",
]
