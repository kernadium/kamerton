"""Focused filesystem regressions for cumulative engine source ownership."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from kamerton_quality.source_ownership import source_ownership
from kamerton_quality.source_ownership.source_ownership import (
    SourceOwnershipEntry,
    SourceOwnershipError,
    engine_source_owners,
    load_declared_source_ownership,
    load_source_ownership,
    owner_for_path,
)
from kamerton_quality.source_ownership.source_ownership_roots import source_patterns_for_root

from tools.quality.tests.rust_inputs.rust_shared_layout_fixture import _fixture


def _formatter_owner_fixture(root: Path, mojo: bool) -> tuple[Path, tuple[str, ...]]:
    _fixture(root, ("rust_cubecl", "rust_burn"))
    registry = root / "spec/source-ownership.json"
    entries = json.loads(registry.read_text())["entries"]
    _write_julia_owner_fixture(root)
    julia_entries = tuple(
        SourceOwnershipEntry(row["path"], row["owner"])
        for row in json.loads((root / "spec/julia-package-layout.json").read_text())[
            "source_ownership_entries"
        ]
    )
    engines = tuple(
        sorted(
            (
                "cpp_hip",
                "cpp_kokkos",
                "dotnet_educational",
                "dotnet_optimized",
                "julia",
                "python_triton",
                "rust_educational",
                "rust_cubecl",
                "rust_burn",
                *(("mojo",) if mojo else ()),
            )
        )
    )
    owners = {row["path"]: row["owner"] for row in entries}
    owners.update(engine_source_owners(engines, julia_entries))
    owners["src/rust/ryu-js-ffi/src"] = "shared"
    _write_declared_registry(
        root,
        tuple(
            SourceOwnershipEntry(path, owner)
            for path, owner in owners.items()
            if not path.startswith("tools/")
        ),
    )
    layout_path = root / "spec/rust-package-layout.json"
    layout = json.loads(layout_path.read_text())
    layout["crates"].append(
        {
            "crate_name": "kamerton-ryu-js-ffi",
            "manifest_path": "src/rust/ryu-js-ffi/Cargo.toml",
            "production_root": "src/rust/ryu-js-ffi/src",
            "owner": "shared",
        }
    )
    layout["crates"].sort(key=lambda row: row["crate_name"])
    layout_path.write_text(json.dumps(layout))
    crates = sorted(row["manifest_path"].split("/")[2] for row in layout["crates"])
    (root / "src/rust/Cargo.toml").write_text("[workspace]\nmembers=" + json.dumps(crates))
    for entry in load_declared_source_ownership(registry, engines):
        if entry.path.startswith("tools/"):
            continue
        target = root / entry.path
        if target.suffix in {".jl", ".cpp", ".in"}:
            target.parent.mkdir(parents=True, exist_ok=True)
        else:
            target.mkdir(parents=True, exist_ok=True)
            patterns = source_patterns_for_root(entry.path)
            if any(any(target.rglob(pattern)) for pattern in patterns):
                continue
            target /= patterns[0].replace("*", "fixture")
        if not target.exists():
            target.write_text("// actual source ownership fixture\n")
    return registry, engines


@pytest.mark.parametrize("mojo", [False, True], ids=["nine-engines", "ten-engines"])
@pytest.mark.parametrize(
    "mutation",
    ["none", "missing-root", "wrong-owner", "layout-owner", "workspace", "symlink"],
    ids=["shared-formatter", "missing-root", "wrong-owner", "layout-owner", "workspace", "symlink"],
)
def test_should_bind_shared_formatter_when_authenticated_rust_layout_selects_it(
    tmp_path: Path, mojo: bool, mutation: str
) -> None:
    # Given: Both admitted cuts retain the exact shared formatter in the twelve-crate Rust layout.
    registry, engines = _formatter_owner_fixture(tmp_path, mojo)
    declared = json.loads(registry.read_text())
    row = next(row for row in declared["entries"] if row["path"] == "src/rust/ryu-js-ffi/src")
    layout_path = tmp_path / "spec/rust-package-layout.json"
    if mutation == "missing-root":
        declared["entries"].remove(row)
    elif mutation == "wrong-owner":
        row["owner"] = "engine:rust_burn"
    elif mutation == "layout-owner":
        layout = json.loads(layout_path.read_text())
        next(row for row in layout["crates"] if row["crate_name"] == "kamerton-ryu-js-ffi")[
            "owner"
        ] = "engine:rust_burn"
        layout_path.write_text(json.dumps(layout))
    elif mutation == "workspace":
        (tmp_path / "src/rust/Cargo.toml").write_text('[workspace]\nmembers=["educational"]')
    elif mutation == "symlink":
        layout_path.rename(layout_path.with_suffix(".retained"))
        layout_path.symlink_to(layout_path.with_suffix(".retained").name)
    registry.write_text(json.dumps(declared))

    # When: Existing source-owner loading authenticates the layout and exact declared owners.
    def operation() -> tuple[SourceOwnershipEntry, ...]:
        return load_source_ownership(registry, engines)

    # Then: Mojo presence never selects formatter ownership; adjacent authentication drift refuses.
    assert len(engines) == (10 if mojo else 9)
    if mutation == "none":
        assert owner_for_path("src/rust/ryu-js-ffi/src/lib.rs", operation()) == "shared"
    else:
        with pytest.raises(SourceOwnershipError, match="OWN104"):
            operation()


def _materialize_sources(
    root: Path, engine_ids: tuple[str, ...], mojo_suffix: str = ".mojo"
) -> tuple[SourceOwnershipEntry, ...]:
    owners = engine_source_owners(engine_ids)
    for relative in owners:
        directory = root / relative
        directory.mkdir(parents=True, exist_ok=True)
        if relative.startswith("src/mojo/"):
            suffix = ".mojo"
        elif relative == "src/mojo":
            suffix = mojo_suffix
        elif relative.startswith("src/rust/"):
            suffix = ".rs"
        else:
            suffix = ".cpp"
        (directory / f"fixture{suffix}").write_text("// fixture\n", encoding="utf-8")
    return tuple(SourceOwnershipEntry(path, owner) for path, owner in owners.items())


def _write_declared_registry(root: Path, entries: tuple[SourceOwnershipEntry, ...]) -> None:
    rows = [
        {"path": f"tools/{path}", "owner": "shared"}
        for path in (
            "quality/src/kamerton_quality",
            "test-harness/src/kamerton_benchmark",
            "test-harness/src/kamerton_smoke",
        )
    ]
    rows.extend({"path": entry.path, "owner": entry.owner} for entry in entries)
    registry = root / "spec/source-ownership.json"
    registry.parent.mkdir(parents=True, exist_ok=True)
    registry.write_text(
        json.dumps(
            {
                "entries": sorted(rows, key=lambda row: row["path"]),
                "ownership_model": "longest_prefix",
                "revision": 1,
            }
        ),
        encoding="utf-8",
    )


def _inject_actual_owner(
    monkeypatch: pytest.MonkeyPatch, prefix: str, owner: str = "shared"
) -> None:
    monkeypatch.setattr(
        source_ownership,
        "owner_for_path",
        lambda relative, entries: (
            owner
            if relative.startswith(prefix)
            and any(entry.path.startswith("tools/") for entry in entries)
            else owner_for_path(relative, entries)
        ),
    )


def _julia_layout_rows(entries: list[dict[str, str]], mutation: str) -> list[dict[str, str]]:
    selected_entries = [dict(entry) for entry in entries]
    if mutation == "unsorted":
        selected_entries.reverse()
    elif mutation == "duplicate":
        selected_entries.insert(1, dict(selected_entries[0]))
    elif mutation in ("outside", "prefix-escape"):
        selected_entries[0]["path"] = {
            "outside": "src/julia/other",
            "prefix-escape": "src/julia/KamertonOther",
        }[mutation]
        selected_entries.sort(key=lambda entry: entry["path"])
    elif mutation == "bad-owner":
        selected_entries[0]["owner"] = "engine:unregistered"
    elif mutation == "all-shared":
        for row in selected_entries:
            row["owner"] = "shared"
    elif mutation == "no-package-root":
        selected_entries.pop(0)
    return selected_entries


def _write_julia_owner_fixture(root: Path, mutation: str = "none") -> Path:
    entries = [
        {"owner": "shared", "path": "src/julia/Kamerton"},
        {"owner": "shared", "path": "src/julia/Kamerton/bin/entry.in"},
        {"owner": "engine:julia", "path": "src/julia/Kamerton/deps/target.cpp"},
        {"owner": "engine:julia", "path": "src/julia/Kamerton/src/dense.jl"},
    ]
    for entry in entries[1:]:
        source = root / entry["path"]
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text("// declaration fixture\n")
    _write_declared_registry(
        root, tuple(SourceOwnershipEntry(entry["path"], entry["owner"]) for entry in entries)
    )
    directory = root / "spec"
    layout = directory / "julia-package-layout.json"
    layout.write_text(
        json.dumps({"source_ownership_entries": _julia_layout_rows(entries, mutation)})
    )
    decision = directory / "decisions/ARCH-001.json"
    decision.parent.mkdir()
    decision.write_text(
        json.dumps(
            {
                "normative_value": {
                    "architecture_conformance_artifacts": [
                        {"path": "spec/julia-package-layout.json", "projection_id": "julia"}
                    ]
                    if mutation != "designation"
                    else []
                }
            }
        )
    )
    if mutation == "missing":
        layout.unlink()
    elif mutation == "symlink":
        layout.rename(directory / "retained-layout.json")
        layout.symlink_to("retained-layout.json")
    elif mutation == "strict-json":
        layout.write_text('{"source_ownership_entries":[],"source_ownership_entries":[]}')
    elif mutation == "rows":
        layout.write_text('{"source_ownership_entries":{}}')
    return directory / "source-ownership.json"


def test_should_admit_julia_file_owners_when_layout_is_designated(tmp_path: Path) -> None:
    # Given: Real .jl/.cpp/exact-support files under the ARCH-designated ownership record.
    registry = _write_julia_owner_fixture(tmp_path)
    # When: Both ordinary ownership and cumulative actual-source provenance run.
    entries = load_source_ownership(registry, ("julia",))
    # Then: Native and bridge ownership retain exact file-prefix resolution.
    assert owner_for_path("src/julia/Kamerton/src/dense.jl", entries) == "engine:julia"
    assert owner_for_path("src/julia/Kamerton/deps/target.cpp", entries) == "engine:julia"
    assert owner_for_path("src/julia/Kamerton/bin/entry.in", entries) == "shared"


@pytest.mark.parametrize(
    ("mutation", "reason"),
    (
        pytest.param("designation", "not designated", id="missing-designation"),
        pytest.param("missing", "not regular", id="missing-layout"),
        pytest.param("symlink", "not regular", id="symlink-layout"),
        pytest.param("strict-json", "not strict JSON", id="duplicate-json-field"),
        pytest.param("rows", "ownership is missing", id="non-list-rows"),
        pytest.param("unsorted", "not unique and sorted", id="unsorted-owners"),
        pytest.param("duplicate", "not unique and sorted", id="duplicate-owner"),
        pytest.param("outside", "exceeds its package", id="foreign-root"),
        pytest.param("prefix-escape", "exceeds its package", id="package-prefix-escape"),
        pytest.param("bad-owner", "invalid source owner", id="unregistered-owner"),
        pytest.param("all-shared", "no engine-owned source", id="all-sources-hidden-as-shared"),
        pytest.param("no-package-root", "shared package root", id="missing-shared-denominator"),
    ),
)
def test_should_refuse_julia_owner_input_when_designated_record_is_invalid(
    tmp_path: Path, mutation: str, reason: str
) -> None:
    # Given: A real declared registry with one malformed designated ownership input.
    registry = _write_julia_owner_fixture(tmp_path, mutation)
    # When: The actual source-ownership facade authenticates the designated record.
    # Then: Existing typed refusal remains specific, never an omitted source denominator.
    with pytest.raises(SourceOwnershipError, match=reason):
        load_source_ownership(registry, ("julia",))


def test_should_refuse_julia_file_when_declared_owner_differs_from_layout(tmp_path: Path) -> None:
    # Given: A valid designated layout and a corrupted declared native-file owner.
    registry = _write_julia_owner_fixture(tmp_path)
    document = json.loads(registry.read_text())
    next(row for row in document["entries"] if row["path"].endswith("dense.jl"))["owner"] = "shared"
    registry.write_text(json.dumps(document))
    # When: Cumulative actual-source provenance loads the independently designated rows.
    # Then: The original layout prevents the wrong shared label from passing.
    with pytest.raises(SourceOwnershipError, match="engine source owner differs"):
        load_source_ownership(registry, ("julia",))


def test_should_accept_kokkos_owners_when_both_cpp_engines_are_registered(tmp_path: Path) -> None:
    # Given: Real source files and the admitted disjoint/shared roots for both C++ engines.
    engine_ids = ("cpp_hip", "cpp_kokkos")
    entries = _materialize_sources(tmp_path, engine_ids)
    _write_declared_registry(tmp_path, entries)
    # When: The cumulative provenance verifier checks the actual ownership registry.
    load_source_ownership(tmp_path / "spec/source-ownership.json", engine_ids)
    # Then: Kokkos is resolved instead of falling through a missing per-engine map.
    assert engine_source_owners(engine_ids)["src/cpp/kokkos/source"] == "engine:cpp_kokkos"


@pytest.mark.parametrize(
    "mutation",
    ["none", "missing-source", "wrong-owner"],
    ids=["complete", "missing-source", "wrong-owner"],
)
def test_should_verify_shared_formatter_sources_when_rust_layout_is_selected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str
) -> None:
    # Given: The nine-engine cut selects formatter ownership through its exact Rust layout.
    registry, engines = _formatter_owner_fixture(tmp_path, False)
    ownership = load_declared_source_ownership(registry, engines)
    for row in ownership:
        if row.path.startswith("tools/"):
            continue
        path = tmp_path / row.path
        if path.suffix in {".jl", ".cpp", ".in"}:
            path.parent.mkdir(parents=True, exist_ok=True)
        else:
            path.mkdir(parents=True, exist_ok=True)
            path /= source_patterns_for_root(row.path)[0].replace("*", "fixture")
        path.write_text("// actual source ownership control\n")
    bridge = "src/rust/ryu-js-ffi/src"
    if mutation == "missing-source":
        (tmp_path / bridge / "fixture.rs").unlink()
    elif mutation == "wrong-owner":
        _inject_actual_owner(monkeypatch, f"{bridge}/fixture.rs", "engine:rust_burn")

    # When: The existing verifier scans physical sources and resolves longest-prefix ownership.
    def operation() -> None:
        load_source_ownership(tmp_path / "spec/source-ownership.json", engines)

    # Then: Shared formatter files are required and their actual owners cannot be crossed.
    if mutation == "none":
        operation()
    else:
        message = (
            "no .* files.*ryu-js-ffi"
            if mutation == "missing-source"
            else "owner differs.*ryu-js-ffi"
        )
        with pytest.raises(SourceOwnershipError, match=message):
            operation()


def test_should_reject_wrong_kokkos_owner_when_sources_are_audited(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: Actual Kokkos sources with an independently valid declared registry.
    engine_ids = ("cpp_hip", "cpp_kokkos")
    entries = _materialize_sources(tmp_path, engine_ids)
    _write_declared_registry(tmp_path, entries)
    _inject_actual_owner(monkeypatch, "src/cpp/kokkos/source/")
    # When: The active provenance verifier resolves a corrupted actual-file owner.
    # Then: A missing-map repair cannot hide incorrect engine ownership.
    with pytest.raises(SourceOwnershipError, match=r"engine source owner differs: .*kokkos/source"):
        load_source_ownership(tmp_path / "spec/source-ownership.json", engine_ids)


@pytest.mark.parametrize("suffix", (".mojo", ".c", ".h"), ids=("mojo", "c", "h"))
def test_should_accept_each_mojo_source_family_when_ownership_is_correct(
    tmp_path: Path, suffix: str
) -> None:
    # Given: An engine-owned file in this family, nested shared Mojo, and the shared Rust bridge.
    engine_ids = ("mojo",)
    entries = _materialize_sources(tmp_path, engine_ids, suffix)
    _write_declared_registry(tmp_path, entries)
    # When: Provenance checks actual files through the strict declared registry.
    load_source_ownership(tmp_path / "spec/source-ownership.json", engine_ids)
    # Then: The requested family really exists; nested shared roots do not mask it.
    assert (tmp_path / f"src/mojo/fixture{suffix}").is_file()


@pytest.mark.parametrize("suffix", (".mojo", ".c", ".h"), ids=("mojo", "c", "h"))
def test_should_reject_each_mojo_source_family_when_engine_owner_is_wrong(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, suffix: str
) -> None:
    # Given: A real source from this family and an independently valid ownership registry.
    engine_ids = ("mojo",)
    entries = _materialize_sources(tmp_path, engine_ids, suffix)
    _write_declared_registry(tmp_path, entries)
    _inject_actual_owner(monkeypatch, f"src/mojo/fixture{suffix}")
    # When: Active provenance resolves a corrupted owner for that exact source family.
    # Then: Every family is audited rather than silently falling through to C# patterns.
    with pytest.raises(
        SourceOwnershipError, match=rf"engine source owner differs: .*fixture\{suffix}"
    ):
        load_source_ownership(tmp_path / "spec/source-ownership.json", engine_ids)
