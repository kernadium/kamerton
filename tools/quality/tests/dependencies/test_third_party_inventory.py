"""Third-party inventory: lock reading, declared licences and the document check."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from kamerton_quality.cli import main as quality_main
from kamerton_quality.dependencies.dependency_evidence import DependencyInventoryError
from kamerton_quality.dependencies.third_party_document import (
    DOCUMENT,
    check_third_party_document,
    render_third_party_document,
    write_third_party_document,
)
from kamerton_quality.dependencies.third_party_licences import (
    REVIEW,
    DeclaredLicence,
    PackageCaches,
    declared_licence,
    standard_licence,
)
from kamerton_quality.dependencies.third_party_locks import (
    DIRECT,
    NOT_READ,
    STANDARD_LIBRARY,
    TRANSITIVE,
    LockedPackage,
    locked_packages,
    merge_packages,
    pylock_packages,
    python_pin,
    unread_locks,
)

from tools.quality.tests.native_toolchains.fixture_host_support import (
    fixture_executable,
    stage_fixture_git,
)

_MIT_GRANT = (
    "Copyright (c) 2026 Example\n\nPermission is hereby granted, free of charge, to any person\n"
    "obtaining a copy of this software, to deal in the Software without restriction.\n"
)
_MIT_TEXT = (
    _MIT_GRANT + "\nThe above copyright notice and this permission notice shall be included in\n"
    "all copies or substantial portions of the Software.\n"
)
_BSD_2_SECTION = (
    "Portions ported from the reference implementation:\n\nRedistribution and use in source and\n"
    "binary forms, with or without modification, are permitted provided that the following\n"
    "conditions are met.\n"
)
_BOOST_TEXT = (
    "Boost Software License - Version 1.0\n\nPermission is hereby granted,\n"
    "free of charge, to any person or organization obtaining a copy of the software.\n"
)
_BSD_4_TEXT = (
    "Redistribution and use in source and binary forms, with or without modification, are\n"
    "permitted provided that the following conditions are met: 3. All advertising materials\n"
    "mentioning features or use of this software must display the following acknowledgement.\n"
    "4. Neither the name of the University nor the names of its contributors may be used.\n"
)
_LLVM_TEXT = (
    "Apache License\nVersion 2.0, January 2004\n\n---- LLVM Exceptions to the Apache 2.0 License"
    " ----\nAs an exception, if you combine or link compiled forms of this Software...\n"
)


def _write(root: Path, relative: str, text: str) -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _repository(root: Path) -> Path:
    """A tiny repository with one lock file of every kind the inventory reads."""
    _write(
        root,
        "src/rust/Cargo.lock",
        'version = 4\n\n[[package]]\nname = "engine"\nversion = "0.0.0"\n'
        'dependencies = ["serde"]\n\n'
        '[[package]]\nname = "serde"\nversion = "1.0.0"\n'
        'source = "registry+https://github.com/rust-lang/crates.io-index"\n'
        'dependencies = ["serde_derive 1.0.0"]\n\n'
        '[[package]]\nname = "serde_derive"\nversion = "1.0.0"\n'
        'source = "registry+https://github.com/rust-lang/crates.io-index"\n',
    )
    _write(
        root,
        "src/rust/wasm/Cargo.lock",
        'version = 4\n\n[[package]]\nname = "wasm"\nversion = "0.0.0"\n',
    )
    nuget = {
        "version": 2,
        "dependencies": {
            "net11.0": {
                "xunit.v3": {"type": "Direct", "resolved": "3.2.2"},
                "xunit.v3.common": {"type": "Transitive", "resolved": "3.2.2"},
                "Kamerton.Contracts": {"type": "Project"},
            }
        },
    }
    _write(root, "src/dotnet/Kamerton.Tests/packages.lock.json", json.dumps(nuget))
    _write(
        root,
        "src/julia/Engine/Project.toml",
        '[deps]\nAdapt = "79e6a3ab-5dfb-504d-930d-738a2a938a0e"\n',
    )
    _write(
        root,
        "src/julia/Engine/Manifest.toml",
        '[[deps.Adapt]]\ngit-tree-sha1 = "7c2c"\nuuid = "79e6a3ab"\nversion = "4.7.1"\n\n'
        '[[deps.GPUArrays]]\ngit-tree-sha1 = "1a2b"\nuuid = "0c68f7d7"\nversion = "11.2.0"\n\n'
        '[[deps.LinearAlgebra]]\nuuid = "37e2e46d"\nversion = "1.11.0"\n\n'
        '[[deps.Local]]\npath = "../Local"\nuuid = "11111111"\nversion = "0.1.0"\n',
    )
    npm = {
        "lockfileVersion": 3,
        "packages": {
            "": {"name": "tools", "dependencies": {"jscpd": "5.4.0"}},
            "node_modules/jscpd": {"version": "5.4.0", "license": "MIT"},
            "node_modules/colors": {"version": "1.4.0"},
        },
    }
    _write(root, "requirements/tools/package-lock.json", json.dumps(npm))
    _write(
        root,
        "requirements/quality.lock.txt",
        "Py_Yaml==6.0.2 \\\n    --hash=sha256:" + "0" * 64 + "\n",
    )
    _write(
        root,
        "src/python/compiler/requirements.lock.txt",
        "--only-binary=:all:\n\n# The compiler wheel, pinned by its address.\n"
        "compiler-runtime @ https://files.example.invalid/packages/ab/"
        "compiler_runtime-3.13.0-cp312-abi3-manylinux_2_28_x86_64.whl \\\n"
        "    --hash=sha256:" + "1" * 64 + "\n",
    )
    _write(
        root,
        "requirements/duplication-tools/pmd.lock.json",
        json.dumps({"filename": "pmd-dist-7.28.0-bin.zip", "version": "7.28.0"}),
    )
    _write(
        root, "requirements/python_triton-rocm-wheel-build.txt", "A recipe that builds a wheel.\n"
    )
    _write(root, "vendor/upstream-1.0.0/Cargo.lock", "version = 4\n")
    _write(
        root,
        "src/mojo/Makefile",
        "EXPECTED_MOJO_VERSION := Mojo 1.2.0 (2016d0cd)\nEXPECTED_MAX_VERSION := 26.7.0\n",
    )
    return _committed(root)


def _committed(root: Path) -> Path:
    """Track every file, as the inventory reads only committed lock files."""
    git = str(fixture_executable("git"))
    for arguments in (["init", "-q"], ["add", "-A"]):
        subprocess.run([git, "-C", str(root), *arguments], check=True, capture_output=True)
    stage_fixture_git(root)
    return root


def _path_with_git_only(folder: Path) -> Path:
    """A search path that finds git and no package tool, so this machine's caches stay unread."""
    git = fixture_executable("git")
    folder.mkdir()
    (folder / "git").symlink_to(git)
    return folder


def _caches(root: Path) -> PackageCaches:
    """Package folders as setup leaves them, for the declared-licence readers."""
    registry = root / "cache/cargo/registry/src/index"
    _write(
        registry,
        "serde-1.0.0/Cargo.toml",
        '[package]\nname = "serde"\nlicense = "MIT OR Apache-2.0"\n',
    )
    _write(
        registry,
        "serde_derive-1.0.0/Cargo.toml",
        '[package]\nname = "serde_derive"\nlicense-file = "LICENSE"\n',
    )
    _write(registry, "serde_derive-1.0.0/LICENSE", _MIT_TEXT)
    _write(
        registry, "quote-1.0.0/Cargo.toml", '[package]\nname = "quote"\nlicense-file = "LICENSE"\n'
    )
    nuget = root / "cache/nuget"
    _write(
        nuget,
        "xunit.v3/3.2.2/xunit.v3.nuspec",
        '<?xml version="1.0"?><package xmlns="http://schemas.microsoft.com/packaging/2013/05/nuspec.xsd">'
        '<metadata><license type="expression">Apache-2.0</license></metadata></package>',
    )
    julia = root / "cache/julia/packages"
    _write(julia, "Adapt/AbCd/Project.toml", 'name = "Adapt"\nversion = "4.7.1"\n')
    _write(julia, "Adapt/AbCd/LICENSE.md", _MIT_TEXT)
    _write(julia, "Adapt/OlDr/Project.toml", 'name = "Adapt"\nversion = "3.0.0"\n')
    site = root / "cache/python/site-packages"
    _write(
        site,
        "py_yaml-6.0.2.dist-info/METADATA",
        "Metadata-Version: 2.4\nName: Py_Yaml\nLicense-Expression: MIT\n",
    )
    _write(
        site,
        "single-1.0.dist-info/METADATA",
        "Metadata-Version: 2.1\nName: single\nClassifier: License :: OSI Approved :: MIT License\n",
    )
    _write(
        site,
        "choice-1.0.dist-info/METADATA",
        "Metadata-Version: 2.1\nName: choice\n"
        "Classifier: License :: OSI Approved :: MIT License\n"
        "Classifier: License :: OSI Approved :: Apache Software License\n",
    )
    tools = root / "cache/tools/duplication-tools/0a1b"
    _write(tools, "pmd-bin-7.28.0/LICENSE", _MIT_TEXT + "\n" + _BSD_2_SECTION)
    return PackageCaches(
        cargo_registry_sources=(registry,),
        nuget_packages=(nuget,),
        julia_package_folders=(julia,),
        python_site_packages=(site,),
        npm_lock_licences={("jscpd", "5.4.0"): "MIT"},
        tool_folders=(tools,),
    )


def test_should_list_every_pinned_package_when_each_lock_kind_is_present(tmp_path: Path) -> None:
    # Given: one lock file of every kind, with project entries that are not third-party packages.
    root = _repository(tmp_path)
    # When: the pinned packages are read.
    packages = {
        (package.ecosystem, package.name): package.relation for package in locked_packages(root)
    }
    # Then: every third-party package appears once with its relation; project entries do not.
    assert packages == {
        ("cargo", "serde"): DIRECT,
        ("cargo", "serde_derive"): TRANSITIVE,
        ("julia", "Adapt"): DIRECT,
        ("julia", "GPUArrays"): TRANSITIVE,
        ("julia", "LinearAlgebra"): STANDARD_LIBRARY,
        ("npm", "colors"): TRANSITIVE,
        ("npm", "jscpd"): DIRECT,
        ("nuget", "xunit.v3"): DIRECT,
        ("nuget", "xunit.v3.common"): TRANSITIVE,
        ("python", "compiler-runtime"): DIRECT,
        ("python", "max"): DIRECT,
        ("python", "mojo"): DIRECT,
        ("python", "py-yaml"): DIRECT,
        ("tool", "pmd"): DIRECT,
    }


def test_should_read_versions_when_pinned_by_wheel_address_or_archive_lock(
    tmp_path: Path,
) -> None:
    # Given: a wheel pinned by its address and a tool archive pinned by a checksum lock.
    root = _repository(tmp_path)
    # When: the pinned packages are read.
    versions = {(package.name, package.version) for package in locked_packages(root)}
    # Then: the wheel's version comes from its file name, the archive's from its lock.
    assert {("compiler-runtime", "3.13.0"), ("pmd", "7.28.0")} <= versions


@pytest.mark.parametrize(
    "line",
    (
        pytest.param("-r other.lock.txt", id="included-file"),
        pytest.param("--index-url https://index.example.invalid/simple", id="unknown-option"),
        pytest.param("package>=1.0", id="range"),
        pytest.param("package[extra]==1.0", id="extra"),
        pytest.param("package==1.0 --no-deps", id="non-hash-option"),
        pytest.param("package @ https://files.example.invalid/package-1.0.tar.gz", id="sdist"),
        pytest.param(
            "package @ https://files.example.invalid/other-1.0-py3-none-any.whl", id="other-wheel"
        ),
    ),
)
def test_should_refuse_when_a_requirement_line_has_another_form(line: str) -> None:
    # Given: a requirement line that is neither name==version nor name @ <wheel address>.
    label = "requirements/example.lock.txt"
    # When: its pin is read.
    # Then: it is refused rather than skipped.
    with pytest.raises(DependencyInventoryError, match="TPI001"):
        python_pin(line, label)


def test_should_refuse_when_a_committed_lock_is_neither_read_nor_listed(tmp_path: Path) -> None:
    # Given: a repository with one more committed lock that no reader reads.
    root = _repository(tmp_path)
    _write(root, "src/extra/Cargo.lock", "version = 4\n")
    _committed(root)
    # When: the pinned packages are read.
    # Then: the inventory refuses and names the lock.
    with pytest.raises(DependencyInventoryError, match=r"TPI001 .*src/extra/Cargo\.lock"):
        locked_packages(root)


def test_should_list_only_unlisted_locks_when_others_are_read_or_listed() -> None:
    # Given: committed paths of read locks, listed out-of-scope files and an ordinary file.
    paths = (
        "src/rust/Cargo.lock",
        "requirements/python_triton-rocm-wheel-build.txt",
        "vendor/upstream-1.0.0/Cargo.lock",
        "tools/quality/tests/fixtures/coverage/example/Cargo.lock",
        "requirements/duplication-tools/package.json",
        "src/python/iree/requirements.lock.txt",
        "src/julia/Kamerton/Manifest.toml",
    )
    # When: the unread locks are listed.
    unread = unread_locks((*paths, "src/mojo/tools/Cargo.lock", "requirements/new.txt"))
    # Then: only the two files neither read nor listed remain.
    assert unread == ("requirements/new.txt", "src/mojo/tools/Cargo.lock")


def test_should_merge_pylock_pins_with_requirement_pins_when_both_lock_one_package(
    tmp_path: Path,
) -> None:
    # Given: a root pylock.toml that pins the package the requirement lock pins, and one more.
    root = _repository(tmp_path)
    _write(
        root,
        "pylock.toml",
        'lock-version = "1.0"\n\n[[packages]]\nname = "py-yaml"\nversion = "6.0.2"\n\n'
        '[[packages]]\nname = "Attrs"\nversion = "25.4.0"\n',
    )
    _committed(root)

    # When: the pinned packages are read.
    python = {
        (package.name, package.version): package.lock_files
        for package in locked_packages(root)
        if package.ecosystem == "python"
    }

    # Then: the shared pin is one row naming both locks; the other is read from pylock.toml.
    assert python[("py-yaml", "6.0.2")] == ("pylock.toml", "requirements/quality.lock.txt")
    assert python[("attrs", "25.4.0")] == ("pylock.toml",)


@pytest.mark.parametrize(
    "entry",
    (
        pytest.param('name = "attrs"\n', id="no-version"),
        pytest.param('version = "25.4.0"\n', id="no-name"),
    ),
)
def test_should_refuse_when_a_pylock_entry_has_no_name_or_version(
    tmp_path: Path, entry: str
) -> None:
    # Given: a root pylock.toml with an entry that lacks its name or its version.
    _write(tmp_path, "pylock.toml", f'lock-version = "1.0"\n\n[[packages]]\n{entry}')

    # When: its packages are read.
    # Then: reading refuses rather than leaving the entry out.
    with pytest.raises(DependencyInventoryError, match="TPI001"):
        pylock_packages(tmp_path)


def test_should_count_pylock_files_as_locks_when_the_census_runs() -> None:
    # Given: the root pylock files and one in a subfolder, which no reader reads.
    paths = ("pylock.toml", "pylock.tools.toml", "src/tools/pylock.toml")

    # When: the unread locks are listed.
    unread = unread_locks(paths)

    # Then: only the subfolder's lock is reported.
    assert unread == ("src/tools/pylock.toml",)


def test_should_keep_strongest_relation_when_two_locks_pin_one_package() -> None:
    # Given: one package, transitive in one lock and direct in another.
    first = LockedPackage("cargo", "serde", "1.0.0", TRANSITIVE, ("b.lock",))
    second = LockedPackage("cargo", "serde", "1.0.0", DIRECT, ("a.lock",))
    # When: the rows are merged.
    merged = merge_packages((first, second))
    # Then: one direct row names both locks.
    assert merged == (LockedPackage("cargo", "serde", "1.0.0", DIRECT, ("a.lock", "b.lock")),)


def test_should_refuse_when_mojo_build_pins_no_max_version(tmp_path: Path) -> None:
    # Given: a repository whose Mojo build pins the compiler but not MAX.
    root = _repository(tmp_path)
    _write(root, "src/mojo/Makefile", "EXPECTED_MOJO_VERSION := Mojo 1.2.0\n")
    # When: the locks are read.
    # Then: reading refuses rather than leaving MAX out.
    with pytest.raises(DependencyInventoryError, match="TPI001"):
        locked_packages(root)


def _package(ecosystem: str, name: str, version: str, relation: str) -> LockedPackage:
    return LockedPackage(ecosystem, name, version, relation, ("lock",))


@pytest.mark.parametrize(
    ("package", "expected"),
    (
        pytest.param(
            _package("cargo", "serde", "1.0.0", DIRECT),
            ("MIT OR Apache-2.0", "Cargo.toml license"),
            id="crate",
        ),
        pytest.param(
            _package("cargo", "serde_derive", "1.0.0", TRANSITIVE),
            ("MIT", "LICENSE text"),
            id="crate-licence-file",
        ),
        pytest.param(
            _package("cargo", "quote", "1.0.0", TRANSITIVE),
            (REVIEW, "named licence file LICENSE is missing"),
            id="crate-licence-file-missing",
        ),
        pytest.param(
            _package("cargo", "absent", "1.0.0", TRANSITIVE),
            (REVIEW, "crate not in the Cargo registry cache"),
            id="crate-missing",
        ),
        pytest.param(
            _package("nuget", "xunit.v3", "3.2.2", DIRECT),
            ("Apache-2.0", "nuspec license expression"),
            id="nuget",
        ),
        pytest.param(
            _package("julia", "Adapt", "4.7.1", DIRECT), ("MIT", "LICENSE.md text"), id="julia-text"
        ),
        pytest.param(
            _package("julia", "Adapt", "9.9.9", DIRECT),
            (REVIEW, "package not in the Julia depot"),
            id="julia-other-version",
        ),
        pytest.param(
            _package("julia", "LinearAlgebra", "1.11.0", STANDARD_LIBRARY),
            ("MIT", "part of Julia"),
            id="julia-standard",
        ),
        pytest.param(
            _package("julia", "OpenSSL_jll", "3.5.6", STANDARD_LIBRARY),
            ("as distributed with Julia", "bundled library; Julia's third-party notices apply"),
            id="julia-standard-binary",
        ),
        pytest.param(
            _package("npm", "jscpd", "5.4.0", DIRECT),
            ("MIT", "package-lock.json license"),
            id="npm",
        ),
        pytest.param(
            _package("npm", "colors", "1.4.0", TRANSITIVE),
            (REVIEW, "lock entry declares no licence"),
            id="npm-missing",
        ),
        pytest.param(
            _package("python", "py-yaml", "6.0.2", DIRECT),
            ("MIT", "wheel License-Expression"),
            id="python",
        ),
        pytest.param(
            _package("python", "single", "1.0", DIRECT),
            ("MIT License", "wheel licence classifier"),
            id="python-one-classifier",
        ),
        pytest.param(
            _package("python", "choice", "1.0", DIRECT),
            (REVIEW, "wheel names several licences: ['Apache Software License', 'MIT License']"),
            id="python-several-classifiers",
        ),
        pytest.param(
            _package("tool", "pmd", "7.28.0", DIRECT),
            (REVIEW, "LICENSE is not exactly one standard licence text"),
            id="tool-two-licences",
        ),
        pytest.param(
            _package("tool", "pmd", "7.29.0", DIRECT),
            (REVIEW, "archive not unpacked in a known tools folder"),
            id="tool-missing",
        ),
    ),
)
def test_should_report_declared_licence_when_package_files_are_cached(
    tmp_path: Path, package: LockedPackage, expected: tuple[str, str]
) -> None:
    # Given: package caches holding some packages' metadata.
    caches = _caches(tmp_path)
    # When: the package's licence is read.
    licence = declared_licence(package, caches)
    # Then: it is the declared licence, or a review entry saying what is missing; never a guess.
    assert (licence.licence, licence.evidence) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    (
        pytest.param("Apache License\nVersion 2.0, January 2004", "Apache-2.0", id="apache"),
        pytest.param(_MIT_TEXT, "MIT", id="mit"),
        pytest.param(
            "Redistribution and use in source and binary forms ... Neither the name of",
            "BSD-3-Clause",
            id="bsd-3",
        ),
        pytest.param(
            "Redistribution and use in source and binary forms ...", "BSD-2-Clause", id="bsd-2"
        ),
        pytest.param("All rights reserved. Contact us for terms.", None, id="unknown"),
        pytest.param(
            "The package is licensed under the MIT License:\n\n"
            + "".join(f"> {line}\n" for line in _MIT_TEXT.splitlines()),
            "MIT",
            id="mit-quoted-in-markdown",
        ),
        pytest.param(_MIT_GRANT, None, id="mit-grant-without-notice-condition"),
        pytest.param(_MIT_TEXT + "\n" + _BSD_2_SECTION, None, id="mit-with-bsd-2-section"),
        pytest.param(
            _MIT_TEXT + "\nApache License\nVersion 2.0, January 2004\n", None, id="mit-or-apache"
        ),
        pytest.param(_BOOST_TEXT, None, id="boost"),
        pytest.param(_BSD_4_TEXT, None, id="bsd-4"),
        pytest.param(_LLVM_TEXT, None, id="apache-with-llvm-exception"),
    ),
)
def test_should_name_licence_only_when_text_is_standard(text: str, expected: str | None) -> None:
    # Given: a licence file text.
    # When: it is matched against the standard texts.
    licence = standard_licence(text)
    # Then: only a standard text gets an identifier.
    assert licence == expected


def test_should_refuse_when_committed_document_differs_from_regeneration(tmp_path: Path) -> None:
    # Given: a repository with its document freshly written, then edited by hand.
    root = _repository(tmp_path)
    environment = {"HOME": str(tmp_path / "home"), "PATH": ""}
    path = write_third_party_document(root, environment)
    check_third_party_document(root, environment)
    path.write_text(
        path.read_text(encoding="utf-8").replace("`serde`", "`serde-renamed`"), encoding="utf-8"
    )
    # When: the check regenerates the document.
    # Then: it refuses the difference.
    with pytest.raises(DependencyInventoryError, match="TPI002"):
        check_third_party_document(root, environment)
    assert path == root / DOCUMENT


def test_should_write_then_pass_check_when_command_runs_twice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: a repository and a search path holding git alone.
    root = _repository(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PATH", str(_path_with_git_only(tmp_path / "bin")))
    write_argv = ["third-party-inventory", "--repository-root", str(root)]
    check_argv = [*write_argv, "--check"]
    # When: the quality CLI writes the document, checks it, and rechecks after hand edits.
    statuses = [quality_main(write_argv), quality_main(check_argv)]
    output = capsys.readouterr().out.splitlines()
    path = root / DOCUMENT
    path.write_text(
        path.read_text(encoding="utf-8").replace("`serde`", "`other`"), encoding="utf-8"
    )
    drifted = quality_main(check_argv)
    # Then: write and matching check exit 0, and drift fails closed with TPI002.
    assert statuses == [0, 0] and drifted == 1
    assert output == [f"wrote {DOCUMENT}", f"{DOCUMENT} matches the lock files"]
    assert "TPI002" in capsys.readouterr().err


def test_should_list_only_matching_not_read_patterns_when_committed_paths_are_given() -> None:
    # Given: one package entry and committed-path sets matching one, none, and every NOT_READ rule.
    package = _package("cargo", "serde", "1.0.0", DIRECT)
    licences = {package: DeclaredLicence("MIT", "Cargo.toml license")}
    all_paths = tuple(glob.replace("**", "x").replace("*", "a") for glob, _ in NOT_READ)
    # When: the document is rendered for a single match, an empty repository, and all rules matched.
    matched = render_third_party_document((package,), licences, ("vendor/a/Cargo.lock",))
    empty = render_third_party_document((package,), licences, ())
    all_matched = render_third_party_document((package,), licences, all_paths)
    # Then: each render lists only the NOT_READ patterns matched by its committed paths.
    vendor = "vendor/*/Cargo.lock"
    assert f"- `{vendor}`:" in matched
    assert all(f"- `{glob}`:" not in matched for glob, _ in NOT_READ if glob != vendor)
    assert all(f"- `{glob}`:" not in empty for glob, _ in NOT_READ)
    assert all(f"- `{glob}`:" in all_matched for glob, _ in NOT_READ)
