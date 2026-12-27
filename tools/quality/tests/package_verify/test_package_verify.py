"""Pure unit tests for byte-exact package copies and offline package_verify helpers."""

from __future__ import annotations

import hashlib
import io
import json
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

import pytest
from kamerton_build import generate, package_verify
from kamerton_build.package_verify.archive import (
    PackageVerifyError,
    audit_tar_archive,
    audit_wheel_archive,
    extract_fenced_blocks,
    require_full_package_checkout,
    require_single_fenced_block,
    run_checked,
    run_expect_failure,
    unpack_tar_safely,
    write_cargo_checksum,
)
from kamerton_build.package_verify.python_packages import _stage_clean_python_source
from kamerton_build.registry import BuildError

from tools.quality.tests.build_frontdoor.build_frontdoor_support import ROOT, repository


def _make_tar(
    path: Path,
    entries: list[tuple[str, bytes | None, str | None]],
    *,
    uname: str = "root",
) -> Path:
    with tarfile.open(path, "w:gz") as archive:
        for name, payload, linkname in entries:
            info = tarfile.TarInfo(name=name)
            info.uname = uname
            info.gname = "root"
            if linkname is not None:
                info.type = tarfile.SYMTYPE if payload is None else tarfile.LNKTYPE
                info.linkname = linkname
                archive.addfile(info)
            else:
                assert payload is not None
                info.size = len(payload)
                archive.addfile(info, io.BytesIO(payload))
    return path


def _make_wheel(
    path: Path,
    entries: list[tuple[str, bytes, bool]],
) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        for name, payload, is_symlink in entries:
            info = zipfile.ZipInfo(name)
            if is_symlink:
                info.external_attr = 0o120777 << 16
            archive.writestr(info, payload)
    return path


def test_should_match_all_byte_copies_and_skip_absent_sparse_trees_when_generating_copies(
    tmp_path: Path,
) -> None:
    # Given: a synthetic full checkout fixture with all package directories present.
    for rel_dir in (
        "src/rust/determinism",
        "src/packaging/rust-kamerton",
    ):
        (tmp_path / rel_dir).mkdir(parents=True, exist_ok=True)
    repository(tmp_path)

    # When: enumerating byte-exact copies on the full tree and after removing src/packaging.
    full_keys = set(generate.copied_byte_products(tmp_path))
    generate.verify_copies(tmp_path)
    for child in (tmp_path / "src/packaging").rglob("*"):
        if child.is_file():
            child.unlink()
    for folder in sorted((tmp_path / "src/packaging").rglob("*"), reverse=True):
        folder.rmdir()
    (tmp_path / "src/packaging").rmdir()
    sparse_keys = set(generate.copied_byte_products(tmp_path))

    # Then: all eight copies exist on the full tree and absent sparse dirs are skipped cleanly.
    expected_full_copy_count = 8
    assert "canonical-reference/LICENSE" in full_keys
    assert (
        "canonical-reference/src/kamerton_canonical/configuration/consumed-versions.json"
        in full_keys
    )
    assert (
        "canonical-reference/src/kamerton_canonical/optimizer/muon/"
        "muon-linear-momentum-f32-le-u32.hex" in full_keys
    )
    assert "src/rust/determinism/LICENSE" in full_keys
    assert "src/packaging/rust-kamerton/NOTICE" in full_keys
    assert len(full_keys) == expected_full_copy_count
    assert not any(key.startswith("src/packaging/") for key in sparse_keys)
    assert "src/rust/determinism/LICENSE" in sparse_keys
    generate.verify_copies(tmp_path)


def test_should_refuse_crlf_canonical_json_and_symlink_drift_when_verifying_byte_copies(
    tmp_path: Path,
) -> None:
    # Given: a fixture checkout with valid copies of codebook, consumed versions, and LICENSE.
    repository(tmp_path)
    codebook_copy = (
        tmp_path / "canonical-reference/src/kamerton_canonical/optimizer/muon/"
        "muon-linear-momentum-f32-le-u32.hex"
    )
    original_codebook = codebook_copy.read_bytes()
    consumed_copy = (
        tmp_path / "canonical-reference/src/kamerton_canonical/configuration/consumed-versions.json"
    )
    original_consumed = consumed_copy.read_bytes()
    assert original_consumed.count(b"activation_cache_v1") == 1
    mutated_consumed = original_consumed.replace(b"activation_cache_v1", b"activation_cache_v2", 1)
    assert len(mutated_consumed) == len(original_consumed)

    # When: planting CRLF-only drift, same-length canonical JSON drift, and a symlinked LICENSE.
    codebook_copy.write_bytes(original_codebook.replace(b"\n", b"\r\n"))
    # Then: verify_copies refuses each planted drift with the exact drifted relative path.
    with pytest.raises(BuildError, match=r"muon-linear-momentum-f32-le-u32\.hex"):
        generate.verify_copies(tmp_path)
    codebook_copy.write_bytes(original_codebook)

    consumed_copy.write_bytes(mutated_consumed)
    with pytest.raises(BuildError, match=r"consumed-versions\.json"):
        generate.verify_copies(tmp_path)
    consumed_copy.write_bytes(original_consumed)

    license_copy = tmp_path / "canonical-reference/LICENSE"
    license_copy.unlink()
    license_copy.symlink_to(tmp_path / "LICENSE")
    with pytest.raises(BuildError, match="canonical-reference/LICENSE"):
        generate.verify_copies(tmp_path)


def test_should_accept_full_repo_and_refuse_missing_dir_or_bad_version_when_checking_checkout(
    tmp_path: Path,
) -> None:
    # Given: the live repository checkout and a partial synthetic checkout.
    for rel_dir in (
        "canonical-reference",
        "src/rust/determinism",
    ):
        (tmp_path / rel_dir).mkdir(parents=True)

    # When: validating the live checkout, a partial tree, and a tree with a malformed VERSION.
    version = require_full_package_checkout(ROOT)

    # Then: live checkout returns VERSION while missing dirs and bad versions are refused.
    assert version == (ROOT / "VERSION").read_text(encoding="utf-8").strip()
    with pytest.raises(PackageVerifyError, match="src/packaging/rust-kamerton"):
        require_full_package_checkout(tmp_path)

    (tmp_path / "src/packaging/rust-kamerton").mkdir(parents=True)
    for rel_file in (
        "VERSION",
        "LICENSE",
        "NOTICE",
        "spec/assets/consumed-versions.json",
        "spec/optimizer-codebooks/muon-linear-momentum-f32-le-u32.hex",
    ):
        target = tmp_path / rel_file
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("bad-version\n", encoding="utf-8")
    with pytest.raises(PackageVerifyError, match=r"major\.minor\.patch"):
        require_full_package_checkout(tmp_path)


def test_should_extract_readme_examples_and_refuse_malformed_fences_when_reading_markdown(
    tmp_path: Path,
) -> None:
    # Given: the shipped package README files plus unclosed and block-free Markdown fixtures.
    unclosed = tmp_path / "unclosed.md"
    unclosed.write_text("```python\nprint(1)\n", encoding="utf-8")
    empty = tmp_path / "empty.md"
    empty.write_text("# No examples\n", encoding="utf-8")

    # When: extracting the fenced Python and Rust example blocks from each file.
    canon_py = require_single_fenced_block(ROOT / "canonical-reference/README.md", "python")
    det_rust = require_single_fenced_block(ROOT / "src/rust/determinism/README.md", "rust")

    # Then: live package README blocks have public examples and malformed files are refused.
    assert "philox4x32_10" in canon_py
    assert "StrictNormalMath::admit" in det_rust
    with pytest.raises(PackageVerifyError, match="Unclosed"):
        extract_fenced_blocks(unclosed, "python")
    with pytest.raises(PackageVerifyError, match="Expected exactly 1"):
        require_single_fenced_block(empty, "python")


def test_should_verify_tar_hygiene_emails_and_exact_bytes_when_auditing_tar_archives(
    tmp_path: Path,
) -> None:
    # Given: clean, duplicate, symlink, email-bearing, and byte-drifted tar.gz fixtures.
    clean = _make_tar(
        tmp_path / "clean.tar.gz",
        [
            ("pkg-0.1.2/LICENSE", b"apache\n", None),
            ("pkg-0.1.2/PKG-INFO", b"Name: pkg\nVersion: 0.1.2\n", None),
        ],
    )
    dup = _make_tar(
        tmp_path / "dup.tar.gz",
        [("pkg-0.1.2/LICENSE", b"a", None), ("pkg-0.1.2/LICENSE", b"a", None)],
    )
    sym = _make_tar(
        tmp_path / "sym.tar.gz",
        [("pkg-0.1.2/LICENSE", None, "/etc/passwd")],
    )
    email_tar = _make_tar(
        tmp_path / "email.tar.gz",
        [("pkg-0.1.2/PKG-INFO", b"Author-email: dev@example.com\n", None)],
    )

    # When: auditing the clean archive and each defective archive.
    members = audit_tar_archive(
        clean,
        "pkg-0.1.2/",
        {"LICENSE": b"apache\n"},
        label="clean",
        metadata_names=frozenset({"PKG-INFO"}),
    )

    # Then: only the clean archive passes while every hygiene, email, and byte defect is refused.
    assert members == ("LICENSE", "PKG-INFO")
    with pytest.raises(PackageVerifyError, match="duplicate"):
        audit_tar_archive(dup, "pkg-0.1.2/", {}, label="dup", metadata_names=frozenset())
    with pytest.raises(PackageVerifyError, match="symlink"):
        audit_tar_archive(sym, "pkg-0.1.2/", {}, label="sym", metadata_names=frozenset())
    with pytest.raises(PackageVerifyError, match="email"):
        audit_tar_archive(
            email_tar,
            "pkg-0.1.2/",
            {},
            label="email",
            metadata_names=frozenset({"PKG-INFO"}),
        )
    with pytest.raises(PackageVerifyError, match="bytes differ"):
        audit_tar_archive(
            clean,
            "pkg-0.1.2/",
            {"LICENSE": b"apache\r\n"},
            label="mismatch",
            metadata_names=frozenset(),
        )


def test_should_audit_wheels_write_cargo_checksums_and_check_subprocesses_when_verifying_artifacts(
    tmp_path: Path,
) -> None:
    # Given: clean and symlink wheel fixtures plus a synthetic crate tarball.
    wheel = _make_wheel(
        tmp_path / "kamerton-0.1.2-py3-none-any.whl",
        [
            ("kamerton-0.1.2.dist-info/METADATA", b"Name: kamerton\n", False),
            ("kamerton-0.1.2.dist-info/licenses/LICENSE", b"apache\n", False),
        ],
    )
    sym_whl = _make_wheel(
        tmp_path / "sym.whl", [("kamerton-0.1.2.dist-info/LICENSE", b"link", True)]
    )
    tarball = _make_tar(
        tmp_path / "crate.crate", [("crate-0.1.2/lib.rs", b"pub fn x() {}\n", None)]
    )

    # When: auditing wheels, unpacking and writing .cargo-checksum.json, and running child checks.
    names = audit_wheel_archive(
        wheel,
        {"*.dist-info/licenses/LICENSE": b"apache\n"},
        label="kamerton",
    )
    unpacked = unpack_tar_safely(tarball, tmp_path / "out", label="crate")
    digest = write_cargo_checksum(unpacked, tarball)
    checksum_doc = json.loads((unpacked / ".cargo-checksum.json").read_text(encoding="utf-8"))
    run_checked([sys.executable, "-c", "print('ok')"], cwd=tmp_path, env={}, label="py ok")
    run_expect_failure(
        [sys.executable, "-c", "import sys; sys.stderr.write('boom'); raise SystemExit(1)"],
        cwd=tmp_path,
        env={},
        label="expect fail",
        expected_text="boom",
    )

    # Then: clean artifacts pass with exact digests and every defective artifact or child fails.
    assert "kamerton-0.1.2.dist-info/METADATA" in names
    assert digest == hashlib.sha256(tarball.read_bytes()).hexdigest()
    assert checksum_doc == {"files": {}, "package": digest}
    with pytest.raises(PackageVerifyError, match="symlink"):
        audit_wheel_archive(sym_whl, {}, label="sym_whl")
    with pytest.raises(PackageVerifyError, match="failed with exit code"):
        run_checked([sys.executable, "-c", "raise SystemExit(7)"], cwd=tmp_path, env={}, label="f")
    with pytest.raises(PackageVerifyError, match="succeeded unexpectedly"):
        run_expect_failure(
            [sys.executable, "-c", "print('ok')"],
            cwd=tmp_path,
            env={},
            label="unexpected ok",
            expected_text="boom",
        )


def test_should_refuse_existing_in_tree_stage_and_drifted_copies_when_starting_package_verify(
    tmp_path: Path,
) -> None:
    # Given: a complete fixture checkout plus a pre-existing outside stage with a sentinel file.
    _package_checkout_fixture(tmp_path)
    existing_stage = tmp_path.parent / f"{tmp_path.name}-existing-stage"
    existing_stage.mkdir(exist_ok=False)
    sentinel = existing_stage / "sentinel.txt"
    sentinel.write_text("do-not-touch\n", encoding="utf-8")

    # When: invoking verify_packages with pre-existing, in-tree, or drifted-copy inputs.
    try:
        with pytest.raises(PackageVerifyError, match="does not already exist"):
            package_verify.verify_packages(tmp_path, stage_dir=existing_stage)
        sentinel_after = sentinel.read_text(encoding="utf-8")
    finally:
        sentinel.unlink()
        existing_stage.rmdir()

    # Then: pre-existing sentinel stays untouched and in-tree or drifted checkouts are refused.
    assert sentinel_after == "do-not-touch\n"

    with pytest.raises(PackageVerifyError, match="outside the repository checkout"):
        package_verify.verify_packages(tmp_path, stage_dir=tmp_path / "inside-stage")

    (tmp_path / "canonical-reference/LICENSE").write_bytes(b"tampered\n")
    with pytest.raises(BuildError, match="Generated file stale/missing"):
        package_verify.verify_packages(tmp_path)


def test_should_exclude_packaging_byproducts_and_refuse_symlinks_when_staging_python_source(
    tmp_path: Path,
) -> None:
    # Given: a Python package directory containing stale .egg-info and __pycache__ byproducts.
    source = tmp_path / "pkg"
    (source / "src/demo.egg-info").mkdir(parents=True)
    (source / "src/demo.egg-info/PKG-INFO").write_text("stale\n", encoding="utf-8")
    (source / "src/__pycache__").mkdir(parents=True)
    (source / "src/__pycache__/mod.cpython-314.pyc").write_bytes(b"\x00")
    (source / "pyproject.toml").write_text("[project]\nname='demo'\n", encoding="utf-8")
    (source / "src/mod.py").write_text("VALUE = 1\n", encoding="utf-8")

    # When: staging a clean copy and later staging the same tree with a planted symlink.
    staged = _stage_clean_python_source(source, tmp_path / "staged", label="demo")

    # Then: source inputs are copied, stale byproducts are excluded, and symlinks are refused.
    assert (staged / "pyproject.toml").is_file()
    assert (staged / "src/mod.py").is_file()
    assert not (staged / "src/demo.egg-info").exists()
    assert not (staged / "src/__pycache__").exists()
    (source / "src/link.py").symlink_to(source / "src/mod.py")
    with pytest.raises(PackageVerifyError, match="symlink"):
        _stage_clean_python_source(source, tmp_path / "staged-sym", label="demo")


def _package_checkout_fixture(root: Path) -> Path:
    for rel_dir in (
        "canonical-reference",
        "src/rust/determinism",
        "src/packaging/rust-kamerton",
    ):
        (root / rel_dir).mkdir(parents=True, exist_ok=True)
    repository(root)
    (root / "VERSION").write_text("0.1.2\n", encoding="utf-8")
    return root


@pytest.mark.parametrize(
    ("tmpdir_inside", "fail_inside_stage"),
    [
        pytest.param(True, False, id="inside-success"),
        pytest.param(True, True, id="inside-after-error"),
        pytest.param(False, False, id="outside-direct"),
    ],
)
def test_should_select_outside_stage_parent_and_clean_up_when_verifying_packages(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmpdir_inside: bool,
    fail_inside_stage: bool,
) -> None:
    # Given: a complete checkout, an outside fallback, and TMPDIR either inside or outside it.
    checkout = _package_checkout_fixture(tmp_path / "checkout")
    inside_tmp = checkout / "build/coverage/tmp"
    inside_tmp.mkdir(parents=True)
    outside_tmp = tmp_path / "caller-tmp"
    outside_tmp.mkdir()
    decoy_temp = tmp_path / "outside-temp-env"
    decoy_temp.mkdir()
    outside_fallback = tmp_path / "outside-fallback"
    outside_fallback.mkdir()
    monkeypatch.setenv("TMPDIR", str(inside_tmp if tmpdir_inside else outside_tmp))
    monkeypatch.setenv("TEMP", str(decoy_temp))
    monkeypatch.delenv("TMP", raising=False)
    monkeypatch.setattr(tempfile, "tempdir", None)
    monkeypatch.setattr(package_verify, "_FALLBACK_TEMP_PARENTS", (outside_fallback,))
    observed_stages: list[Path] = []

    def fake_run_in_stage(
        root: Path, stage: Path, version: str, *, rust_toolchain: str | None
    ) -> dict[str, object]:
        del root, rust_toolchain
        observed_stages.append(stage)
        assert stage.is_dir()
        if fail_inside_stage:
            raise PackageVerifyError("planted stage error")
        return {
            "schema": "kamerton.package-verify/v1",
            "version": version,
            "python": {},
            "rust": {},
        }

    monkeypatch.setattr(package_verify, "_run_in_stage", fake_run_in_stage)

    # When: verify_packages runs with the configured TMPDIR and succeeds or fails inside the stage.
    if fail_inside_stage:
        with pytest.raises(PackageVerifyError, match="planted stage error"):
            package_verify.verify_packages(checkout)
    else:
        report = package_verify.verify_packages(checkout)
        assert report["version"] == "0.1.2"

    # Then: outside TMPDIR is used directly; inside TMPDIR falls back past TEMP and always cleans.
    assert len(observed_stages) == 1
    stage = observed_stages[0]
    expected_parent = (outside_fallback if tmpdir_inside else outside_tmp).resolve(strict=True)
    assert stage.parent == expected_parent
    assert not stage.is_relative_to(checkout.resolve(strict=True))
    assert not stage.exists()
    assert list(inside_tmp.iterdir()) == []
    assert list(decoy_temp.iterdir()) == []
    if not tmpdir_inside:
        assert list(outside_fallback.iterdir()) == []


@pytest.mark.parametrize(
    "gettempdir_raises", (False, True), ids=("in-tree-tmpdir", "gettempdir-oserror")
)
def test_should_refuse_with_exit_4_and_name_keep_stage_when_no_outside_temp_parent_exists(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    gettempdir_raises: bool,
) -> None:
    # Given: no usable normal temp dir (in-tree or OSError) and no usable fallback parent.
    checkout = _package_checkout_fixture(tmp_path / "checkout")
    inside_tmp = checkout / "build/coverage/tmp"
    inside_tmp.mkdir(parents=True)
    monkeypatch.setenv("TMPDIR", str(inside_tmp))
    monkeypatch.delenv("TEMP", raising=False)
    monkeypatch.delenv("TMP", raising=False)
    monkeypatch.setattr(tempfile, "tempdir", None)
    if gettempdir_raises:

        def fail_gettempdir() -> str:
            raise FileNotFoundError("no usable temporary directory found")

        monkeypatch.setattr(tempfile, "gettempdir", fail_gettempdir)
    monkeypatch.setattr(
        package_verify,
        "_FALLBACK_TEMP_PARENTS",
        (checkout / "inside-fallback", tmp_path / "missing-fallback"),
    )

    # When: package_verify CLI runs with no usable outside staging parent available.
    code = package_verify.main(["--repository-root", str(checkout)])

    # Then: it refuses with exit code 4, names --keep-stage, and creates nothing inside checkout.
    expected_refusal_exit = 4
    assert code == expected_refusal_exit
    stderr = capsys.readouterr().err
    assert "--keep-stage" in stderr
    assert list(inside_tmp.iterdir()) == []
