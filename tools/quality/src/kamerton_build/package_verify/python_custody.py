"""Negative custody controls for installed Python kamerton packaged data files."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .archive import PackageVerifyError, run_expect_failure


@dataclass(frozen=True, slots=True)
class CustodyContext:
    stage: Path
    venv_python: Path
    run_dir: Path
    env: dict[str, str]


@dataclass(frozen=True, slots=True)
class _CustodyCase:
    target_file: Path
    original_bytes: bytes
    mode: str
    payload: Path | bytes | None
    check_code: str
    expected_error: str


def _plant_decoys(
    stage: Path,
    consumed_module: Path,
    codebook_module: Path,
    consumed_bytes: bytes,
    codebook_bytes: bytes,
) -> tuple[Path, Path]:
    decoy_roots = [
        stage,
        consumed_module.resolve().parents[4],
        codebook_module.resolve().parents[5],
    ]
    decoy_consumed = stage / "spec/assets/consumed-versions.json"
    decoy_codebook = stage / "spec/optimizer-codebooks/muon-linear-momentum-f32-le-u32.hex"
    for root_dir in decoy_roots:
        if not root_dir.is_relative_to(stage):
            continue
        target_consumed = root_dir / "spec/assets/consumed-versions.json"
        target_consumed.parent.mkdir(parents=True, exist_ok=True)
        target_consumed.write_bytes(consumed_bytes)
        target_codebook = root_dir / "spec/optimizer-codebooks/muon-linear-momentum-f32-le-u32.hex"
        target_codebook.parent.mkdir(parents=True, exist_ok=True)
        target_codebook.write_bytes(codebook_bytes)
    return decoy_consumed, decoy_codebook


def _run_negative_custody_case(context: CustodyContext, case: _CustodyCase) -> None:
    venv_root = context.venv_python.parent.parent.resolve(strict=True)
    target_file = case.target_file
    if (
        target_file.is_symlink()
        or not target_file.is_file()
        or not target_file.resolve(strict=True).is_relative_to(venv_root)
    ):
        raise PackageVerifyError(
            f"Refusing to mutate custody target outside fresh venv regular file: {target_file}"
        )
    try:
        target_file.unlink()
        if case.mode == "symlink":
            assert isinstance(case.payload, Path)
            target_file.symlink_to(case.payload)
        elif case.mode == "bytes":
            assert isinstance(case.payload, bytes)
            target_file.write_bytes(case.payload)
        run_expect_failure(
            [str(context.venv_python), "-B", "-c", case.check_code],
            cwd=context.run_dir,
            env=context.env,
            label=f"python custody negative control ({target_file.name}:{case.mode})",
            expected_text=case.expected_error,
        )
    finally:
        if target_file.exists() or target_file.is_symlink():
            target_file.unlink()
        target_file.write_bytes(case.original_bytes)


def _consumed_custody_cases(
    consumed_file: Path,
    consumed_bytes: bytes,
    decoy_consumed: Path,
) -> tuple[_CustodyCase, ...]:
    pretty_json = (json.dumps(json.loads(consumed_bytes), indent=2) + "\n").encode("utf-8")
    check = (
        "from kamerton_canonical.configuration.consumed_versions import "
        "current_consumed_versions; current_consumed_versions()"
    )
    err = "CanonicalReferenceError"
    return (
        _CustodyCase(consumed_file, consumed_bytes, "missing", None, check, err),
        _CustodyCase(consumed_file, consumed_bytes, "symlink", decoy_consumed, check, err),
        _CustodyCase(consumed_file, consumed_bytes, "bytes", b"\xff\xfe", check, err),
        _CustodyCase(consumed_file, consumed_bytes, "bytes", b"{", check, err),
        _CustodyCase(consumed_file, consumed_bytes, "bytes", pretty_json, check, err),
    )


def _codebook_custody_cases(
    codebook_file: Path,
    codebook_bytes: bytes,
    decoy_codebook: Path,
) -> tuple[_CustodyCase, ...]:
    lines = codebook_bytes.decode("ascii").splitlines()
    bad_first = "00000000" if lines[0] != "00000000" else "00000001"
    bad_hash_bytes = ("\n".join([bad_first, *lines[1:]]) + "\n").encode("ascii")
    truncated_bytes = ("\n".join(lines[:-1]) + "\n").encode("ascii")
    check = "from kamerton_canonical.optimizer.muon.codebook import muon_codebook; muon_codebook()"
    err = "OptimizerError"
    return (
        _CustodyCase(codebook_file, codebook_bytes, "missing", None, check, err),
        _CustodyCase(codebook_file, codebook_bytes, "symlink", decoy_codebook, check, err),
        _CustodyCase(codebook_file, codebook_bytes, "bytes", bad_hash_bytes, check, err),
        _CustodyCase(codebook_file, codebook_bytes, "bytes", truncated_bytes, check, err),
    )


def run_negative_custody_suite(
    context: CustodyContext,
    consumed_module: Path,
    codebook_module: Path,
) -> None:
    """Refuse missing, symlinked, or modified adjacent package data files inside the fresh venv."""
    consumed_file = consumed_module.with_name("consumed-versions.json")
    codebook_file = codebook_module.with_name("muon-linear-momentum-f32-le-u32.hex")
    consumed_bytes = consumed_file.read_bytes()
    codebook_bytes = codebook_file.read_bytes()
    decoy_consumed, decoy_codebook = _plant_decoys(
        context.stage, consumed_module, codebook_module, consumed_bytes, codebook_bytes
    )
    cases = (
        *_consumed_custody_cases(consumed_file, consumed_bytes, decoy_consumed),
        *_codebook_custody_cases(codebook_file, codebook_bytes, decoy_codebook),
    )
    for case in cases:
        _run_negative_custody_case(context, case)
