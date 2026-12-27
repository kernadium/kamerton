"""Archive hygiene, README example extraction, and checked process helpers."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import tarfile
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path

from ..registry import BuildError, contained

_EMAIL_PATTERN = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_VERSION_PATTERN = re.compile(r"\d+\.\d+\.\d+\Z", re.ASCII)
_SYMLINK_MODE = 0o120000
_FILE_TYPE_MASK = 0o170000
_REQUIRED_DIRECTORIES = (
    "canonical-reference",
    "src/rust/determinism",
    "src/packaging/rust-kamerton",
)
_REQUIRED_FILES = (
    "VERSION",
    "LICENSE",
    "NOTICE",
    "spec/assets/consumed-versions.json",
    "spec/optimizer-codebooks/muon-linear-momentum-f32-le-u32.hex",
)


class PackageVerifyError(BuildError):
    """Raised when offline package build, archive audit, or consumer verification fails."""

    def __init__(self, message: str) -> None:
        super().__init__(message, 4)


def sha256_bytes(payload: bytes) -> str:
    """Return lowercase hexadecimal SHA-256 of raw bytes."""
    return hashlib.sha256(payload).hexdigest()


def require_full_package_checkout(root: Path) -> str:
    """Ensure every package directory and original custody file is present and return VERSION."""
    for relative_dir in _REQUIRED_DIRECTORIES:
        target = contained(root, relative_dir)
        if target.is_symlink() or not target.is_dir():
            raise PackageVerifyError(
                f"Package verification requires a full checkout; missing directory: {relative_dir}"
            )
    for relative_file in _REQUIRED_FILES:
        target = contained(root, relative_file)
        if target.is_symlink() or not target.is_file():
            raise PackageVerifyError(
                f"Package verification requires a full checkout; missing file: {relative_file}"
            )
    version = (root / "VERSION").read_text(encoding="utf-8").strip()
    if _VERSION_PATTERN.fullmatch(version) is None:
        raise PackageVerifyError(f"VERSION must be major.minor.patch; observed {version!r}")
    return version


def extract_fenced_blocks(markdown_path: Path, language: str) -> tuple[str, ...]:
    """Extract every fenced code block for the given info string from a regular Markdown file."""
    if markdown_path.is_symlink() or not markdown_path.is_file():
        raise PackageVerifyError(
            f"Package README is missing or not a regular file: {markdown_path}"
        )
    lines = markdown_path.read_text(encoding="utf-8").splitlines()
    blocks: list[str] = []
    index = 0
    while index < len(lines):
        stripped = lines[index].strip()
        if not stripped.startswith("```"):
            index += 1
            continue
        fence_len = len(stripped) - len(stripped.lstrip("`"))
        info = stripped[fence_len:].strip()
        closing_fence = "`" * fence_len
        body_lines, index = _collect_fenced_body(lines, index + 1, closing_fence, markdown_path)
        if info == language:
            blocks.append("\n".join(body_lines) + "\n")
    return tuple(blocks)


def _collect_fenced_body(
    lines: Sequence[str],
    start: int,
    closing_fence: str,
    markdown_path: Path,
) -> tuple[list[str], int]:
    body: list[str] = []
    cursor = start
    while cursor < len(lines):
        if lines[cursor].strip() == closing_fence:
            return body, cursor + 1
        body.append(lines[cursor])
        cursor += 1
    raise PackageVerifyError(f"Unclosed fenced code block in {markdown_path}")


def require_single_fenced_block(markdown_path: Path, language: str) -> str:
    """Return the unique fenced code block for language from markdown_path."""
    blocks = extract_fenced_blocks(markdown_path, language)
    if len(blocks) != 1:
        raise PackageVerifyError(
            f"Expected exactly 1 {language!r} fenced example block in {markdown_path}; "
            f"found {len(blocks)}"
        )
    return blocks[0]


def assert_no_emails(text: str, *, context: str) -> None:
    """Fail if text contains any email address."""
    match = _EMAIL_PATTERN.search(text)
    if match is not None:
        raise PackageVerifyError(f"Forbidden email address found in {context}: {match.group(0)!r}")


def _strip_single_tar_prefix(member_name: str, expected_prefix: str, *, label: str) -> str:
    normalized = member_name.lstrip("./")
    if normalized == expected_prefix.rstrip("/"):
        return ""
    if not normalized.startswith(expected_prefix):
        raise PackageVerifyError(
            f"{label}: archive entry {member_name!r} escapes expected prefix {expected_prefix!r}"
        )
    return normalized[len(expected_prefix) :]


def _check_tar_member_headers(member: tarfile.TarInfo, *, label: str) -> None:
    if member.issym() or member.islnk():
        raise PackageVerifyError(f"{label}: archive contains symlink or hardlink {member.name!r}")
    for field_name, field_value in (
        ("uname", member.uname),
        ("gname", member.gname),
        *member.pax_headers.items(),
    ):
        assert_no_emails(str(field_value), context=f"{label} header {member.name}:{field_name}")


def audit_tar_archive(
    archive_path: Path,
    expected_prefix: str,
    expected_files: Mapping[str, bytes],
    *,
    label: str,
    metadata_names: frozenset[str],
) -> tuple[str, ...]:
    """Audit a .tar.gz or .crate archive for hygiene, zero emails, and byte-exact files."""
    seen: set[str] = set()
    observed_files: dict[str, bytes] = {}
    with tarfile.open(archive_path, "r:*") as archive:
        for member in archive.getmembers():
            _check_tar_member_headers(member, label=label)
            inner = _strip_single_tar_prefix(member.name, expected_prefix, label=label)
            if not inner:
                continue
            if inner in seen:
                raise PackageVerifyError(f"{label}: duplicate archive member {inner!r}")
            seen.add(inner)
            if not member.isfile():
                continue
            handle = archive.extractfile(member)
            if handle is None:
                raise PackageVerifyError(f"{label}: unreadable regular member {inner!r}")
            payload = handle.read()
            if inner in expected_files:
                observed_files[inner] = payload
            if inner in metadata_names:
                assert_no_emails(payload.decode("utf-8"), context=f"{label}:{inner}")
    _verify_expected_exact_bytes(observed_files, expected_files, label=label)
    return tuple(sorted(seen))


def _is_zip_symlink(info: zipfile.ZipInfo) -> bool:
    return ((info.external_attr >> 16) & _FILE_TYPE_MASK) == _SYMLINK_MODE


def _match_wheel_key(member_name: str, expected_keys: Mapping[str, bytes]) -> str | None:
    if member_name in expected_keys:
        return member_name
    prefix, separator, remainder = member_name.partition("/")
    if separator and prefix.endswith(".dist-info"):
        wildcard = "*.dist-info/" + remainder
        if wildcard in expected_keys:
            return wildcard
    return None


def audit_wheel_archive(
    wheel_path: Path,
    expected_files: Mapping[str, bytes],
    *,
    label: str,
) -> tuple[str, ...]:
    """Audit a wheel archive for duplicates, symlinks, zero emails, and byte-exact files."""
    seen: set[str] = set()
    observed_files: dict[str, bytes] = {}
    with zipfile.ZipFile(wheel_path, "r") as archive:
        for info in archive.infolist():
            name = info.filename
            if name in seen:
                raise PackageVerifyError(f"{label}: duplicate wheel member {name!r}")
            seen.add(name)
            if _is_zip_symlink(info):
                raise PackageVerifyError(f"{label}: wheel contains symlink {name!r}")
            payload = archive.read(info)
            if name.endswith(("/METADATA", "/WHEEL", "README.md")):
                assert_no_emails(payload.decode("utf-8"), context=f"{label}:{name}")
            matched_key = _match_wheel_key(name, expected_files)
            if matched_key is not None:
                if matched_key in observed_files:
                    raise PackageVerifyError(f"{label}: multiple wheel entries match {matched_key}")
                observed_files[matched_key] = payload
    _verify_expected_exact_bytes(observed_files, expected_files, label=label)
    return tuple(sorted(seen))


def _verify_expected_exact_bytes(
    observed: Mapping[str, bytes],
    expected: Mapping[str, bytes],
    *,
    label: str,
) -> None:
    for expected_name, expected_bytes in expected.items():
        if expected_name not in observed:
            raise PackageVerifyError(f"{label}: required archive entry missing: {expected_name}")
        if observed[expected_name] != expected_bytes:
            raise PackageVerifyError(
                f"{label}: archive entry bytes differ from source: {expected_name}"
            )


def unpack_tar_safely(archive_path: Path, destination: Path, *, label: str) -> Path:
    """Unpack a clean tar archive into destination and return its single top-level directory."""
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "r:*") as archive:
        members = archive.getmembers()
        for member in members:
            if (
                member.issym()
                or member.islnk()
                or member.name.startswith("/")
                or ".." in Path(member.name).parts
            ):
                raise PackageVerifyError(f"{label}: unsafe tar member {member.name!r}")
        archive.extractall(destination, members=members, filter="data")
    entries = [item for item in destination.iterdir() if item.is_dir()]
    if len(entries) != 1:
        raise PackageVerifyError(
            f"{label}: expected 1 unpacked directory in {destination}; found {len(entries)}"
        )
    return entries[0]


def write_cargo_checksum(unpacked_crate_dir: Path, crate_archive: Path) -> str:
    """Write .cargo-checksum.json for a local directory source crate and return its SHA-256."""
    digest = sha256_bytes(crate_archive.read_bytes())
    payload = json.dumps({"files": {}, "package": digest}, separators=(",", ":"))
    (unpacked_crate_dir / ".cargo-checksum.json").write_text(payload, encoding="utf-8")
    return digest


def run_checked(
    argv: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str],
    label: str,
    timeout: int = 300,
) -> subprocess.CompletedProcess[str]:
    """Run a child command without a shell and raise PackageVerifyError on non-zero exit."""
    result = subprocess.run(
        list(argv),
        cwd=cwd,
        env=dict(env),
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()[-1200:]
        raise PackageVerifyError(f"{label} failed with exit code {result.returncode}: {detail}")
    return result


def run_expect_failure(
    argv: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str],
    label: str,
    expected_text: str,
) -> subprocess.CompletedProcess[str]:
    """Run a negative-control command and require non-zero exit mentioning expected_text."""
    result = subprocess.run(
        list(argv),
        cwd=cwd,
        env=dict(env),
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    combined = f"{result.stdout}\n{result.stderr}"
    if result.returncode == 0:
        raise PackageVerifyError(f"{label} succeeded unexpectedly (expected failure)")
    if expected_text not in combined:
        raise PackageVerifyError(
            f"{label} failed without expected text {expected_text!r}: {combined.strip()[-1200:]}"
        )
    return result
