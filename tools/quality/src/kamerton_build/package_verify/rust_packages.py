"""Offline Rust crate packaging, archive audit, local directory source, and consumer checks."""

from __future__ import annotations

import os
import shutil
import tarfile
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from kamerton_quality.coverage_execution.coverage_environment_hosts import selected_rust_tools
from kamerton_quality.gate_registry import RegistryError

from .archive import (
    PackageVerifyError,
    audit_tar_archive,
    require_single_fenced_block,
    run_checked,
    run_expect_failure,
    sha256_bytes,
    unpack_tar_safely,
    write_cargo_checksum,
)

_CRATE_METADATA_NAMES = frozenset(
    {"Cargo.toml", "Cargo.toml.orig", "README.md", ".cargo_vcs_info.json"}
)
_CRATES_IO_SOURCE = "registry+https://github.com/rust-lang/crates.io-index"
_ENV_CANDIDATES = (Path("/usr/bin/env"), Path("/bin/env"))


def _resolve_env_executable() -> Path:
    found = shutil.which("env")
    candidates = [Path(found)] if found is not None else list(_ENV_CANDIDATES)
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate.resolve(strict=True)
    raise PackageVerifyError("Cannot locate canonical env executable for closed-PATH Rust child")


def _toolchain_binaries(
    tools: Mapping[str, str],
    rust_toolchain: str | None,
) -> tuple[str, Path, Path, Path]:
    if rust_toolchain is None:
        cargo_bin = Path(tools["cargo_executable"]).resolve(strict=True)
        rustc_bin = Path(tools["rustc_executable"]).resolve(strict=True)
        rustdoc_bin = rustc_bin.with_name("rustdoc").resolve(strict=True)
        return tools["channel"], cargo_bin, rustc_bin, rustdoc_bin
    bin_dir = (
        Path(tools["rustup_home"]) / "toolchains" / f"{rust_toolchain}-x86_64-unknown-linux-gnu/bin"
    )
    cargo_bin = (bin_dir / "cargo").resolve(strict=True)
    rustc_bin = (bin_dir / "rustc").resolve(strict=True)
    rustdoc_bin = (bin_dir / "rustdoc").resolve(strict=True)
    for binary in (cargo_bin, rustc_bin, rustdoc_bin):
        if not binary.is_file() or not os.access(binary, os.X_OK):
            raise PackageVerifyError(f"Requested Rust toolchain binary unavailable: {binary}")
    return rust_toolchain, cargo_bin, rustc_bin, rustdoc_bin


def _resolve_rust_environment(
    root: Path,
    stage: Path,
    *,
    rust_toolchain: str | None = None,
) -> tuple[str, dict[str, str], str]:
    try:
        tools = selected_rust_tools(root)
    except RegistryError as error:
        raise PackageVerifyError(f"Staged Rust tools unavailable: {error}") from error
    pinned_channel = tomllib.loads(
        (root / "src/rust/rust-toolchain.toml").read_text(encoding="utf-8")
    )["toolchain"]["channel"]
    if rust_toolchain is None and tools["channel"] != pinned_channel:
        raise PackageVerifyError(
            f"Staged Rust channel {tools['channel']!r} differs from pinned {pinned_channel!r}"
        )
    channel, cargo_bin, rustc_bin, rustdoc_bin = _toolchain_binaries(tools, rust_toolchain)
    tool_dir = stage / "rust-bin"
    tool_dir.mkdir(parents=True, exist_ok=True)
    hosts = {
        "cargo": cargo_bin,
        "rustc": rustc_bin,
        "rustdoc": rustdoc_bin,
        "cc": Path(tools["c_compiler_executable"]).resolve(strict=True),
        "ld": Path(tools["native_ld_executable"]).resolve(strict=True),
        "env": _resolve_env_executable(),
    }
    for name, target in hosts.items():
        link = tool_dir / name
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(target)
    rust_home = stage / "rust-home"
    rust_home.mkdir(parents=True, exist_ok=True)
    env = {
        "CARGO_HOME": tools["cargo_home"],
        "RUSTUP_HOME": tools["rustup_home"],
        "PATH": str(tool_dir),
        "RUSTC": str(rustc_bin),
        "RUSTDOC": str(rustdoc_bin),
        "CC": str(hosts["cc"]),
        "CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER": tools["native_linker_executable"],
        "CARGO_NET_OFFLINE": "true",
        "RUSTUP_AUTO_INSTALL": "0",
        "HOME": str(rust_home),
        "LC_ALL": "C.UTF-8",
        "SOURCE_DATE_EPOCH": "0",
        "TZ": "UTC",
    }
    return str(cargo_bin), env, channel


def _directory_source_args(vendor_dir: Path) -> list[str]:
    return [
        "--config",
        'source.crates-io.replace-with="local"',
        "--config",
        f'source.local.directory="{vendor_dir.as_posix()}"',
    ]


def _write_consumer_crate(
    consumer_dir: Path,
    package_name: str,
    dependency_line: str,
    main_source: str,
) -> Path:
    src_dir = consumer_dir / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    manifest = (
        "[package]\n"
        f'name = "{package_name}"\n'
        'version = "0.1.0"\n'
        'edition = "2024"\n\n'
        "[dependencies]\n"
        f"{dependency_line}\n"
    )
    (consumer_dir / "Cargo.toml").write_text(manifest, encoding="utf-8")
    (src_dir / "main.rs").write_text(main_source, encoding="utf-8")
    return consumer_dir


def _verify_front_crate_lockfile(
    crate_archive: Path,
    version: str,
    determinism_sha256: str,
) -> None:
    lock_member = f"kamerton-{version}/Cargo.lock"
    with tarfile.open(crate_archive, "r:gz") as archive:
        names = archive.getnames()
        if lock_member not in names:
            raise PackageVerifyError(f"kamerton crate is missing required {lock_member}")
        handle = archive.extractfile(lock_member)
        if handle is None:
            raise PackageVerifyError("kamerton crate Cargo.lock is unreadable")
        lock_doc = tomllib.loads(handle.read().decode("utf-8"))
    packages = [
        pkg
        for pkg in lock_doc.get("package", [])
        if pkg.get("name") == "kamerton-determinism" and pkg.get("version") == version
    ]
    if len(packages) != 1:
        raise PackageVerifyError(
            f"kamerton crate Cargo.lock must pin kamerton-determinism {version}"
        )
    entry = packages[0]
    if entry.get("source") != _CRATES_IO_SOURCE or entry.get("checksum") != determinism_sha256:
        raise PackageVerifyError(
            "kamerton crate Cargo.lock source or checksum differs from kamerton-determinism"
        )


@dataclass(frozen=True, slots=True)
class _RustContext:
    root: Path
    stage: Path
    vendor_dir: Path
    cargo_bin: str
    env: Mapping[str, str]
    version: str


def _verify_determinism_consumers(context: _RustContext) -> None:
    readme_example = require_single_fenced_block(
        context.root / "src/rust/determinism/README.md", "rust"
    )
    readme_crate = _write_consumer_crate(
        context.stage / "rust-consumer-readme",
        "determinism-readme-example",
        f'kamerton-determinism = "={context.version}"',
        readme_example,
    )
    consumer_env = {**context.env, "CARGO_TARGET_DIR": str(context.stage / "rust-consumer-target")}
    readme_out = run_checked(
        [
            context.cargo_bin,
            "run",
            "--quiet",
            "--offline",
            *_directory_source_args(context.vendor_dir),
        ],
        cwd=readme_crate,
        env=consumer_env,
        label="kamerton-determinism README rust example",
    ).stdout.strip()
    if readme_out != "0.39904642":
        raise PackageVerifyError(
            f"kamerton-determinism README example output differed: {readme_out!r}"
        )

    default_probe = _write_consumer_crate(
        context.stage / "rust-consumer-no-test-support",
        "determinism-default-check",
        f'kamerton-determinism = "={context.version}"',
        (
            "fn main() {\n"
            "    let _ = kamerton_determinism::test_support::assert_assigned_streams_retained;\n"
            "}\n"
        ),
    )
    run_expect_failure(
        [context.cargo_bin, "check", "--offline", *_directory_source_args(context.vendor_dir)],
        cwd=default_probe,
        env=consumer_env,
        label="kamerton-determinism default feature hides test_support",
        expected_text="test_support",
    )

    enabled_probe = _write_consumer_crate(
        context.stage / "rust-consumer-with-test-support",
        "determinism-test-support-check",
        f'kamerton-determinism = {{ version = "={context.version}", features = ["test-support"] }}',
        (
            "fn main() {\n"
            "    kamerton_determinism::test_support::assert_assigned_streams_retained(\n"
            "        kamerton_determinism::construct_stream,\n"
            "    );\n"
            "}\n"
        ),
    )
    run_checked(
        [
            context.cargo_bin,
            "run",
            "--quiet",
            "--offline",
            *_directory_source_args(context.vendor_dir),
        ],
        cwd=enabled_probe,
        env=consumer_env,
        label="kamerton-determinism test-support opt-in consumer",
    )


def _verify_front_consumers(context: _RustContext) -> None:
    front_readme = (context.root / "src/packaging/rust-kamerton/README.md").read_text(
        encoding="utf-8"
    )
    for token in ("kamerton::determinism", "kamerton-determinism"):
        if token not in front_readme:
            raise PackageVerifyError(
                f"src/packaging/rust-kamerton/README.md must mention {token!r}"
            )
    consumer_env = {**context.env, "CARGO_TARGET_DIR": str(context.stage / "rust-consumer-target")}
    cold_consumer = _write_consumer_crate(
        context.stage / "rust-consumer-front",
        "kamerton-front-consumer",
        f'kamerton = "={context.version}"',
        (
            "fn main() {\n"
            "    let words = kamerton::determinism::philox4x32_10([0; 4], [0; 2]);\n"
            "    assert_eq!(words, [0x6627_e8d5, 0xe169_c58d, 0xbc57_ac4c, 0x9b00_dbd8]);\n"
            "}\n"
        ),
    )
    run_checked(
        [
            context.cargo_bin,
            "run",
            "--quiet",
            "--offline",
            *_directory_source_args(context.vendor_dir),
        ],
        cwd=cold_consumer,
        env=consumer_env,
        label="cold kamerton Rust front consumer",
    )

    no_ts_consumer = _write_consumer_crate(
        context.stage / "rust-consumer-front-no-ts",
        "kamerton-front-no-ts",
        f'kamerton = "={context.version}"',
        (
            "fn main() {\n"
            "    let _ = kamerton::determinism::test_support::assert_assigned_streams_retained;\n"
            "}\n"
        ),
    )
    run_expect_failure(
        [context.cargo_bin, "check", "--offline", *_directory_source_args(context.vendor_dir)],
        cwd=no_ts_consumer,
        env=consumer_env,
        label="kamerton Rust front hides test_support by default",
        expected_text="test_support",
    )

    half_vendor = context.stage / "rust-half-vendor"
    shutil.copytree(
        context.vendor_dir / f"kamerton-{context.version}",
        half_vendor / f"kamerton-{context.version}",
    )
    half_consumer = _write_consumer_crate(
        context.stage / "rust-consumer-half",
        "kamerton-half-negative",
        f'kamerton = "={context.version}"',
        "fn main() { let _ = kamerton::determinism::philox4x32_10([0; 4], [0; 2]); }\n",
    )
    run_expect_failure(
        [context.cargo_bin, "check", "--offline", *_directory_source_args(half_vendor)],
        cwd=half_consumer,
        env={**context.env, "CARGO_TARGET_DIR": str(context.stage / "rust-half-target")},
        label="post-publication-safe negative control omitting kamerton-determinism",
        expected_text="no matching package named `kamerton-determinism` found",
    )


def _package_and_verify_determinism(
    context: _RustContext,
    *,
    license_bytes: bytes,
    notice_bytes: bytes,
) -> tuple[Path, tuple[str, ...], str]:
    det_target = context.stage / "rust-det-target"
    run_checked(
        [
            context.cargo_bin,
            "package",
            "--manifest-path",
            "src/rust/Cargo.toml",
            "-p",
            "kamerton-determinism",
            "--locked",
            "--offline",
        ],
        cwd=context.root,
        env={**context.env, "CARGO_TARGET_DIR": str(det_target)},
        label="cargo package kamerton-determinism",
    )
    det_crate = det_target / f"package/kamerton-determinism-{context.version}.crate"
    det_members = audit_tar_archive(
        det_crate,
        f"kamerton-determinism-{context.version}/",
        {
            "LICENSE": license_bytes,
            "NOTICE": notice_bytes,
            "README.md": (context.root / "src/rust/determinism/README.md").read_bytes(),
        },
        label="kamerton-determinism crate",
        metadata_names=_CRATE_METADATA_NAMES,
    )
    det_unpacked = unpack_tar_safely(
        det_crate, context.vendor_dir, label="unpack kamerton-determinism"
    )
    det_sha256 = write_cargo_checksum(det_unpacked, det_crate)
    run_checked(
        [context.cargo_bin, "test", "--offline"],
        cwd=det_unpacked,
        env={**context.env, "CARGO_TARGET_DIR": str(context.stage / "rust-det-test-target")},
        label="unpacked kamerton-determinism cargo test (including doctests)",
    )
    _verify_determinism_consumers(context)
    return det_crate, det_members, det_sha256


def _package_and_verify_front_crate(
    context: _RustContext,
    *,
    license_bytes: bytes,
    notice_bytes: bytes,
    det_sha256: str,
) -> tuple[Path, tuple[str, ...], str]:
    front_target = context.stage / "rust-front-target"
    run_checked(
        [
            context.cargo_bin,
            "package",
            "--manifest-path",
            "src/packaging/rust-kamerton/Cargo.toml",
            "--offline",
            *_directory_source_args(context.vendor_dir),
        ],
        cwd=context.root,
        env={**context.env, "CARGO_TARGET_DIR": str(front_target)},
        label="cargo package kamerton",
    )
    front_crate = front_target / f"package/kamerton-{context.version}.crate"
    front_members = audit_tar_archive(
        front_crate,
        f"kamerton-{context.version}/",
        {
            "LICENSE": license_bytes,
            "NOTICE": notice_bytes,
            "README.md": (context.root / "src/packaging/rust-kamerton/README.md").read_bytes(),
            "src/lib.rs": (context.root / "src/packaging/rust-kamerton/src/lib.rs").read_bytes(),
        },
        label="kamerton crate",
        metadata_names=_CRATE_METADATA_NAMES,
    )
    _verify_front_crate_lockfile(front_crate, context.version, det_sha256)
    front_staged = unpack_tar_safely(
        front_crate, context.stage / "rust-unpack-front", label="unpack kamerton crate"
    )
    front_unpacked = context.vendor_dir / front_staged.name
    if front_unpacked.exists():
        raise PackageVerifyError(
            f"Unexpected pre-existing crate folder in vendor: {front_unpacked}"
        )
    shutil.move(str(front_staged), str(front_unpacked))
    front_sha256 = write_cargo_checksum(front_unpacked, front_crate)
    _verify_front_consumers(context)
    return front_crate, front_members, front_sha256


def verify_rust_packages(
    root: Path,
    stage: Path,
    version: str,
    *,
    rust_toolchain: str | None = None,
) -> dict[str, object]:
    """Package, audit, test unpacked, and verify kamerton-determinism and Rust kamerton."""
    license_bytes = (root / "LICENSE").read_bytes()
    notice_bytes = (root / "NOTICE").read_bytes()
    cargo_bin, env, active_channel = _resolve_rust_environment(
        root, stage, rust_toolchain=rust_toolchain
    )
    rust_context = _RustContext(
        root=root,
        stage=stage,
        vendor_dir=stage / "rust-vendor",
        cargo_bin=cargo_bin,
        env=env,
        version=version,
    )
    det_crate, det_members, det_sha256 = _package_and_verify_determinism(
        rust_context, license_bytes=license_bytes, notice_bytes=notice_bytes
    )
    front_crate, front_members, front_sha256 = _package_and_verify_front_crate(
        rust_context,
        license_bytes=license_bytes,
        notice_bytes=notice_bytes,
        det_sha256=det_sha256,
    )
    front_bytes = front_crate.read_bytes()
    return {
        "rust_channel": active_channel,
        "kamerton_determinism_crate_sha256": det_sha256,
        "kamerton_crate_sha256": front_sha256,
        "kamerton_determinism_crate_files": list(det_members),
        "kamerton_crate_files": list(front_members),
        "kamerton_crate_size_bytes": len(front_bytes),
        "kamerton_determinism_crate_size_bytes": len(det_crate.read_bytes()),
        "kamerton_crate_digest_check": sha256_bytes(front_bytes),
    }
