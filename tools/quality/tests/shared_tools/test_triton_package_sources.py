"""Triton downloads obey the runtime lock; the ROCm meta-wheel is built, not fetched."""

import hashlib
import re
import shlex
import subprocess
import zipfile
from collections.abc import Callable
from io import BytesIO
from pathlib import Path

import pytest
from kamerton_build import locks, shared_tools
from kamerton_build.triton_wheel import rocm_wheel as recipe
from kamerton_build.triton_wheel import sources

_ROOT = Path(__file__).resolve().parents[4]


def test_should_match_all_binary_archives_when_reading_public_sources() -> None:
    # Given: the runtime and the installer have separate hash locks.
    expected = locks.pinned_archives(_ROOT / "requirements/python_triton-rocm-runtime.lock.txt")
    expected.pop("rocm")
    expected["pip"] = locks.pinned_archives(_ROOT / shared_tools.QUALITY_LOCK)["pip"]
    # When: setup reads the published binary sources.
    wheels = sources.binary_sources(_ROOT)
    observed = {wheel.filename.split("-")[0].replace("_", "-"): wheel.digest for wheel in wheels}
    # Then: only the source-built ROCm wheel is absent and every downloaded file is pinned.
    assert observed == {name: digest for name, (_version, digest) in expected.items()}


@pytest.mark.parametrize(
    ("change", "message"),
    (
        pytest.param(
            lambda text: text.replace(
                "https://stable.repo.amd.com/", "http://stable.repo.amd.com/", 1
            ),
            "unexpected wheel source",
            id="http-refused",
        ),
        pytest.param(
            lambda text: text.replace(
                "https://stable.repo.amd.com/", "https://example.invalid/", 1
            ),
            "unexpected wheel source",
            id="unknown-host-refused",
        ),
        pytest.param(
            lambda text: text.replace(
                "amd_torch_device_gfx1151-2.15.0%2B",
                "amd_torch_device_gfx1151-2.14.0%2B",
                1,
            ),
            "wheel source differs from lock",
            id="wrong-version-refused",
        ),
        pytest.param(
            lambda text: text + text.splitlines()[2] + "\n",
            "wheel source differs from lock",
            id="duplicate-refused",
        ),
    ),
)
def test_should_refuse_a_public_source_when_it_does_not_match_the_locked_inventory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: Callable[[str], str],
    message: str,
) -> None:
    # Given: one source URL defect in an otherwise exact package inventory.
    source_list = tmp_path / "wheel-sources.txt"
    source_list.write_text(change((_ROOT / sources._SOURCES).read_text()))
    monkeypatch.setattr(sources, "_SOURCES", str(source_list))
    # When: the visitor reads the declared wheel sources.
    # Then: the defective source URL or inventory mismatch is refused.
    with pytest.raises(ValueError, match=message):
        sources.binary_sources(_ROOT)


def test_should_reject_a_changed_rocm_digest_when_creating_the_package_folder(
    tmp_path: Path,
) -> None:
    # Given: a runtime lock that differs from the independently pinned ROCm archive.
    original = (_ROOT / sources._RUNTIME_LOCK).read_text()
    altered = original.replace(recipe._EXPECTED_WHEEL_SHA256, "0" * 64)
    lock = tmp_path / "runtime.lock"
    lock.write_text(altered)
    packages = tmp_path / "packages"
    # When: setup prepares the offline package folder.
    with pytest.raises(ValueError, match="does not match the approved archive"):
        recipe.prepare_packages(_ROOT, packages, lock)
    # Then: no download or partial package folder was created.
    assert not packages.exists()


def test_should_prepare_all_pinned_archives_when_package_folder_is_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a clean install folder and source bytes supplied through an authenticated seam.
    packages = tmp_path / "empty-packages"
    fetched: list[str] = []

    def prepare_rocm(folder: Path, digest: str) -> None:
        assert digest == recipe._EXPECTED_WHEEL_SHA256
        (folder / recipe._WHEEL_NAME).write_bytes(b"verified build fixture")

    def fetch(source: sources.WheelSource, folder: Path) -> None:
        fetched.append(source.filename)
        (folder / source.filename).write_bytes(source.digest.encode())

    monkeypatch.setattr(recipe, "prepare_rocm_wheel", prepare_rocm)
    monkeypatch.setattr(recipe, "fetch_authenticated", fetch)
    # When: setup fills the declared folder without an existing cache.
    recipe.prepare_packages(
        _ROOT, packages, _ROOT / "requirements/python_triton-rocm-runtime.lock.txt"
    )
    # Then: one source-built ROCm wheel and every locked binary archive are present.
    sources_expected = sources.binary_sources(_ROOT)
    assert fetched == [source.filename for source in sources_expected]
    assert {path.name for path in packages.iterdir()} == {
        source.filename for source in sources_expected
    } | {recipe._WHEEL_NAME}


def test_should_refuse_an_unexpected_package_file_when_preparing_archives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: an existing install folder containing an undeclared file.
    packages = tmp_path / "packages"
    packages.mkdir()
    (packages / "unrelated.txt").write_text("not a package archive")
    monkeypatch.setattr(
        recipe,
        "prepare_rocm_wheel",
        lambda *_args: pytest.fail("unexpected folder contents reached the build"),
    )
    # When: setup validates the folder before using it.
    # Then: the unexpected file is refused before any archive build starts.
    with pytest.raises(ValueError, match="unexpected files in Triton package folder"):
        recipe.prepare_packages(
            _ROOT, packages, _ROOT / "requirements/python_triton-rocm-runtime.lock.txt"
        )


def test_should_reject_a_wrong_cached_rocm_wheel_when_reusing_cache(tmp_path: Path) -> None:
    # Given: a package folder under a spaced checkout path with mismatched cached wheel bytes.
    packages = tmp_path / "visitor work" / "packages"
    packages.mkdir(parents=True)
    cached = packages / recipe._WHEEL_NAME
    original_bytes = b"not the approved archive"
    cached.write_bytes(original_bytes)
    # When: the build recipe considers reusing the wheel.
    with pytest.raises(ValueError, match="cached ROCm wheel differs from the locked digest") as exc:
        recipe.prepare_rocm_wheel(packages, recipe._EXPECTED_WHEEL_SHA256)
    # Then: the mismatched cached wheel is refused untouched with a shell-safe no-clobber move hint.
    message = str(exc.value)
    assert message.startswith(
        f"cached ROCm wheel differs from the locked digest: {cached}; "
        f"move it outside {packages} (for example: "
    )
    match = re.search(r"\(for example: (.+)\) and rerun ", message)
    assert match is not None
    assert shlex.split(match.group(1)) == [
        "mv",
        "-n",
        "--",
        str(cached),
        f"{packages.parent}/",
    ]
    assert "./kamerton setup --engine python_triton" in message
    assert cached.read_bytes() == original_bytes


def _stub_rebuild(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    compress_type: int,
) -> tuple[Path, bytes, str]:
    packages = tmp_path / "packages"
    packages.mkdir()
    template = tmp_path / "template.whl"
    with zipfile.ZipFile(template, "w") as archive:
        archive.writestr(
            zipfile.ZipInfo("stored.py"),
            b"stored content\n",
            compress_type=zipfile.ZIP_STORED,
        )
        archive.writestr(
            zipfile.ZipInfo("member.py"),
            b"member content\n" * 16,
            compress_type=compress_type,
        )
    payload = template.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(recipe, "_select_builder_python", lambda _packages: "/usr/bin/python3.14")
    monkeypatch.setattr(
        recipe,
        "fetch_authenticated",
        lambda source, folder: (folder / source.filename).write_bytes(b"fixture"),
    )

    def build_once(
        work: Path,
        _inputs: Path,
        _source: Path,
        *,
        python_executable: str | None = None,
    ) -> Path:
        assert python_executable == "/usr/bin/python3.14"
        out = work / "out"
        out.mkdir(parents=True)
        wheel = out / recipe._WHEEL_NAME
        wheel.write_bytes(payload)
        return wheel

    monkeypatch.setattr(recipe, "_build_once", build_once)
    return packages, payload, digest


def test_should_refuse_a_compressed_member_when_rebuilding_the_rocm_wheel(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a rebuilt wheel whose digest matches, but one member is compressed (DEFLATED).
    packages, _payload, digest = _stub_rebuild(tmp_path, monkeypatch, zipfile.ZIP_DEFLATED)
    # When: prepare_rocm_wheel verifies the rebuilt archives.
    with pytest.raises(
        ValueError,
        match=r"must store every member uncompressed \(ZIP_STORED\).*member\.py",
    ):
        recipe.prepare_rocm_wheel(packages, digest)
    # Then: the compressed member is refused even with a matching digest and nothing is published.
    assert not (packages / recipe._WHEEL_NAME).exists()


def test_should_accept_an_uncompressed_wheel_when_rebuilding_the_rocm_wheel(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a rebuilt wheel whose members are all stored uncompressed (ZIP_STORED).
    packages, payload, digest = _stub_rebuild(tmp_path, monkeypatch, zipfile.ZIP_STORED)
    # When: prepare_rocm_wheel verifies the rebuilt archives.
    recipe.prepare_rocm_wheel(packages, digest)
    # Then: the uncompressed wheel is published into the package folder verbatim.
    assert (packages / recipe._WHEEL_NAME).read_bytes() == payload


def test_should_normalize_the_wheel_build_environment_when_building_for_a_visitor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: caller identity, temp paths, timezone, mask, and device visibility vary.
    work = tmp_path / "visitor work folder"
    work.mkdir()
    inputs = work / "inputs"
    inputs.mkdir()
    source = work / recipe._SOURCE.filename
    source.write_bytes(b"authenticated source fixture")
    monkeypatch.setenv("HOME", "/different-user/home")
    monkeypatch.setenv("TMPDIR", "/different-user/tmp")
    monkeypatch.setenv("TZ", "Pacific/Honolulu")
    monkeypatch.setenv("USER", "visitor")
    monkeypatch.setenv("LOGNAME", "visitor")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("ROCM_PATH", "/visitor/rocm")
    observed: dict[str, object] = {}

    def run(command: list[str], **options: object) -> None:
        observed.update(options)
        observed["command"] = list(command)
        output = Path(command[command.index("-w") + 1])
        (output / recipe._WHEEL_NAME).write_bytes(b"wheel fixture")

    monkeypatch.setattr(subprocess, "run", run)
    # When: the build command is assembled for a different work folder.
    recipe._build_once(work, inputs, source)
    # Then: only normalized identity-independent inputs reach the build process.
    command = observed["command"]
    assert isinstance(command, list)
    assert "--config-settings=--build-option=--compression=stored" in command
    environment = observed["env"]
    assert isinstance(environment, dict)
    assert environment["HOME"] == str(work / "home")
    assert environment["TMPDIR"] == str(work / "tmp")
    assert environment["TZ"] == "UTC"
    assert environment["PATH"] == "/visitor/rocm/bin:/usr/bin:/bin"
    assert environment["PYTHONHASHSEED"] == "0"
    assert environment["HIP_VISIBLE_DEVICES"] == "-1"
    assert environment["ROCR_VISIBLE_DEVICES"] == "-1"
    assert environment["CUDA_VISIBLE_DEVICES"] == ""
    assert "USER" not in environment and "LOGNAME" not in environment
    assert observed["umask"] == recipe._BUILD_UMASK
    assert observed["timeout"] == recipe._BUILD_SECONDS


@pytest.mark.parametrize(
    "invalid", (pytest.param(True, id="wrong-bytes"), pytest.param(False, id="matching-bytes"))
)
def test_should_only_publish_verified_downloads_when_filling_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, invalid: bool
) -> None:
    # Given: the URL returns either the locked bytes or another valid-looking download.
    payload = b"locked archive"
    source = sources.WheelSource(
        "file.whl", "https://example.invalid/a", hashlib.sha256(payload).hexdigest()
    )
    monkeypatch.setattr(
        sources, "urlopen", lambda *_args, **_kwargs: BytesIO(b"other" if invalid else payload)
    )
    # When: setup stages the archive.
    if invalid:
        with pytest.raises(ValueError, match="downloaded archive hash differs"):
            sources.fetch_authenticated(source, tmp_path)
    else:
        sources.fetch_authenticated(source, tmp_path)
    # Then: no partial download survives, and an existing verified file needs no network.
    if invalid:
        assert list(tmp_path.iterdir()) == []
    else:
        monkeypatch.setattr(
            sources, "urlopen", lambda *_args, **_kwargs: pytest.fail("unexpected download")
        )
        sources.fetch_authenticated(source, tmp_path)
        assert (tmp_path / source.filename).read_bytes() == payload
