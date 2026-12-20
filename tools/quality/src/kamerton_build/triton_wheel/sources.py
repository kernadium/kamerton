"""Public binary inputs for the standalone Triton install; the runtime lock owns the hashes."""

from __future__ import annotations

import hashlib
import tempfile
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlsplit
from urllib.request import urlopen

from .. import locks, shared_tools

_RUNTIME_LOCK = "requirements/python_triton-rocm-runtime.lock.txt"
_SOURCES = "tools/quality/triton-rocm-wheel/python_triton-rocm-wheel-sources.urls"
_MINIMUM_WHEEL_FILENAME_FIELDS = 5


@dataclass(frozen=True)
class WheelSource:
    filename: str
    url: str
    digest: str


def binary_sources(root: Path) -> tuple[WheelSource, ...]:
    """Require exactly one matching public wheel URL for every downloaded runtime or pip pin."""
    pins = locks.pinned_archives(root / _RUNTIME_LOCK)
    del pins["rocm"]  # Built from AMD's source archive; never downloaded as a binary wheel.
    pins["pip"] = locks.pinned_archives(root / shared_tools.QUALITY_LOCK)["pip"]
    wheels = []
    for line in (root / _SOURCES).read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        name, url = line.split()
        location = urlsplit(url)
        if location.scheme != "https" or location.netloc not in {
            "files.pythonhosted.org",
            "stable.repo.amd.com",
        }:
            raise ValueError(f"unexpected wheel source for {name}")
        filename = unquote(location.path.rsplit("/", 1)[-1])
        fields = filename.split("-")
        pin = pins.pop(name, None)
        if (
            pin is None
            or len(fields) < _MINIMUM_WHEEL_FILENAME_FIELDS
            or not filename.endswith(".whl")
            or Path(filename).name != filename
            or fields[0].replace("_", "-") != name
            or fields[1] != pin[0]
        ):
            raise ValueError(f"wheel source differs from lock for {name}: {filename}")
        wheels.append(WheelSource(filename, url, pin[1]))
    if pins:
        raise ValueError(f"missing wheel sources for {sorted(pins)}")
    return tuple(wheels)


def fetch_authenticated(source: WheelSource, folder: Path) -> None:
    """Reuse or publish only exact archive bytes; a failed transfer leaves no partial wheel."""
    destination = folder / source.filename
    if destination.is_symlink():
        raise ValueError(f"expected a regular archive: {destination}")
    if destination.exists():
        with destination.open("rb") as existing:
            if hashlib.file_digest(existing, "sha256").hexdigest() != source.digest:
                raise ValueError(f"cached archive hash differs: {source.filename}")
        return
    with tempfile.NamedTemporaryFile(dir=folder, delete_on_close=False) as pending:
        digest = hashlib.sha256()
        with urlopen(source.url, timeout=120) as response:
            while chunk := response.read(1024 * 1024):
                digest.update(chunk)
                pending.write(chunk)
        if digest.hexdigest() != source.digest:
            raise ValueError(f"downloaded archive hash differs: {source.filename}")
        pending.flush()
        # Keep the temporary name until the context exits; readers see only the complete file.
        destination.hardlink_to(pending.name)
