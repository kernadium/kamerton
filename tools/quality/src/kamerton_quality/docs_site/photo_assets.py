"""The standalone photo experiment: offline pictures, or an explicitly supplied browser engine."""

import subprocess
from pathlib import Path

from .node_runtime import node_executable
from .render import check_links

PHOTO_FOLDER = "assets/photographic-memory"
_LAUNCH = b'<script defer src="start.js"></script>'
_SITE_STYLESHEET = b'href="../site.css"'
_STATIC = ("index.html", "photo.css", "plain.png", "target.png", "waves.png")
_SCRIPTS = (
    "start.js",
    "page.mjs",
    "worker.mjs",
    "engine-loader.mjs",
    "cadence.mjs",
    "edges.mjs",
    "image-file.mjs",
    "picture-sources.mjs",
    "pixels.mjs",
    "progress.mjs",
    "saved.mjs",
    "settings.mjs",
    "size-readout.mjs",
)
_MODULE = Path("build/wasm-optimized/wasm32-unknown-unknown/release/kamerton_wasm.wasm")
_CLIENT = Path("src/rust/wasm/browser/client.mjs")


def _input_bytes(root: Path, relative: Path) -> bytes:
    path = root / relative
    if any(part.is_symlink() for part in (path, *path.parents) if part.is_relative_to(root)):
        raise ValueError(f"photo asset has a symlink component: {relative}")
    if not path.is_file():
        raise ValueError(f"photo asset is missing a regular file: {relative}")
    return path.read_bytes()


def photo_assets(
    source: Path, engine_root: Path | None, *, stylesheet: str | None = None
) -> dict[str, bytes]:
    """Stage the selected files; the ordinary site manifest binds all their emitted bytes."""
    folder = Path(PHOTO_FOLDER)
    files = {name: _input_bytes(source, folder / name) for name in _STATIC}
    if files["index.html"].count(_LAUNCH) != 1:
        raise ValueError("photo experiment requires one local start script")
    if files["index.html"].count(_SITE_STYLESHEET) != 1:
        raise ValueError("photo experiment requires one docs stylesheet link")
    stylesheet_link = "../site.css"
    if stylesheet is not None:
        stylesheet_link = f"../../{stylesheet}"
        files["index.html"] = files["index.html"].replace(
            _SITE_STYLESHEET, f'href="{stylesheet_link}"'.encode()
        )
    if engine_root is None:
        # Even over HTTP this version is fully static: no request for an absent module.
        files["index.html"] = files["index.html"].replace(_LAUNCH, b"")
    else:
        for name in _SCRIPTS:
            files[name] = _input_bytes(source, folder / name)
        for name, relative in (("engine.wasm", _MODULE), ("client.mjs", _CLIENT)):
            files[name] = _input_bytes(engine_root, relative)
        for name in ("engine.wasm", "client.mjs"):
            check = subprocess.run(
                [
                    node_executable(source.parent.parent),
                    "--expose-internals",
                    source / "build-tools/check-photo-module.mjs",
                    name,
                ],
                input=files[name],
                capture_output=True,
                timeout=30,
                check=False,
            )
            if check.returncode:
                raise ValueError(f"invalid photo {name}: " + check.stderr.decode(errors="replace"))
    check_links(
        {"index.html": files["index.html"].decode()},
        [
            *files,
            "../../index.html",
            "../../watch-training.html",
            "../../why-a-loss.html",
            stylesheet_link,
        ],
    )
    return {f"{PHOTO_FOLDER}/{name}": data for name, data in files.items()}
