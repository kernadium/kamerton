"""Offline photo builds stay static; live staging inspects, but never runs, the selected pair."""

import shutil
from pathlib import Path

import pytest
from kamerton_quality.docs_site.photo_assets import photo_assets

_SOURCE = Path(__file__).resolve().parents[5] / "tools/docs-site"
_FOLDER = "assets/photographic-memory"
_WASM = Path("build/wasm-optimized/wasm32-unknown-unknown/release/kamerton_wasm.wasm")
_CLIENT = Path("src/rust/wasm/browser/client.mjs")
_SYMBOL = b"kamerton_session_step_batch"
# Standard Wasm binary encoding of one exported nullary function with an empty body.
_MODULE_BYTES = (
    bytes.fromhex("0061736d010000000104016000000302010007")
    + bytes([len(_SYMBOL) + 4, 1, len(_SYMBOL)])
    + _SYMBOL
    + bytes.fromhex("00000a040102000b")
)
_CLIENT_SOURCE = (
    "throw Error('the staging check must not evaluate this module');\n"
    "export function binary32Tensor() {}\n"
    "export async function createTransport() {}\n"
    "export class EngineClient {async trainBatch() {}}\n"
)
_STATIC = {"index.html", "photo.css", "target.png", "plain.png", "waves.png"}
_LIVE = {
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
    "engine.wasm",
    "client.mjs",
}


@pytest.fixture
def engine_root(tmp_path: Path) -> Path:
    root = tmp_path / "engine"
    (root / _WASM).parent.mkdir(parents=True)
    (root / _CLIENT).parent.mkdir(parents=True)
    (root / _WASM).write_bytes(_MODULE_BYTES)
    (root / _CLIENT).write_text(_CLIENT_SOURCE, encoding="utf-8")
    return root


def test_should_stage_the_reference_pictures_without_a_script_when_no_engine_is_selected() -> None:
    # Given: the three reference pictures and the ordinary experiment source.
    folder = _SOURCE / _FOLDER
    # When: the caller selects no browser engine.
    assets = photo_assets(_SOURCE, None)
    # Then: just the static files are staged, with no launch script or changed pixels.
    assert set(assets) == {f"{_FOLDER}/{name}" for name in _STATIC}
    assert b"<script" not in assets[f"{_FOLDER}/index.html"]
    for name in ("target.png", "plain.png", "waves.png"):
        assert assets[f"{_FOLDER}/{name}"] == (folder / name).read_bytes()


def test_should_stage_the_selected_pair_verbatim_when_its_interfaces_are_present(
    engine_root: Path,
) -> None:
    # Given: a test module exporting the session operation and a client with inert declarations.
    expected = {f"{_FOLDER}/{name}" for name in _STATIC | _LIVE}
    # When: the user explicitly selects that pair.
    assets = photo_assets(_SOURCE, engine_root)
    # Then: all live assets are present and the script tag and exact external bytes are preserved.
    assert set(assets) == expected
    assert b'<script defer src="start.js"></script>' in assets[f"{_FOLDER}/index.html"]
    assert assets[f"{_FOLDER}/engine.wasm"] == _MODULE_BYTES
    assert assets[f"{_FOLDER}/client.mjs"].decode() == _CLIENT_SOURCE


@pytest.mark.parametrize("relative", [_WASM, _CLIENT], ids=["missing-module", "missing-client"])
def test_should_name_the_missing_member_when_a_live_pair_is_incomplete(
    engine_root: Path, relative: Path
) -> None:
    # Given: either required member is missing from an otherwise complete fixture.
    (engine_root / relative).unlink()
    # When: the incomplete pair is selected.
    with pytest.raises(ValueError) as refused:
        photo_assets(_SOURCE, engine_root)
    # Then: the message identifies the exact regular file required.
    assert f"missing a regular file: {relative}" in str(refused.value)


def test_should_refuse_the_module_when_the_fresh_step_operation_is_missing(
    engine_root: Path,
) -> None:
    # Given: a well-formed WebAssembly module with no exports.
    (engine_root / _WASM).write_bytes(bytes.fromhex("0061736d01000000"))
    # When: the caller selects it alongside a client with the required declarations.
    with pytest.raises(ValueError) as refused:
        photo_assets(_SOURCE, engine_root)
    # Then: the missing engine operation is named, rather than producing a broken page.
    assert "does not export fresh-batch training" in str(refused.value)


@pytest.mark.parametrize(
    ("original", "replacement", "message"),
    [
        ("function binary32Tensor", "function staleTensor", "must export function binary32Tensor"),
        (
            "function createTransport",
            "function otherTransport",
            "must export function createTransport",
        ),
        ("class EngineClient", "class OtherClient", "must export class EngineClient"),
        ("async trainBatch() {}", "", "must declare the instance method trainBatch"),
        (
            "async trainBatch()",
            "static trainBatch()",
            "must declare the instance method trainBatch",
        ),
        ("async trainBatch()", "get trainBatch()", "must declare the instance method trainBatch"),
        (
            "async trainBatch()",
            "async #trainBatch()",
            "must declare the instance method trainBatch",
        ),
        ("async trainBatch()", "async trainBatch(", "SyntaxError"),
        ("export class", "import 'not-packaged'; export class", "standalone browser module"),
    ],
    ids=[
        "tensor",
        "transport",
        "class",
        "empty",
        "static",
        "getter",
        "private",
        "syntax",
        "import",
    ],
)
def test_should_refuse_a_stale_or_invalid_client_when_staging(
    engine_root: Path, original: str, replacement: str, message: str
) -> None:
    # Given: a selected module with a client missing just one required declaration or syntax token.
    (engine_root / _CLIENT).write_text(
        _CLIENT_SOURCE.replace(original, replacement), encoding="utf-8"
    )
    # When: the client bytes are checked without evaluation.
    with pytest.raises(ValueError) as refused:
        photo_assets(_SOURCE, engine_root)
    # Then: the affected client and the precise cause are reported.
    assert "invalid photo client.mjs" in str(refused.value)
    assert message in str(refused.value)


@pytest.mark.parametrize(
    "relative",
    [_CLIENT, _CLIENT.parent, _WASM, _WASM.parents[2]],
    ids=["client-leaf", "client-parent", "module-leaf", "module-ancestor"],
)
def test_should_refuse_the_pair_when_a_leaf_or_ancestor_is_a_link(
    engine_root: Path, relative: Path
) -> None:
    # Given: a selected path traverses a symlink to exactly the same fixture bytes.
    path = engine_root / relative
    moved = path.rename(engine_root.parent / "redirected")
    path.symlink_to(moved, target_is_directory=moved.is_dir())
    # When: the live pair is staged.
    with pytest.raises(ValueError) as refused:
        photo_assets(_SOURCE, engine_root)
    # Then: the symlink is refused even though its target would have satisfied the check.
    assert "symlink component:" in str(refused.value)
    assert str(relative) in str(refused.value)


def test_should_refuse_a_linked_script_when_the_experiment_is_staged(
    engine_root: Path, tmp_path: Path
) -> None:
    # Given: the authored experiment scripts include a link to a regular JavaScript file.
    source = tmp_path / "docs"
    folder = shutil.copytree(_SOURCE / _FOLDER, source / _FOLDER)
    script = folder / "worker.mjs"
    script.rename(tmp_path / "worker.mjs")
    script.symlink_to(tmp_path / "worker.mjs")
    # When: a live build would otherwise include the linked script.
    with pytest.raises(ValueError) as refused:
        photo_assets(source, engine_root)
    # Then: the error names the affected experiment asset.
    assert f"symlink component: {_FOLDER}/worker.mjs" in str(refused.value)


def test_should_rewrite_docs_stylesheet_link_when_a_built_stylesheet_is_supplied() -> None:
    # Given: a built checksummed docs stylesheet path relative to the site root.
    built_stylesheet = "assets/site.0123456789abcdef.css"
    # When: the photo experiment is staged for a full docs build.
    assets = photo_assets(_SOURCE, None, stylesheet=built_stylesheet)
    # Then: index.html points at the built docs stylesheet instead of the source path.
    html = assets[f"{_FOLDER}/index.html"].decode()
    assert f'href="../../{built_stylesheet}"' in html
    assert 'href="../site.css"' not in html
