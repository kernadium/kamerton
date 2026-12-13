"""Explainer film bundling, narration audio authentication, and workflow staging tests."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import tarfile
from pathlib import Path

import pytest
from kamerton_quality.docs_site.build import products
from kamerton_quality.docs_site.bundle import bundle
from kamerton_quality.docs_site.narration.audio import (
    AUDIO_MANIFEST_SCHEMA,
    AUDIO_OUTPUT_PREFIX,
    EXPECTED_VOICE,
    MAX_MP3_TOTAL_BYTES,
    NarrationAudioConfig,
    render_caption_text,
    verify_narration_audio,
)
from kamerton_quality.docs_site.node_runtime import node_executable
from kamerton_quality.docs_site.output import check_site, write_site

from tools.quality.tests.docs_site.build_test_support import (
    REPO_ROOT,
    create_docs_repository,
    registered_data,
)

_WORKFLOW_PATH = REPO_ROOT / ".github/workflows/pages.yml"
_EXPECTED_CLIP_COUNT = 154
_MPEG2_L3_XING_HEADER = bytes.fromhex("fff384c0")
_MPEG2_L3_48K_HEADER = bytes.fromhex("fff364c0")
_MPEG2_L3_64K_HEADER = bytes.fromhex("fff384c0")
_XING_FRAME_BYTES = 192
_AUDIO_FRAME_BYTES = 144


def _valid_mp3_bytes(audio_frames: int = 2) -> bytes:
    """Build a minimal valid MPEG-2 Layer III 24 kHz mono 48 kbps MP3 with Info/Xing header."""
    frame_zero = bytearray(_XING_FRAME_BYTES)
    frame_zero[0:4] = _MPEG2_L3_XING_HEADER
    frame_zero[13:17] = b"Info"
    frame_zero[17:21] = (0x0000000F).to_bytes(4, "big")
    frame_zero[21:25] = audio_frames.to_bytes(4, "big")
    total_bytes = _XING_FRAME_BYTES + audio_frames * _AUDIO_FRAME_BYTES
    frame_zero[25:29] = total_bytes.to_bytes(4, "big")
    frame_zero[133:142] = b"Lavf lame"
    audio_frame = bytearray(_AUDIO_FRAME_BYTES)
    audio_frame[0:4] = _MPEG2_L3_48K_HEADER
    return bytes(frame_zero) + bytes(audio_frame) * audio_frames


def _build_synthetic_audio_bundle(
    destination: Path,
    source: Path,
    *,
    audio_frames: int = 2,
) -> tuple[Path, dict[str, object]]:
    """Create a complete verified 154-clip synthetic audio tree matching live narration.json."""
    narration = json.loads((source / "data/explainer/narration.json").read_bytes())
    trace = json.loads((source / "data/explainer/trace.json").read_bytes())
    sample_mp3 = _valid_mp3_bytes(audio_frames=audio_frames)
    sample_sha = hashlib.sha256(sample_mp3).hexdigest()
    tracks: dict[str, dict[str, dict[str, object]]] = {}
    for track_name, videos in narration["tracks"].items():
        track_map: dict[str, dict[str, object]] = {}
        for video_name, entries in videos.items():
            video_map: dict[str, object] = {}
            for entry in entries:
                step_id = str(entry["step"])
                resolved = render_caption_text(str(entry["text"]), trace)
                text_sha = hashlib.sha256(resolved.encode("utf-8")).hexdigest()
                relative = f"{track_name}/{video_name}/{step_id}.mp3"
                clip_path = destination / relative
                clip_path.parent.mkdir(parents=True, exist_ok=True)
                clip_path.write_bytes(sample_mp3)
                first_word = resolved.split()[0]
                video_map[step_id] = {
                    "file": relative,
                    "duration_ms": 1000,
                    "sha256": sample_sha,
                    "text_sha256": text_sha,
                    "words": [{"text": first_word, "start_ms": 50, "end_ms": 300}],
                }
            track_map[video_name] = video_map
        tracks[track_name] = track_map
    manifest: dict[str, object] = {
        "schema": AUDIO_MANIFEST_SCHEMA,
        "voice": EXPECTED_VOICE,
        "model": "Kokoro-82M (synthetic-test)",
        "model_license": "Apache-2.0",
        "tracks": tracks,
    }
    (destination / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
    )
    return destination, manifest


def test_should_bundle_export_class_declarations_when_transformed() -> None:
    # Given: ES modules exporting classes with apostrophe comments and commas inside methods.
    sources = {
        "camera.js": (
            "export class Camera {\n"
            "  // Camera's frame helper with commas inside parameters\n"
            "  constructor(width, height) { this.width = width; this.height = height; }\n"
            "  aspect() { return this.width / this.height; }\n"
            "}\n"
            "export const DEFAULTS = {\n"
            "  // Player's default ratio\n"
            "  width: 16, height: 9,\n"
            "};\n"
        ),
        "controller.js": (
            "export class NarrationController {\n"
            "  // Don't let apostrophes break bundling\n"
            "  label(track, step) { return `${track}:${step}`; }\n"
            "}\n"
        ),
        "player.js": (
            'import { Camera, DEFAULTS } from "./camera.js";\n'
            "import { NarrationController } from './controller.js';\n"
            "export default class ExplainerPlayer {\n"
            "  describe() {\n"
            "    const cam = new Camera(DEFAULTS.width, DEFAULTS.height);\n"
            "    const ctrl = new NarrationController();\n"
            "    return `${cam.aspect().toFixed(2)}|${ctrl.label('guided', 'title')}`;\n"
            "  }\n"
            "}\n"
        ),
    }
    tail = 'window.KAMERTON.out = new (__import("player.js").default)().describe();'
    # When: the bundler turns the modules into one classic script and Node executes it.
    classic = bundle(sources, ("player.js",), tail)
    runner = (
        "const vm = require('node:vm'); const window = {KAMERTON: {}};"
        "vm.runInNewContext(require('node:fs').readFileSync(0, 'utf8'), {window});"
        "process.stdout.write(String(window.KAMERTON.out));"
    )
    completed = subprocess.run(
        (node_executable(REPO_ROOT), "-e", runner),
        input=classic,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    # Then: all three exported classes and the commented constant execute cleanly.
    assert '__exports["Camera"] = Camera;' in classic
    assert '__exports["NarrationController"] = NarrationController;' in classic
    assert '__exports["default"] = ExplainerPlayer;' in classic
    assert completed.stdout == "1.78|guided:title"


def _mutated_mp3_payload(raw_mp3: bytes, mutation: str) -> bytes | None:
    simple = {
        "id3v2-header": b"ID3\x04\x00\x00\x00\x00\x00\x00" + raw_mp3,
        "id3v1-footer": raw_mp3 + b"TAG" + b"\x00" * 125,
        "apev2-footer": raw_mp3 + b"APETAGEX" + b"\x00" * 24,
    }
    if mutation in simple:
        return simple[mutation]
    if mutation == "missing-xing":
        altered = bytearray(raw_mp3)
        altered[13:17] = b"NOPE"
        return bytes(altered)
    if mutation == "bad-bitrate":
        altered = bytearray(raw_mp3)
        altered[_XING_FRAME_BYTES : _XING_FRAME_BYTES + 4] = _MPEG2_L3_64K_HEADER
        altered.extend(b"\x00" * (_XING_FRAME_BYTES - _AUDIO_FRAME_BYTES))
        return bytes(altered)
    if mutation == "size-budget":
        oversized_frames = (MAX_MP3_TOTAL_BYTES // _AUDIO_FRAME_BYTES) + 2
        return _valid_mp3_bytes(audio_frames=oversized_frames)
    return None


def _mutate_audio_tree(audio_root: Path, mutation: str) -> None:
    manifest_path = audio_root / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    target_entry = manifest["tracks"]["guided"]["inference"]["title"]
    clip_path = audio_root / target_entry["file"]
    raw_mp3 = clip_path.read_bytes()
    new_payload = _mutated_mp3_payload(raw_mp3, mutation)
    if new_payload is not None:
        clip_path.write_bytes(new_payload)
        target_entry["sha256"] = hashlib.sha256(new_payload).hexdigest()
    elif mutation == "bad-sha256":
        target_entry["sha256"] = "0" * 64
    elif mutation == "bad-text-sha256":
        target_entry["text_sha256"] = "f" * 64
    elif mutation == "missing-clip":
        del manifest["tracks"]["guided"]["inference"]["title"]
    elif mutation == "extra-clip":
        manifest["tracks"]["guided"]["inference"]["stray"] = dict(target_entry)
    elif mutation == "extra-file":
        (audio_root / "stray.txt").write_text("unexpected", encoding="utf-8")
    elif mutation == "symlink":
        elsewhere = audio_root.parent / "outside.mp3"
        elsewhere.write_bytes(raw_mp3)
        clip_path.unlink()
        clip_path.symlink_to(elsewhere)
    elif mutation == "path-traversal":
        target_entry["file"] = "../escape.mp3"
    elif mutation == "bad-voice":
        manifest["voice"] = "other_voice"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


@pytest.mark.parametrize(
    ("mutation", "expected_match"),
    [
        pytest.param("bad-sha256", "MP3 sha256 mismatch", id="bad-sha256"),
        pytest.param("id3v2-header", "ID3v2", id="id3v2-header"),
        pytest.param("id3v1-footer", "ID3v1", id="id3v1-footer"),
        pytest.param("apev2-footer", "APEv2", id="apev2-footer"),
        pytest.param("missing-xing", "Xing/Info", id="missing-xing"),
        pytest.param("bad-bitrate", "bitrate", id="bad-bitrate"),
        pytest.param("bad-text-sha256", "text_sha256 mismatch", id="bad-text-sha256"),
        pytest.param("missing-clip", "missing clip", id="missing-clip"),
        pytest.param("extra-clip", "unexpected clip", id="extra-clip"),
        pytest.param("extra-file", "unexpected file", id="extra-file"),
        pytest.param("symlink", "symlink", id="symlink"),
        pytest.param("path-traversal", "file path", id="path-traversal"),
        pytest.param("bad-voice", "voice must be 'af_heart'", id="bad-voice"),
        pytest.param("size-budget", "MP3 total", id="size-budget"),
    ],
)
def test_should_refuse_mutated_audio_bundle_when_verified(
    tmp_path: Path, mutation: str, expected_match: str
) -> None:
    # Given: a complete valid 154-clip narration audio tree with one planted defect.
    source = REPO_ROOT / "tools/docs-site"
    audio_root, _ = _build_synthetic_audio_bundle(tmp_path / "audio", source)
    _mutate_audio_tree(audio_root, mutation)
    # When: verify_narration_audio authenticates the mutated directory.
    # Then: verification fails closed naming the exact violation.
    with pytest.raises(ValueError, match=expected_match):
        verify_narration_audio(audio_root, source)


def test_should_stage_and_check_narrated_films_when_built_with_and_without_audio(
    tmp_path: Path,
) -> None:
    # Given: a synthetic docs checkout and a complete verified 154-clip audio directory.
    repository = create_docs_repository(tmp_path / "repo")
    audio_root, _ = _build_synthetic_audio_bundle(
        tmp_path / "audio", repository / "tools/docs-site"
    )
    # When: building without audio, refusing missing required audio, and building/checking with it.
    without_audio = products(repository)
    with pytest.raises(ValueError, match="--require-narration-audio requires"):
        products(repository, narration_audio=NarrationAudioConfig(required=True))
    audio_cfg = NarrationAudioConfig(root=audio_root, required=True)
    output, _ = write_site(repository, Path("build/docs-site"), narration_audio=audio_cfg)
    check_site(repository, Path("build/docs-site"), narration_audio=audio_cfg)
    # Then: anime/explainer assets load only on watch pages, credits match, and tampering fails.
    inference_html = without_audio["watch-inference.html"].decode("utf-8")
    training_html = without_audio["watch-training.html"].decode("utf-8")
    index_html = without_audio["index.html"].decode("utf-8")
    assert 'data-figure="explainer-inference"' in inference_html
    assert 'data-figure="explainer-training"' in training_html
    assert "assets/vendor/anime." in inference_html and "assets/vendor/anime." in training_html
    assert "assets/vendor/anime." not in index_html
    assert "assets/licences/animejs-MIT.txt" in without_audio
    assert "Narration voice: Kokoro-82M (af_heart), Apache-2.0." in inference_html
    assert "Anime.js, MIT licence." in inference_html
    assert "returning soon" not in without_audio["start-here.html"].decode("utf-8").lower()
    assert registered_data(without_audio, "explainer-audio-manifest") is None
    assert "narration_audio" not in json.loads(without_audio["build-manifest.json"])

    manifest_with_audio = json.loads((output / "build-manifest.json").read_bytes())
    assert manifest_with_audio["narration_audio"]["clip_count"] == _EXPECTED_CLIP_COUNT
    assert manifest_with_audio["narration_audio"]["voice"] == EXPECTED_VOICE
    staged_clip = output / AUDIO_OUTPUT_PREFIX / "guided/inference/title.mp3"
    assert staged_clip.is_file()
    staged_clip.write_bytes(staged_clip.read_bytes() + b"\x00")
    with pytest.raises(ValueError, match="differs from current declared inputs"):
        check_site(repository, Path("build/docs-site"), narration_audio=audio_cfg)


def _extract_pages_build_script() -> str:
    match = re.search(
        r"      - name: Build and check the artifact\n.*?        run: \|\n"
        r"((?:          [^\n]*\n)+)",
        _WORKFLOW_PATH.read_text(encoding="utf-8"),
        re.DOTALL,
    )
    assert match is not None
    return match.group(1)


@pytest.mark.parametrize(
    ("mode", "expected_code"),
    [
        pytest.param("no-audio", 0, id="no-audio-default"),
        pytest.param("valid-audio", 0, id="valid-release-audio"),
        pytest.param("bad-sha256", 1, id="mismatched-sha256"),
        pytest.param("partial-vars", 1, id="incomplete-audio-vars"),
        pytest.param("require-missing", 1, id="require-without-asset"),
    ],
)
def test_should_enforce_audio_verification_contract_when_pages_build_script_runs(
    tmp_path: Path, mode: str, expected_code: int
) -> None:
    # Given: the real pages.yml build step and a local stub for gh and .venv/bin/python.
    body = _extract_pages_build_script()
    archive_src = tmp_path / "release-asset.tar.gz"
    sample_dir = tmp_path / "payload"
    sample_dir.mkdir()
    (sample_dir / "manifest.json").write_text('{"ok":true}\n', encoding="utf-8")
    with tarfile.open(archive_src, "w:gz") as tar_handle:
        tar_handle.add(sample_dir / "manifest.json", arcname="manifest.json")
    archive_sha = hashlib.sha256(archive_src.read_bytes()).hexdigest()
    work = tmp_path / "work"
    runner_temp = tmp_path / "runner-temp"
    runner_temp.mkdir()
    stub_bin = work / ".venv/bin"
    stub_bin.mkdir(parents=True)
    stub_py = stub_bin / "python"
    stub_py.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'if [[ "$*" == *--require-narration-audio* && "$*" != *--narration-audio-root* ]]; then\n'
        "  exit 1\n"
        "fi\n"
        "mkdir -p build/docs-site-pages\n"
        "echo ok > build/docs-site-pages/index.html\n"
        "echo '{}' > build/docs-site-pages/build-manifest.json\n",
        encoding="utf-8",
    )
    stub_py.chmod(0o755)
    gh_fixture = f'gh() {{ cp {json.dumps(str(archive_src))} "${{@: -1}}"; }}\nexport -f gh\n'
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "GITHUB_REPOSITORY": "example/docs",
        "RUNNER_TEMP": str(runner_temp),
        "NARRATION_AUDIO_TAG": "",
        "NARRATION_AUDIO_ASSET": "",
        "NARRATION_AUDIO_SHA256": "",
        "REQUIRE_NARRATION_AUDIO": "",
    }
    if mode == "valid-audio":
        env.update(
            {
                "NARRATION_AUDIO_TAG": "v0.1.0",
                "NARRATION_AUDIO_ASSET": "narration-audio.tar.gz",
                "NARRATION_AUDIO_SHA256": archive_sha,
                "REQUIRE_NARRATION_AUDIO": "true",
            }
        )
    elif mode == "bad-sha256":
        env.update(
            {
                "NARRATION_AUDIO_TAG": "v0.1.0",
                "NARRATION_AUDIO_ASSET": "narration-audio.tar.gz",
                "NARRATION_AUDIO_SHA256": "0" * 64,
            }
        )
    elif mode == "partial-vars":
        env["NARRATION_AUDIO_TAG"] = "v0.1.0"
    elif mode == "require-missing":
        env["REQUIRE_NARRATION_AUDIO"] = "true"
    # When: Bash executes the workflow build script under each variable combination.
    completed = subprocess.run(
        ("bash", "-e", "-o", "pipefail", "-c", gh_fixture + body),
        cwd=work,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    # Then: only valid or no-audio runs succeed; mismatched, partial, or missing required fail.
    assert completed.returncode == expected_code, completed.stderr
    if mode == "valid-audio":
        assert (runner_temp / "narration-audio/manifest.json").is_file()
