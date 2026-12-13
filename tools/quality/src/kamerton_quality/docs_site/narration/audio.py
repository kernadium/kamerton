"""Pure-Python verifier and staging loader for external explainer narration audio bundles.

An external audio directory supplied via ``--narration-audio-root`` is authenticated against
``tools/docs-site/data/explainer/narration.json`` and ``trace.json`` before any clip is staged:
no symlinks, no path traversal, no missing or extra files, exact 1:1 clip coverage, exact
resolved-text and MP3 SHA-256 digests, clean metadata-free MPEG-2 Layer III 24 kHz mono 48 kbps
bitstreams with a LAME ``Xing``/``Info`` gapless header, and size within budget.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import TypeGuard

AUDIO_MANIFEST_SCHEMA = "kamerton.docs-explainer-audio/v1"
AUDIO_OUTPUT_PREFIX = "assets/explainer/audio"
EXPECTED_VOICE = "af_heart"
EXPECTED_MODEL_LICENSE = "Apache-2.0"
EXPECTED_SAMPLE_RATE_HZ = 24_000
EXPECTED_AUDIO_BITRATE_KBPS = 48
MAX_MP3_TOTAL_BYTES = 12_000_000
MAX_DIRECTORY_BYTES = 12 * 1024 * 1024

_PLACEHOLDER = re.compile(r"\{\{\s*(/[^|}]*?)\s*(?:\|\s*(\d+)\s*)?\}\}")
_INDEX_TOKEN = re.compile(r"^(?:0|[1-9][0-9]*)$")
_SAFE_SEGMENT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")
_MINUS = "\u2212"
_FIXED_DECIMAL_LIMIT = 1e21
_SYNC_HIGH_BYTE = 0xFF
_SYNC_LOW_MASK = 0xE0
_MPEG2_VERSION_BITS = 0x02
_LAYER_III_BITS = 0x01
_MONO_CHANNEL_MODE = 0x03
_MPEG2_SIDE_INFO_MONO_BYTES = 9
_HEADER_SIZE_BYTES = 4
_CRC_SIZE_BYTES = 2
_MIN_MP3_BYTES = 192
_MIN_FRAME_COUNT = 2
_ID3V1_FOOTER_BYTES = 128
_APE_SCAN_TAIL_BYTES = 256
_APE_SCAN_HEAD_BYTES = 64
_XING_TAG_LENGTH = 4
_XING_MIN_HEADER_BYTES = 120
_MANIFEST_REQUIRED_FIELDS = (
    ("schema", AUDIO_MANIFEST_SCHEMA),
    ("voice", EXPECTED_VOICE),
    ("model_license", EXPECTED_MODEL_LICENSE),
)
_MPEG2_L3_BITRATES_KBPS: tuple[int | None, ...] = (
    0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, None,
)  # fmt: skip
_MPEG2_SAMPLE_RATES_HZ: tuple[int | None, ...] = (22_050, 24_000, 16_000, None)


@dataclass(frozen=True)
class NarrationAudioConfig:
    """Optional external audio directory and fail-closed requirement flag."""

    root: Path | None = None
    required: bool = False


@dataclass(frozen=True)
class NarrationAudioBundle:
    """Verified narration audio manifest and output files ready to stage under the built site."""

    manifest: dict[str, object]
    manifest_sha256: str
    clip_count: int
    mp3_bytes: int
    total_bytes: int
    files: dict[str, bytes]

    def manifest_record(self) -> dict[str, object]:
        return {
            "clip_count": self.clip_count,
            "manifest_sha256": self.manifest_sha256,
            "mp3_bytes": self.mp3_bytes,
            "schema": AUDIO_MANIFEST_SCHEMA,
            "total_bytes": self.total_bytes,
            "voice": EXPECTED_VOICE,
        }


def resolve_pointer(document: object, pointer: str) -> object:
    """Resolve an RFC 6901 JSON Pointer into ``document``, matching ``core.js``."""
    if pointer == "":
        return document
    if not pointer.startswith("/"):
        raise ValueError(f"not a JSON pointer: {pointer}")
    current: object = document
    for raw_segment in pointer[1:].split("/"):
        token = raw_segment.replace("~1", "/").replace("~0", "~")
        if isinstance(current, list):
            if _INDEX_TOKEN.fullmatch(token) is None or int(token) >= len(current):
                raise ValueError(f"{pointer}: bad index {token}")
            current = current[int(token)]
        elif isinstance(current, dict):
            if token not in current:
                raise ValueError(f"{pointer}: missing member {token}")
            current = current[token]
        else:
            raise ValueError(f"{pointer}: cannot descend into a scalar at {token}")
    return current


def format_caption_number(value: object, decimals: int) -> str:
    """Format a finite number to fixed decimals with a typographic minus, matching ``core.js``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"not a finite number: {value!r}")
    if abs(value) >= _FIXED_DECIMAL_LIMIT:
        raise ValueError(f"number exceeds fixed-decimal range: {value!r}")
    quantum = Decimal(1).scaleb(-decimals)
    formatted = format(Decimal(abs(value)).quantize(quantum, rounding=ROUND_HALF_UP), "f")
    return (_MINUS + formatted) if value < 0 else formatted


def render_caption_text(template: str, trace: Mapping[str, object]) -> str:
    """Resolve ``{{/json/pointer|decimals}}`` placeholders against ``trace``."""

    def replace(match: re.Match[str]) -> str:
        decimals = 3 if match.group(2) is None else int(match.group(2))
        return format_caption_number(resolve_pointer(trace, match.group(1)), decimals)

    return _PLACEHOLDER.sub(replace, template)


def _sha256_hex(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _parse_mpeg_frame_header(label: str, payload: bytes, offset: int) -> tuple[int, int, bool]:
    """Validate one MPEG-2 Layer III 24 kHz mono frame header; return ``(bitrate, length, crc)``."""
    if offset + _HEADER_SIZE_BYTES > len(payload):
        raise ValueError(f"{label}: truncated MPEG frame header at offset {offset}")
    byte0, byte1, byte2, byte3 = payload[offset : offset + _HEADER_SIZE_BYTES]
    if byte0 != _SYNC_HIGH_BYTE or (byte1 & _SYNC_LOW_MASK) != _SYNC_LOW_MASK:
        raise ValueError(f"{label}: missing MPEG frame sync at offset {offset}")
    version_bits, layer_bits = (byte1 >> 3) & 0x03, (byte1 >> 1) & 0x03
    has_crc = not (byte1 & 0x01)
    bitrate_index, rate_index, padding = (byte2 >> 4) & 0x0F, (byte2 >> 2) & 0x03, (byte2 >> 1) & 1
    channel_mode = (byte3 >> 6) & 0x03
    if version_bits != _MPEG2_VERSION_BITS or layer_bits != _LAYER_III_BITS:
        raise ValueError(f"{label}: frame at {offset} is not MPEG-2 Layer III")
    sample_rate = _MPEG2_SAMPLE_RATES_HZ[rate_index]
    if sample_rate != EXPECTED_SAMPLE_RATE_HZ:
        raise ValueError(f"{label}: frame at {offset} sample rate {sample_rate} != 24000")
    if channel_mode != _MONO_CHANNEL_MODE:
        raise ValueError(f"{label}: frame at {offset} is not mono")
    bitrate_kbps = _MPEG2_L3_BITRATES_KBPS[bitrate_index]
    if not bitrate_kbps:
        raise ValueError(f"{label}: frame at {offset} has invalid bitrate index {bitrate_index}")
    frame_length = (72 * bitrate_kbps * 1000) // sample_rate + padding
    if offset + frame_length > len(payload):
        raise ValueError(f"{label}: truncated MPEG frame at offset {offset}")
    return bitrate_kbps, frame_length, has_crc


def _validate_xing_frame(label: str, frame: bytes, has_crc: bool) -> None:
    tag_offset = (
        _HEADER_SIZE_BYTES + (_CRC_SIZE_BYTES if has_crc else 0) + _MPEG2_SIDE_INFO_MONO_BYTES
    )
    if frame[tag_offset : tag_offset + _XING_TAG_LENGTH] not in (b"Xing", b"Info"):
        raise ValueError(f"{label}: first frame lacks a LAME Xing/Info gapless header")
    if len(frame) < tag_offset + _XING_MIN_HEADER_BYTES:
        raise ValueError(f"{label}: Xing/Info frame is too short to hold LAME gapless header")
    if (int.from_bytes(frame[tag_offset + 4 : tag_offset + 8], "big") & 0x01) == 0:
        raise ValueError(f"{label}: Xing/Info header is missing frame-count flag")


def validate_mp3_bytes(label: str, payload: bytes) -> None:
    """Verify clean metadata-free MPEG-2 Layer III 24 kHz mono 48 kbps MP3 with Xing/Info frame."""
    if len(payload) < _MIN_MP3_BYTES:
        raise ValueError(f"{label}: MP3 file is too small ({len(payload)} bytes)")
    if payload.startswith(b"ID3"):
        raise ValueError(f"{label}: forbidden ID3v2 header present")
    if len(payload) >= _ID3V1_FOOTER_BYTES and payload[-_ID3V1_FOOTER_BYTES:-125] == b"TAG":
        raise ValueError(f"{label}: forbidden ID3v1 footer present")
    if (
        b"APETAGEX" in payload[:_APE_SCAN_HEAD_BYTES]
        or b"APETAGEX" in payload[-_APE_SCAN_TAIL_BYTES:]
    ):
        raise ValueError(f"{label}: forbidden APEv2 metadata tag present")
    offset, frame_index = 0, 0
    while offset < len(payload):
        bitrate_kbps, frame_length, has_crc = _parse_mpeg_frame_header(label, payload, offset)
        if frame_index == 0:
            _validate_xing_frame(label, payload[offset : offset + frame_length], has_crc)
        elif bitrate_kbps != EXPECTED_AUDIO_BITRATE_KBPS:
            raise ValueError(f"{label}: frame {frame_index} bitrate {bitrate_kbps} kbps != 48")
        offset += frame_length
        frame_index += 1
    if frame_index < _MIN_FRAME_COUNT:
        raise ValueError(f"{label}: MP3 contains no audio frames after Xing/Info header")


def _collect_video_digests(
    track_name: str,
    video_name: str,
    entries: object,
    trace: Mapping[str, object],
    digests: dict[tuple[str, str, str], str],
) -> None:
    if not isinstance(entries, list):
        raise ValueError(f"narration.json has invalid entries for {track_name}/{video_name}")
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError(f"narration.json has non-object step in {video_name}")
        step_id, raw_text = entry.get("step"), entry.get("text")
        if not isinstance(step_id, str) or not isinstance(raw_text, str):
            raise ValueError(f"narration.json step lacks text in {video_name}")
        key = (track_name, video_name, step_id)
        if key in digests:
            raise ValueError(f"duplicate narration step in narration.json: {key}")
        digests[key] = _sha256_hex(render_caption_text(raw_text, trace).encode("utf-8"))


def _expected_text_digests(source: Path) -> dict[tuple[str, str, str], str]:
    narration = json.loads((source / "data/explainer/narration.json").read_bytes())
    trace = json.loads((source / "data/explainer/trace.json").read_bytes())
    if not isinstance(narration, dict) or not isinstance(narration.get("tracks"), dict):
        raise ValueError("explainer narration.json lacks a valid tracks object")
    if not isinstance(trace, dict):
        raise ValueError("explainer trace.json must be a JSON object")
    digests: dict[tuple[str, str, str], str] = {}
    for track_name, videos in narration["tracks"].items():
        if not isinstance(track_name, str) or not isinstance(videos, dict):
            raise ValueError("explainer narration.json has an invalid track mapping")
        for video_name, entries in videos.items():
            if not isinstance(video_name, str):
                raise ValueError(f"explainer narration.json has invalid group under {track_name}")
            _collect_video_digests(track_name, video_name, entries, trace, digests)
    if not digests:
        raise ValueError("explainer narration.json defines zero clips")
    return digests


def _require_safe_entry(path: Path, *, expect_dir: bool) -> None:
    mode = os.lstat(path).st_mode
    if stat.S_ISLNK(mode):
        raise ValueError(f"narration audio directory contains symlink: {path}")
    if expect_dir and not stat.S_ISDIR(mode):
        raise ValueError(f"narration audio entry is not a directory: {path}")
    if not expect_dir and not stat.S_ISREG(mode):
        raise ValueError(f"narration audio entry is not a regular file: {path}")


def _scan_audio_tree(audio_root: Path) -> tuple[dict[str, Path], set[Path]]:
    if audio_root.is_symlink():
        raise ValueError(f"narration audio root must not be a symlink: {audio_root}")
    if not audio_root.exists() or not audio_root.is_dir():
        raise ValueError(f"narration audio root is not a directory: {audio_root}")
    files: dict[str, Path] = {}
    directories: set[Path] = set()
    for current, subdirs, filenames in os.walk(audio_root, followlinks=False):
        current_path = Path(current)
        for dirname in subdirs:
            subdir_path = current_path / dirname
            _require_safe_entry(subdir_path, expect_dir=True)
            directories.add(subdir_path.relative_to(audio_root))
        for filename in filenames:
            file_path = current_path / filename
            _require_safe_entry(file_path, expect_dir=False)
            files[file_path.relative_to(audio_root).as_posix()] = file_path
    return files, directories


def _is_plain_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_words(label: str, words: object, duration_ms: int) -> None:
    if not isinstance(words, list) or not words:
        raise ValueError(f"{label}: manifest words must be a non-empty list")
    previous_end = 0
    for word in words:
        if not isinstance(word, dict):
            raise ValueError(f"{label}: word timing entry must be an object")
        text, start_ms, end_ms = word.get("text"), word.get("start_ms"), word.get("end_ms")
        if (
            not isinstance(text, str)
            or not text
            or not _is_plain_int(start_ms)
            or not _is_plain_int(end_ms)
        ):
            raise ValueError(f"{label}: malformed word timing entry: {word!r}")
        if start_ms < previous_end or end_ms < start_ms or end_ms > duration_ms:
            raise ValueError(f"{label}: non-monotonic or out-of-range word timing: {word!r}")
        previous_end = end_ms


def _validate_manifest_header(manifest: object) -> dict[str, object]:
    if not isinstance(manifest, dict):
        raise ValueError("narration audio manifest.json must be a JSON object")
    for field_name, expected in _MANIFEST_REQUIRED_FIELDS:
        if manifest.get(field_name) != expected:
            raise ValueError(
                f"narration audio manifest {field_name} must be {expected!r}, "
                f"got {manifest.get(field_name)!r}"
            )
    model_name = manifest.get("model")
    if not isinstance(model_name, str) or "Kokoro-82M" not in model_name:
        raise ValueError(f"narration audio manifest model is invalid: {model_name!r}")
    if not isinstance(manifest.get("tracks"), dict):
        raise ValueError("narration audio manifest lacks a valid tracks mapping")
    return manifest


def _flatten_manifest_tracks(manifest: Mapping[str, object]) -> dict[tuple[str, str, str], object]:
    tracks_obj = manifest.get("tracks")
    if not isinstance(tracks_obj, dict):
        raise ValueError("narration audio manifest lacks a valid tracks mapping")
    entries: dict[tuple[str, str, str], object] = {}
    for track_name, videos in tracks_obj.items():
        if not isinstance(track_name, str) or not isinstance(videos, dict):
            raise ValueError(f"narration audio manifest has invalid track entry: {track_name!r}")
        for video_name, steps in videos.items():
            if not isinstance(video_name, str) or not isinstance(steps, dict):
                raise ValueError(f"narration audio manifest has invalid group: {video_name!r}")
            for step_id, entry in steps.items():
                if not isinstance(step_id, str):
                    raise ValueError(f"narration audio manifest has invalid step key: {step_id!r}")
                entries[(track_name, video_name, step_id)] = entry
    return entries


def _validate_clip_metadata(
    key: tuple[str, str, str], entry: object, expected_text_sha256: str
) -> tuple[str, str]:
    label = "/".join(key)
    if any(_SAFE_SEGMENT.fullmatch(segment) is None for segment in key):
        raise ValueError(f"{label}: unsafe identifier segment")
    if not isinstance(entry, dict):
        raise ValueError(f"{label}: manifest clip entry must be an object")
    relative_file, expected_relative = entry.get("file"), f"{label}.mp3"
    if not isinstance(relative_file, str) or relative_file != expected_relative:
        raise ValueError(f"{label}: file path {relative_file!r} != {expected_relative!r}")
    duration_ms = entry.get("duration_ms")
    if not _is_plain_int(duration_ms) or duration_ms <= 0:
        raise ValueError(f"{label}: duration_ms must be a positive integer")
    if entry.get("text_sha256") != expected_text_sha256:
        raise ValueError(f"{label}: text_sha256 mismatch (expected {expected_text_sha256})")
    recorded_sha256 = entry.get("sha256")
    if not isinstance(recorded_sha256, str) or _SHA256_HEX.fullmatch(recorded_sha256) is None:
        raise ValueError(f"{label}: invalid clip sha256 {recorded_sha256!r}")
    _validate_words(label, entry.get("words"), duration_ms)
    return relative_file, recorded_sha256


def _validate_clip_payload(
    label: str,
    relative_file: str,
    recorded_sha256: str,
    audio_root: Path,
    disk_files: Mapping[str, Path],
) -> bytes:
    disk_path = disk_files.get(relative_file)
    if disk_path is None:
        raise ValueError(f"{label}: missing MP3 file {relative_file}")
    if not disk_path.resolve(strict=True).is_relative_to(audio_root.resolve(strict=True)):
        raise ValueError(f"{label}: clip path escapes narration audio root")
    payload = disk_path.read_bytes()
    actual_sha256 = _sha256_hex(payload)
    if actual_sha256 != recorded_sha256:
        raise ValueError(f"{label}: MP3 sha256 mismatch ({actual_sha256} != {recorded_sha256})")
    validate_mp3_bytes(label, payload)
    return payload


def _refuse_diff(description: str, items: list[str]) -> None:
    if items:
        raise ValueError(f"narration audio {description} ({len(items)}): {', '.join(items[:5])}")


def _check_tree_completeness(
    disk_files: Mapping[str, Path], disk_dirs: set[Path], expected_disk_paths: set[str]
) -> None:
    _refuse_diff("directory has unexpected file(s)", sorted(set(disk_files) - expected_disk_paths))
    expected_dirs = {
        parent
        for rel_name in expected_disk_paths
        for parent in Path(rel_name).parents
        if parent.parts
    }
    _refuse_diff(
        "directory has unexpected folder(s)",
        sorted(str(folder) for folder in disk_dirs - expected_dirs),
    )


def verify_narration_audio(audio_root: Path, source: Path) -> NarrationAudioBundle:
    """Authenticate an external narration audio directory and return staged site files."""
    disk_files, disk_dirs = _scan_audio_tree(audio_root)
    manifest_path = disk_files.get("manifest.json")
    if manifest_path is None:
        raise ValueError(f"narration audio root lacks manifest.json: {audio_root}")
    manifest_bytes = manifest_path.read_bytes()
    try:
        raw_manifest = json.loads(manifest_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"narration audio manifest.json is not valid JSON: {error}") from error
    manifest = _validate_manifest_header(raw_manifest)
    expected_digests = _expected_text_digests(source)
    manifest_entries = _flatten_manifest_tracks(manifest)
    _refuse_diff(
        "manifest is missing clip(s)",
        ["/".join(key) for key in sorted(set(expected_digests) - set(manifest_entries))],
    )
    _refuse_diff(
        "manifest has unexpected clip(s)",
        ["/".join(key) for key in sorted(set(manifest_entries) - set(expected_digests))],
    )
    staged_files: dict[str, bytes] = {}
    expected_disk_paths: set[str] = {"manifest.json"}
    mp3_bytes = 0
    for key in sorted(expected_digests):
        relative_file, recorded_sha256 = _validate_clip_metadata(
            key, manifest_entries[key], expected_digests[key]
        )
        payload = _validate_clip_payload(
            "/".join(key), relative_file, recorded_sha256, audio_root, disk_files
        )
        expected_disk_paths.add(relative_file)
        staged_files[f"{AUDIO_OUTPUT_PREFIX}/{relative_file}"] = payload
        mp3_bytes += len(payload)
    _check_tree_completeness(disk_files, disk_dirs, expected_disk_paths)
    total_bytes = mp3_bytes + len(manifest_bytes)
    if mp3_bytes > MAX_MP3_TOTAL_BYTES:
        raise ValueError(f"narration audio MP3 total ({mp3_bytes} B) > {MAX_MP3_TOTAL_BYTES} B")
    if total_bytes > MAX_DIRECTORY_BYTES:
        raise ValueError(f"narration audio directory ({total_bytes} B) > {MAX_DIRECTORY_BYTES} B")
    return NarrationAudioBundle(
        manifest=manifest,
        manifest_sha256=_sha256_hex(manifest_bytes),
        clip_count=len(expected_digests),
        mp3_bytes=mp3_bytes,
        total_bytes=total_bytes,
        files=staged_files,
    )
