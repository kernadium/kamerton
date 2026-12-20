"""Audit Ubuntu Google Chrome managed policy, cron cleanup, and removed Google apt trust."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from pathlib import Path

from .container_pins import GOOGLE_CHROME_KEY_FPR

CHROME_POLICY_PATH = Path("/etc/opt/chrome/policies/managed/kamerton-no-telemetry.json")
CHROME_CRON_PATH = Path("/etc/cron.daily/google-chrome")
CHROME_KEYRING_PATH = Path("/etc/apt/keyrings/google-chrome.gpg")
_REQUIRED_CHROME_POLICY: dict[str, object] = {
    "MetricsReportingEnabled": False,
    "UserFeedbackAllowed": False,
    "ComponentUpdatesEnabled": False,
    "BackgroundModeEnabled": False,
    "NetworkPredictionOptions": 2,
    "SyncDisabled": True,
    "SpellcheckEnabled": False,
    "UrlKeyedAnonymizedDataCollectionEnabled": False,
}
_GPG_FPR_FIELD_INDEX = 9


def _run_gpg_probe(command: tuple[str, ...]) -> tuple[bool, str]:
    try:
        completed = subprocess.run(
            list(command), capture_output=True, text=True, timeout=30, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return False, str(error)
    output = (completed.stdout or "").strip() or (completed.stderr or "").strip()
    return completed.returncode == 0, output


def _audit_chrome_policy_file(policy_path: Path) -> list[str]:
    if not policy_path.is_file():
        return [f"missing Ubuntu Chrome managed policy: {policy_path}"]
    try:
        policy = json.loads(policy_path.read_text(encoding="utf-8"))
    except ValueError as error:
        return [f"invalid Ubuntu Chrome policy JSON ({policy_path}): {error}"]
    if not isinstance(policy, dict):
        return [f"Ubuntu Chrome policy must be a JSON object ({policy_path})"]
    errors: list[str] = []
    for key, expected in _REQUIRED_CHROME_POLICY.items():
        observed = policy.get(key)
        if type(observed) is not type(expected) or observed != expected:
            errors.append(f"Ubuntu Chrome policy {key}={observed!r} differs from {expected!r}")
    return errors


def _gpg_key_info(
    keyring: Path, probe: Callable[[tuple[str, ...]], tuple[bool, str]]
) -> tuple[set[str] | None, set[str], str]:
    """Return (primary_fingerprints, all_fingerprints, raw_output), or (None, set(), detail)."""
    ok, output = probe(("gpg", "--show-keys", "--with-colons", str(keyring)))
    if not ok:
        return None, set(), output
    primaries: set[str] = set()
    all_fingerprints: set[str] = set()
    record_kind: str | None = None
    for line in output.splitlines():
        fields = line.split(":")
        if fields[0] in {"pub", "sub"}:
            record_kind = fields[0]
        elif (
            fields[0] == "fpr"
            and len(fields) > _GPG_FPR_FIELD_INDEX
            and fields[_GPG_FPR_FIELD_INDEX]
        ):
            fingerprint = fields[_GPG_FPR_FIELD_INDEX].upper()
            all_fingerprints.add(fingerprint)
            if record_kind == "pub":
                primaries.add(fingerprint)
            record_kind = None
    return primaries, all_fingerprints, output


def _audit_no_google_apt_keys(
    apt_sources_root: Path,
    scoped_keyring: Path,
    probe: Callable[[tuple[str, ...]], tuple[bool, str]],
    *,
    expected_primary_fingerprint: str = GOOGLE_CHROME_KEY_FPR,
) -> list[str]:
    errors: list[str] = []
    pinned = expected_primary_fingerprint.upper()
    if scoped_keyring.exists() or scoped_keyring.is_symlink():
        errors.append(f"leftover build-time Google apt keyring present: {scoped_keyring}")
    trusted_files = [apt_sources_root / "trusted.gpg"]
    trusted_dir = apt_sources_root / "trusted.gpg.d"
    if trusted_dir.is_dir():
        trusted_files.extend(sorted(trusted_dir.iterdir()))
    for keyring in trusted_files:
        if not keyring.is_file():
            continue
        primaries, all_fingerprints, output = _gpg_key_info(keyring, probe)
        if primaries is None:
            errors.append(f"failed to inspect global apt keyring {keyring}: {output}")
            continue
        if pinned in all_fingerprints or "google" in output.lower():
            errors.append(f"system-wide Google apt key present in {keyring}")
    return errors


def _audit_no_google_apt_sources(apt_sources_root: Path) -> list[str]:
    errors: list[str] = []
    sources_dir = apt_sources_root / "sources.list.d"
    source_files = [apt_sources_root / "sources.list"]
    if sources_dir.is_dir():
        source_files.extend(sorted(sources_dir.iterdir()))
    for source_file in source_files:
        if source_file.parent == sources_dir and source_file.name.startswith("google-chrome"):
            errors.append(f"leftover Google apt source file present: {source_file}")
            continue
        if not source_file.is_file():
            continue
        text = source_file.read_text(encoding="utf-8", errors="replace")
        for line in text.splitlines():
            active = line.split("#", 1)[0].strip()
            if "dl.google.com" in active.lower():
                errors.append(f"leftover Google apt source entry in {source_file}: {active}")
    return errors


def audit_ubuntu_chrome_policy(
    *,
    policy_path: Path = CHROME_POLICY_PATH,
    cron_path: Path = CHROME_CRON_PATH,
    apt_sources_root: Path = Path("/etc/apt"),
    scoped_keyring: Path | None = None,
    probe: Callable[[tuple[str, ...]], tuple[bool, str]] = _run_gpg_probe,
) -> list[str]:
    """Audit Ubuntu Google Chrome policy JSON, removed cron job, and removed Google apt trust."""
    keyring = scoped_keyring if scoped_keyring is not None else CHROME_KEYRING_PATH
    errors = [f"Ubuntu Chrome cron job still present: {cron_path}"] if cron_path.exists() else []
    errors.extend(_audit_chrome_policy_file(policy_path))
    errors.extend(
        _audit_no_google_apt_keys(
            apt_sources_root,
            keyring,
            probe,
            expected_primary_fingerprint=GOOGLE_CHROME_KEY_FPR,
        )
    )
    errors.extend(_audit_no_google_apt_sources(apt_sources_root))
    return errors


__all__ = [
    "CHROME_CRON_PATH",
    "CHROME_KEYRING_PATH",
    "CHROME_POLICY_PATH",
    "_REQUIRED_CHROME_POLICY",
    "audit_ubuntu_chrome_policy",
]
