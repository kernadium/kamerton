"""Preview-only console log duration parsing with strict header and legacy digest binding."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from .run_duration_summaries import EngineElapsedDuration, RunDurationsSummary

_NS_PER_SECOND = 1_000_000_000
_SECONDS_PER_MINUTE = 60
_SECONDS_PER_HOUR = 3_600
_SECONDS_PER_DAY = 86_400
_MIDNIGHT_ROLLOVER_THRESHOLD_SECONDS = 12 * _SECONDS_PER_HOUR
_CONSOLE_LINE = re.compile(r"^(\d{2}):(\d{2}):(\d{2})Z\s+(.+)$")
_CONSOLE_STEP = re.compile(r"^([A-Za-z0-9_.-]+):\s+(start|exit\s+-?\d+)\b")
_CONSOLE_HEADER_COMMIT = re.compile(r"FINAL benchmark on ([0-9a-f]{40})\b")
_ROUTE_PREFIXES = ("fwd-b1-", "fwd-b16k-", "train-")
_ROUTE_SUFFIXES = ("-answered", "-retry", "-rerun")

# Reviewed legacy Dec-7 preview receipt manifest: binds the exact 24 headerless follow-up logs
# strictly to their primary console digest so arbitrary copied-in headerless logs are never joined.
LEGACY_DEC7_RESULTS_COMMIT = "efb97285dd1565da201e724959b82cb9e59ac83f"
LEGACY_DEC7_PRIMARY_CONSOLE_SHA256 = (
    "3ed8e3acac1b7be609722e04e464c5b1de36ca644c84ad242b590f11b89ccc46"
)
LEGACY_DEC7_FOLLOWUP_SHA256S = frozenset(
    {
        "0c85f911eaa41469034352fac6159831c20f3e0cb0f6e4957295b52a8fdb28d0",
        "0da04207197020d2017e0dec5e2ca600dfa5fe424c7da76d8f7e695dc2bbf7d3",
        "17854ca4e7f4644ade0889c26298f2efca28a055055a3f6033647b1c9cc3db66",
        "225d7e6b8ae8b11552e3787fa9fb3c7b63be66f6c341e9adf96a63bbaf5a96f2",
        "2400983295ba2eea0c008d4014f9f1c9756d7f501257fbbb34e094d043c08646",
        "2da428302f439a8f40768fd747954bc6cff6705a74a9adfa48fb8d470f394ea5",
        "379c6bfd89b31896f3e1bb985a779e20e3e3a68aad0317174460756800a1ad18",
        "47267683d9072905ba25977142ada1b4410238a0c2cae30b616d02ec95cf41d3",
        "47a2f21852ce9d710a9020fe66aeb85bd2f582633208d666bd2a5247f7a9321a",
        "50b61a283f87b9d335f6e0fbf4d658c3af5963d1bd227bd8b6bb368e8bd94f02",
        "6d4acb86a09144d63f3242dd42b0b986904948178eef26ab05a22bb4cd4e15cc",
        "6ff3d6c609cc32e1284f25c20242011bcbc3c15919151c85727d88565dceb24a",
        "855447b308f722130c8f52e9129fb5df8d87da11c3722c03b2aee2bd21c6a594",
        "857a2d00caf3c332d5822d1de027e69422a5d0cdd17aec33ab85634b1557dfad",
        "9481180d22faba442b26dda4ede927a8671a7c62b1a5a170db37d43aa16813d7",
        "9d593138bdbb6bcd52f02e807d498286628281ac12e6af277ac7cecbf209036a",
        "9e009c6f856ff3d5276a8fa184b0def9045e04e0aa720ad9f611d2c688fd5ad0",
        "a8c1d8057da06add1f55d78d30c28ee9d0b86b286c23cda72533814c1ce505f5",
        "ab6991efe4b8c140ffa0a7ba274c74e04892b4bf31bf2507dea7487c8838445b",
        "ae81538bc38604bd73cb165ae8829533e5c42dc9757bd9aaa304fa596d704966",
        "ca674564f65e49e47911f3a8f2f7684fde00e894531db605d752345bd5e81342",
        "e52461851093db40f9b45e22e056d2ee1964b170d266869f9824f3b6fc65ad33",
        "ee6368ea6c7901eee8fa235ba8baaf4d3971531e44e6bfee2abc6854cba42926",
        "ef0277026a8f3fde1669dafb76d3eb10b065796c140df5df31288cc7b4e93534",
    }
)


@dataclass(frozen=True, slots=True)
class _ConsoleAttempt:
    step_name: str
    route_id: str
    start_hms: str
    end_hms: str
    elapsed_s: int


def _file_sha256(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"console log must be a regular file: {path.name}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def console_header_commit(path: Path) -> str | None:
    """Return the 40-char source commit from a console log header, if present."""
    if path.is_symlink() or not path.is_file():
        return None
    for line in path.read_text(encoding="utf-8").splitlines()[:10]:
        found = _CONSOLE_HEADER_COMMIT.search(line)
        if found is not None:
            return found.group(1)
    return None


def _verify_followup_log(
    log_path: Path, *, expected_commit: str | None, primary_sha256: str
) -> tuple[bool, str | None]:
    if log_path.is_symlink() or not log_path.is_file():
        return False, f"console log must be a regular file: {log_path.name}"
    followup_commit = console_header_commit(log_path)
    if followup_commit is not None:
        if expected_commit is not None and followup_commit != expected_commit:
            return False, "follow-up console log source commit differs from primary console log"
        return True, None
    if (
        primary_sha256 == LEGACY_DEC7_PRIMARY_CONSOLE_SHA256
        and _file_sha256(log_path) in LEGACY_DEC7_FOLLOWUP_SHA256S
    ):
        return True, None
    return (
        False,
        "follow-up console log lacks a verified source commit header or legacy receipt digest",
    )


def sibling_followup_logs(
    folder: Path, *, primary_path: Path, expected_commit: str | None = None
) -> tuple[Path, ...]:
    """Discover sibling follow-up console logs strictly bound by header commit or legacy digest."""
    primary_sha256 = _file_sha256(primary_path)
    logs = sorted(
        (*folder.glob("console-retry-*.log"), *folder.glob("console-rerun-*.log")),
        key=lambda item: item.name,
    )
    admitted: list[Path] = []
    for path in logs:
        if not path.is_file() or path.is_symlink():
            continue
        ok, _reason = _verify_followup_log(
            path, expected_commit=expected_commit, primary_sha256=primary_sha256
        )
        if ok:
            admitted.append(path)
    return tuple(admitted)


def _route_id_from_console_step(step_name: str) -> str | None:
    for prefix in _ROUTE_PREFIXES:
        if step_name.startswith(prefix):
            route = step_name.removeprefix(prefix)
            changed = True
            while changed:
                changed = False
                for suffix in _ROUTE_SUFFIXES:
                    if route.endswith(suffix):
                        route = route.removesuffix(suffix)
                        changed = True
            return route or None
    return None


def _advance_console_clock(prev_sec: int | None, tod: int, day_offset: int) -> int:
    if prev_sec is None or tod >= prev_sec:
        return day_offset
    if prev_sec - tod >= _MIDNIGHT_ROLLOVER_THRESHOLD_SECONDS:
        return day_offset + _SECONDS_PER_DAY
    raise ValueError("console log timestamps moved backward without a midnight rollover")


def _apply_console_step(
    body: str,
    abs_sec: int,
    hms: str,
    open_steps: dict[str, tuple[int, str]],
    attempts: list[_ConsoleAttempt],
) -> None:
    step_match = _CONSOLE_STEP.match(body)
    if step_match is None:
        return
    step_name, action = step_match.groups()
    route_id = _route_id_from_console_step(step_name)
    if route_id is None:
        return
    if action == "start":
        if step_name in open_steps:
            raise ValueError(f"console log restarted step {step_name!r} without a prior exit")
        open_steps[step_name] = (abs_sec, hms)
    else:
        if step_name not in open_steps:
            raise ValueError(f"console log has exit for step {step_name!r} without a prior start")
        started_sec, start_hms = open_steps.pop(step_name)
        attempts.append(
            _ConsoleAttempt(
                step_name=step_name,
                route_id=route_id,
                start_hms=start_hms,
                end_hms=hms,
                elapsed_s=max(1, abs_sec - started_sec),
            )
        )


def _parse_console_attempts(path: Path) -> tuple[int | None, int | None, list[_ConsoleAttempt]]:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"console log must be a regular file: {path.name}")
    lines = path.read_text(encoding="utf-8").splitlines()
    day_offset = 0
    prev_sec: int | None = None
    first_sec: int | None = None
    last_sec: int | None = None
    open_steps: dict[str, tuple[int, str]] = {}
    attempts: list[_ConsoleAttempt] = []
    for line in lines:
        matched = _CONSOLE_LINE.match(line)
        if matched is None:
            continue
        hh, mm, ss, body = matched.groups()
        hms = f"{hh}:{mm}:{ss}Z"
        tod = int(hh) * _SECONDS_PER_HOUR + int(mm) * _SECONDS_PER_MINUTE + int(ss)
        day_offset = _advance_console_clock(prev_sec, tod, day_offset)
        prev_sec = tod
        abs_sec = day_offset + tod
        if first_sec is None:
            first_sec = abs_sec
        last_sec = abs_sec
        _apply_console_step(body, abs_sec, hms, open_steps, attempts)
    if open_steps:
        dangling = ", ".join(sorted(open_steps))
        raise ValueError(f"console log has unclosed step(s) without exit: {dangling}")
    return first_sec, last_sec, attempts


def _record_unique_attempts(
    attempts: Sequence[_ConsoleAttempt],
    seen_keys: set[tuple[str, str, str]],
    totals: dict[str, int],
    counts: dict[str, int],
) -> tuple[int, int]:
    added_count = 0
    added_ns = 0
    for attempt in attempts:
        key = (attempt.step_name, attempt.start_hms, attempt.end_hms)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        elapsed_ns = attempt.elapsed_s * _NS_PER_SECOND
        totals[attempt.route_id] = totals.get(attempt.route_id, 0) + elapsed_ns
        counts[attempt.route_id] = counts.get(attempt.route_id, 0) + 1
        added_count += 1
        added_ns += elapsed_ns
    return added_count, added_ns


def summarize_console_run_durations(
    console_path: Path,
    *,
    followup_paths: Sequence[Path] | None = None,
    route_names: Mapping[str, str] | None = None,
) -> RunDurationsSummary:
    """Compute first-sweep wall span, verified follow-up work, and per-route active times.

    Follow-up logs are admitted only when they carry a matching source-commit header or match the
    reviewed legacy Dec-7 receipt SHA-256 manifest bound to the primary console digest.
    """
    first_sec, last_sec, initial_attempts = _parse_console_attempts(console_path)
    if first_sec is None or last_sec is None or last_sec <= first_sec:
        raise ValueError("console log lacks a valid positive elapsed time span")
    primary_commit = console_header_commit(console_path)
    primary_sha256 = _file_sha256(console_path)
    resolved_followups = (
        sibling_followup_logs(
            console_path.parent, primary_path=console_path, expected_commit=primary_commit
        )
        if followup_paths is None
        else tuple(followup_paths)
    )
    seen_keys: set[tuple[str, str, str]] = set()
    totals: dict[str, int] = {}
    counts: dict[str, int] = {}
    initial_count, _ = _record_unique_attempts(initial_attempts, seen_keys, totals, counts)
    followup_ns = 0
    followup_count = 0
    contributing_logs = 0
    for log_path in resolved_followups:
        if log_path.resolve() == console_path.resolve():
            continue
        if followup_paths is not None:
            ok, reason = _verify_followup_log(
                log_path, expected_commit=primary_commit, primary_sha256=primary_sha256
            )
            if not ok:
                raise ValueError(reason or "unverified follow-up console log")
        _, _, log_attempts = _parse_console_attempts(log_path)
        added_count, added_ns = _record_unique_attempts(log_attempts, seen_keys, totals, counts)
        if added_count:
            contributing_logs += 1
            followup_count += added_count
            followup_ns += added_ns
    names = {} if route_names is None else dict(route_names)
    ordered_ids = [rid for rid in names if rid in totals] + [
        rid for rid in sorted(totals) if rid not in names
    ]
    basis = (
        f"run console logs ({console_path.name} plus {contributing_logs} "
        "follow-up retry/rerun logs)"
        if contributing_logs
        else f"run console log ({console_path.name})"
    )
    return RunDurationsSummary(
        total_elapsed_ns=(last_sec - first_sec) * _NS_PER_SECOND,
        engine_durations=tuple(
            EngineElapsedDuration(
                route_id=rid,
                engine_name=names.get(rid, rid),
                elapsed_ns=totals[rid],
                record_count=counts[rid],
            )
            for rid in ordered_ids
        ),
        source_basis=basis,
        active_attempt_elapsed_ns=sum(totals.values()),
        initial_attempt_count=initial_count,
        followup_elapsed_ns=followup_ns,
        followup_attempt_count=followup_count,
        followup_log_count=contributing_logs,
    )


__all__ = [
    "LEGACY_DEC7_FOLLOWUP_SHA256S",
    "LEGACY_DEC7_PRIMARY_CONSOLE_SHA256",
    "LEGACY_DEC7_RESULTS_COMMIT",
    "console_header_commit",
    "sibling_followup_logs",
    "summarize_console_run_durations",
]
