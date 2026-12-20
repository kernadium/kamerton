"""Tests for console run-duration parsing, legacy manifest binding, and site publishing."""

from __future__ import annotations

import hashlib
import html
import re
from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import canonical_json_bytes
from kamerton_quality.docs_site.build import products
from kamerton_quality.docs_site.results import (
    NOT_YET_KNOWN,
    PYTORCH_LIMITATIONS_PARAGRAPH,
    ResultsPin,
    format_run_durations_markdown,
    read_preview_results,
    run_duration_console,
    summarize_console_run_durations,
)

from tools.quality.tests.docs_site.results.test_preview_ranking_and_layout import _make_b1_row
from tools.quality.tests.docs_site.results.test_preview_results import (
    _git,
    _pin,
    _put,
    checkout,
)
from tools.quality.tests.docs_site.results.test_run_duration_summaries import sample_summary_docs

__all__ = ["checkout"]

_NS_PER_SECOND = 1_000_000_000
_TWO_ATTEMPTS = 2
_THREE_ATTEMPTS = 3


def test_should_include_verified_followups_and_ignore_foreign_siblings_when_parsing_console(
    tmp_path: Path,
) -> None:
    # Given: a UTC console log spanning midnight alongside matching, mismatched, and headerless
    # follow-up logs.
    log_dir = tmp_path / "run-logs"
    log_dir.mkdir()
    console = log_dir / "benchmark.console"
    console.write_text(
        "\n".join(
            (
                "23:55:00Z FINAL benchmark on " + ("a" * 40),
                "23:56:00Z fwd-b1-cpp-hip-answered-retry: start; AC 1",
                "00:02:00Z fwd-b1-cpp-hip-answered-retry: exit -9",
                "00:02:00Z train-cpp-hip: start; AC 1",
                "00:10:00Z train-cpp-hip: exit 0",
                "00:10:00Z FINAL benchmark finished",
            )
        )
        + "\n",
        encoding="utf-8",
    )
    (log_dir / "console-rerun-cpp-hip-train.log").write_text(
        "\n".join(
            (
                "00:59:00Z FINAL benchmark on " + ("a" * 40),
                "01:00:00Z train-cpp-hip-rerun: start; AC 1",
                "01:05:00Z train-cpp-hip-rerun: exit 0",
                "23:56:00Z fwd-b1-cpp-hip-answered-retry: start; AC 1",
                "00:02:00Z fwd-b1-cpp-hip-answered-retry: exit -9",
            )
        )
        + "\n",
        encoding="utf-8",
    )
    (log_dir / "console-retry-stale-other-commit.log").write_text(
        "08:00:00Z FINAL benchmark on "
        + ("b" * 40)
        + "\n08:00:00Z fwd-b1-julia-gpu-retry: start; AC 1\n"
        "09:00:00Z fwd-b1-julia-gpu-retry: exit 0\n",
        encoding="utf-8",
    )
    headerless_foreign = log_dir / "console-retry-copied-in-headerless.log"
    headerless_foreign.write_text(
        "08:00:00Z fwd-b1-julia-gpu-retry: start; AC 1\n09:00:00Z fwd-b1-julia-gpu-retry: exit 0\n",
        encoding="utf-8",
    )
    # When: summarizing siblings and also testing explicit refusal of mismatched/headerless logs.
    console_summary = summarize_console_run_durations(console)
    # Then: only commit-verified follow-ups count; foreign siblings are ignored or refused.
    assert console_summary.total_elapsed_ns == 900 * _NS_PER_SECOND
    assert console_summary.followup_elapsed_ns == 300 * _NS_PER_SECOND
    assert console_summary.followup_attempt_count == 1
    assert console_summary.active_attempt_elapsed_ns == 1_140 * _NS_PER_SECOND
    assert [entry.route_id for entry in console_summary.engine_durations] == ["cpp-hip"]
    assert console_summary.engine_durations[0].elapsed_ns == 1_140 * _NS_PER_SECOND
    assert console_summary.engine_durations[0].record_count == _THREE_ATTEMPTS
    with pytest.raises(ValueError, match="follow-up console log source commit differs"):
        summarize_console_run_durations(
            console, followup_paths=(log_dir / "console-retry-stale-other-commit.log",)
        )
    with pytest.raises(ValueError, match="lacks a verified source commit header"):
        summarize_console_run_durations(console, followup_paths=(headerless_foreign,))
    md = format_run_durations_markdown(console_summary)
    assert "First-sweep campaign wall span: **15 min 0 s**" in md
    assert "Follow-up retry and rerun work: **5 min 0 s**" in md
    assert "not added as one elapsed span" in md
    assert "19 min 0 s" in md


def test_should_refuse_malformed_timelines_when_summarizing_console_steps(tmp_path: Path) -> None:
    # Given: console logs with a 1 s backward step, unclosed step, restarted step, and orphan exit.
    cases = (
        (
            "backward.console",
            "12:00:00Z FINAL benchmark on abc\n"
            "12:00:05Z fwd-b1-cpp-hip: start; AC 1\n"
            "12:00:04Z late line\n"
            "12:00:10Z fwd-b1-cpp-hip: exit 0\n",
            "moved backward",
        ),
        (
            "unclosed.console",
            "10:00:00Z fwd-b1-cpp-hip: start; AC 1\n10:10:00Z still running\n",
            "unclosed step",
        ),
        (
            "restarted.console",
            "10:00:00Z fwd-b1-cpp-hip: start; AC 1\n"
            "10:30:00Z fwd-b1-cpp-hip: start; AC 1\n"
            "10:40:00Z fwd-b1-cpp-hip: exit 0\n",
            "restarted step",
        ),
        (
            "orphan-exit.console",
            "10:00:00Z FINAL benchmark on abc\n"
            "10:05:00Z fwd-b1-cpp-hip: exit 0\n"
            "10:06:00Z FINAL benchmark finished\n",
            "without a prior start",
        ),
    )
    # When: each malformed console log is written and summarized.
    for filename, text, pattern in cases:
        path = tmp_path / filename
        path.write_text(text, encoding="utf-8")
        # Then: every malformed console timeline fails closed with ValueError.
        with pytest.raises(ValueError, match=pattern):
            summarize_console_run_durations(path, followup_paths=())


def test_should_publish_run_durations_and_time_notes_when_building_docs_site(
    tmp_path: Path, checkout: Path, v010_root: Path
) -> None:
    # Given: a pinned results checkout with committed run-durations receipts.
    _put(checkout, canonical_json_bytes(_make_b1_row("cpp-hip-forward-session", "2000000")))
    _put(
        checkout,
        canonical_json_bytes(_make_b1_row("dotnet-educational-forward-session", "9000000")),
    )
    fwd_doc, train_doc = sample_summary_docs()
    durations_dir = checkout / "run-durations"
    durations_dir.mkdir()
    (durations_dir / "01-fwd.json").write_bytes(canonical_json_bytes(fwd_doc) + b"\n")
    (durations_dir / "02-train.json").write_bytes(canonical_json_bytes(train_doc) + b"\n")
    _git(checkout, "add", "run-durations")
    _git(checkout, "commit", "-m", "add run duration summaries")
    pin = _pin(checkout)

    # When: reading via read_preview_results AND building the real static site via products().
    projected = read_preview_results(v010_root, pin)
    built = products(v010_root, pin)

    # Then: reader populates run_durations and slow_engine_limitations automatically across pages.
    assert projected.run_durations is not None
    assert projected.run_durations.total_elapsed_ns == 350 * _NS_PER_SECOND
    assert projected.slow_engine_limitations
    results_html = built["results.html"].decode("utf-8")
    method_html = built["method.html"].decode("utf-8")
    speed_html = built["measuring-speed.html"].decode("utf-8")
    limitations_html = built["limitations.html"].decode("utf-8")

    for html_page in (results_html, method_html, speed_html):
        assert "Run elapsed times" in html_page
        assert "5 min 50 s" in html_page
        assert "4 min 40 s" in html_page
    for html_page in (results_html, limitations_html):
        plain_text = html.unescape(re.sub(r"<[^>]+>", "", html_page))
        assert "Where the time goes" in plain_text
        assert "explicit scalar loops written for teaching clarity" in plain_text
        assert "prebuilt library has no gfx1151 kernels" in plain_text
        assert "single-threaded casts and elementwise operations in burn-flex" in plain_text
        assert "Kokkos Kernels cannot pass BF16 matrix multiplications" in plain_text
        assert PYTORCH_LIMITATIONS_PARAGRAPH in plain_text
        assert NOT_YET_KNOWN in plain_text

    log_dir = tmp_path / "console-receipts"
    log_dir.mkdir()
    (log_dir / "benchmark.console").write_text(
        "10:00:00Z FINAL benchmark on "
        + ("b" * 40)
        + "\n10:01:00Z fwd-b1-cpp-hip: start; AC 1\n10:03:00Z fwd-b1-cpp-hip: exit 0\n"
        "10:04:00Z FINAL benchmark finished\n",
        encoding="utf-8",
    )
    (log_dir / "console-retry-cpp-hip-batch1.log").write_text(
        "10:59:00Z FINAL benchmark on "
        + ("b" * 40)
        + "\n11:00:00Z fwd-b1-cpp-hip-retry: start; AC 1\n"
        "11:01:30Z fwd-b1-cpp-hip-retry: exit 0\n",
        encoding="utf-8",
    )
    console_pin = ResultsPin(checkout, pin.revision, run_durations_paths=(log_dir,))
    console_method = products(v010_root, console_pin)["method.html"].decode("utf-8")
    assert "4 min 0 s" in console_method
    assert "1 min 30 s" in console_method
    assert "3 min 30 s" in console_method


def test_should_bind_legacy_headerless_followups_when_digest_matches_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a primary console matching the reviewed legacy manifest digest alongside a verified
    # headerless follow-up log AND an unverified copied-in 10-minute C++ HIP headerless log.
    log_dir = tmp_path / "legacy-dec7"
    log_dir.mkdir()
    primary = log_dir / "benchmark.console"
    primary.write_text(
        "10:00:00Z FINAL benchmark on "
        + ("a" * 40)
        + "\n10:01:00Z fwd-b1-cpp-hip: start; AC 1\n10:02:00Z fwd-b1-cpp-hip: exit 0\n"
        "10:05:00Z FINAL benchmark finished\n",
        encoding="utf-8",
    )
    verified_followup = log_dir / "console-retry-cpp-hip-batch1.log"
    verified_followup.write_text(
        "11:00:00Z fwd-b1-cpp-hip-retry: start; AC 1\n11:01:00Z fwd-b1-cpp-hip-retry: exit 0\n",
        encoding="utf-8",
    )
    unverified_25th = log_dir / "console-retry-cpp-hip-extra.log"
    unverified_25th.write_text(
        "12:00:00Z fwd-b1-cpp-hip-retry: start; AC 1\n12:10:00Z fwd-b1-cpp-hip-retry: exit 0\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        run_duration_console,
        "LEGACY_DEC7_PRIMARY_CONSOLE_SHA256",
        hashlib.sha256(primary.read_bytes()).hexdigest(),
    )
    monkeypatch.setattr(
        run_duration_console,
        "LEGACY_DEC7_FOLLOWUP_SHA256S",
        frozenset({hashlib.sha256(verified_followup.read_bytes()).hexdigest()}),
    )
    # When: console run durations are summarized from the legacy primary log.
    summary = summarize_console_run_durations(primary)
    # Then: only the manifest-verified follow-up counts and unverified extras are refused.
    assert summary.followup_attempt_count == 1
    assert summary.followup_elapsed_ns == 60 * _NS_PER_SECOND
    assert summary.engine_durations[0].elapsed_ns == 120 * _NS_PER_SECOND
    assert summary.engine_durations[0].record_count == _TWO_ATTEMPTS
    with pytest.raises(ValueError, match="lacks a verified source commit header"):
        summarize_console_run_durations(primary, followup_paths=(unverified_25th,))
