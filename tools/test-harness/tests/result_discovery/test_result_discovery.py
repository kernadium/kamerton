"""Report and verify without --bundle never skip a result bundle that fails verification."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from benchmark_adaptive_worker_support import run_queued_job, stub_build
from benchmark_measurement_support import create_measurement_repository
from benchmark_support import run_git
from benchmark_train_support import create_training_repository
from kamerton_benchmark.cli import main
from kamerton_benchmark.jsonio import (
    JsonObject,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
)
from kamerton_benchmark.measurement import measurement_routes
from kamerton_benchmark.models import load_plan
from kamerton_benchmark.storage.store import FileStore
from measurement.test_benchmark_measurement_execution import (
    measured_bundle as measured_bundle_fixture,
)

measured_bundle = measured_bundle_fixture

# A manifest schema identifier the public schema check does not recognize.
_UNKNOWN_MANIFEST_SCHEMA = "unknown.benchmark-cell-manifest/v1"
# Contract: errorEntry.message maxLength in benchmarks/schemas/command-envelope.schema.json.
_ENVELOPE_MESSAGE_CHARACTERS = 4096
_FAILED = "result bundles failed verification: "
_TWO_CELLS = ("cell-one", "cell-two")


@pytest.fixture(scope="module")
def two_cell_bundles(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """Return both complete result bundles of one two-cell fake measurement job."""
    fake = create_measurement_repository(
        tmp_path_factory.mktemp("two-cell-measured"),
        fake=create_training_repository(
            tmp_path_factory.mktemp("two-cell-training"), cell_ids=_TWO_CELLS
        ),
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(measurement_routes, "_registered_build", stub_build)
        store = FileStore(fake.root / "build/benchmark")
        try:
            store.add_job(
                load_plan(fake.root, fake.plan),
                expected_revision=0,
                client_request_id="two-cell-add",
            )
            result = run_queued_job(fake.root, store)
        finally:
            store.close()
    first, second = (
        fake.root / "build/benchmark" / str(bundle)
        for bundle in require_array(result["result_bundles"], "bundles")
    )
    return first, second


def _state_root(tmp_path: Path) -> Path:
    """Return an unused state root at <fresh Git repository>/build/benchmark/discovery."""
    repository = tmp_path / "repository"
    repository.mkdir()
    run_git(repository, "init", "--quiet")
    return repository / "build/benchmark/discovery"


def _place(
    bundle: Path,
    state_root: Path,
    *,
    job_directory: str | None = None,
    cell_bank: str | None = None,
) -> Path:
    """Copy one real result bundle to results/<job>/<cell>/ below a state root."""
    job = bundle.parents[1].name if job_directory is None else job_directory
    cell = bundle.parent.name if cell_bank is None else cell_bank
    destination = state_root / "results" / job / cell / bundle.name
    shutil.copytree(bundle, destination, copy_function=shutil.copyfile)
    return destination


def _break(bundle: Path, failure: str) -> str:
    """Make a copied bundle fail verification the way retained bundles do; return its code."""
    if failure == "unknown-manifest-schema":
        manifest = load_json(bundle / "manifest.json", "copied manifest", canonical=True)
        manifest["schema"] = _UNKNOWN_MANIFEST_SCHEMA
        (bundle / "manifest.json").write_bytes(canonical_json_bytes(manifest))
        return "BENCH_PUBLIC_SCHEMA"
    # One retained artifact gains a byte after publication.
    with (bundle / "report.json").open("ab") as report:
        report.write(b"\n")
    return "BENCH_MANIFEST_DIGEST"


def _read(
    command: str, state_root: Path, capsys: pytest.CaptureFixture[str], *bundles: Path
) -> tuple[int, JsonObject]:
    """Run one public read in process; the repository root is the state root's third parent."""
    named = [argument for bundle in bundles for argument in ("--bundle", str(bundle))]
    exit_code = main(
        [
            command,
            *named,
            "--repository-root",
            str(state_root.parents[2]),
            "--state-root",
            str(state_root),
            "--json",
        ]
    )
    return exit_code, require_object(json.loads(capsys.readouterr().out), "command envelope")


def _error(envelope: JsonObject) -> JsonObject:
    return require_object(require_array(envelope["errors"], "errors")[0], "error")


def _named(bundle: Path, state_root: Path, code: str) -> str:
    return f"{bundle.relative_to(state_root).as_posix()} ({code})"


@pytest.mark.parametrize(
    "command", [pytest.param("report", id="report"), pytest.param("verify", id="verify")]
)
@pytest.mark.parametrize(
    "failure",
    [
        pytest.param("unknown-manifest-schema", id="unknown-manifest-schema"),
        pytest.param("grown-artifact", id="grown-retained-artifact"),
    ],
)
def test_should_refuse_naming_the_bundle_and_its_code_when_the_only_bundle_fails(
    measured_bundle: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    command: str,
    failure: str,
) -> None:
    # Given: a state root whose one finished result bundle no longer verifies.
    state_root = _state_root(tmp_path)
    failing = _place(measured_bundle, state_root)
    code = _break(failing, failure)

    # When: a viewer asks for results without naming a bundle.
    exit_code, envelope = _read(command, state_root, capsys)

    # Then: the answer is not "nothing finished"; it names the bundle with its own error code.
    assert exit_code == 1
    assert _error(envelope) == {
        "code": "BENCH_RESULTS_UNVERIFIED",
        "message": _FAILED + _named(failing, state_root, code),
    }


@pytest.mark.parametrize(
    "command", [pytest.param("report", id="report"), pytest.param("verify", id="verify")]
)
def test_should_keep_the_bundles_own_refusal_when_the_failing_bundle_is_named(
    measured_bundle: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], command: str
) -> None:
    # Given: a state root whose one finished result bundle uses an unknown manifest schema.
    state_root = _state_root(tmp_path)
    failing = _place(measured_bundle, state_root)
    _break(failing, "unknown-manifest-schema")

    # When: the viewer names that bundle with --bundle.
    exit_code, envelope = _read(command, state_root, capsys, failing)

    # Then: --bundle answers as before, with the bundle's own code and not the discovery code.
    assert exit_code == 1
    assert _error(envelope)["code"] == "BENCH_PUBLIC_SCHEMA"


@pytest.mark.parametrize(
    "command", [pytest.param("report", id="report"), pytest.param("verify", id="verify")]
)
def test_should_name_only_the_failing_bundle_when_a_complete_bundle_is_also_found(
    measured_bundle: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], command: str
) -> None:
    # Given: one complete result bundle and one bundle using an unknown manifest schema.
    state_root = _state_root(tmp_path)
    _place(measured_bundle, state_root)
    failing = _place(measured_bundle, state_root, job_directory="job-other")
    _break(failing, "unknown-manifest-schema")

    # When: a viewer asks for results without naming a bundle.
    exit_code, envelope = _read(command, state_root, capsys)

    # Then: the complete bundle does not hide the failure, and only the failure is named.
    assert exit_code == 1
    assert _error(envelope) == {
        "code": "BENCH_RESULTS_UNVERIFIED",
        "message": _FAILED + _named(failing, state_root, "BENCH_PUBLIC_SCHEMA"),
    }


@pytest.mark.parametrize(
    "command", [pytest.param("report", id="report"), pytest.param("verify", id="verify")]
)
@pytest.mark.parametrize(
    "empty_cell_bank",
    [pytest.param(False, id="fresh-state-root"), pytest.param(True, id="empty-cell-bank")],
)
def test_should_answer_results_empty_when_the_state_root_holds_no_bundle(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], command: str, empty_cell_bank: bool
) -> None:
    # Given: a fresh state root, or one whose only cell bank never received a result.
    state_root = _state_root(tmp_path)
    if empty_cell_bank:
        (state_root / "results/job-unfinished/cell-one").mkdir(parents=True)

    # When: a viewer asks for results without naming a bundle.
    exit_code, envelope = _read(command, state_root, capsys)

    # Then: a state root without any bundle keeps the empty-results answer.
    assert exit_code == 1
    assert _error(envelope) == {
        "code": "BENCH_RESULTS_EMPTY",
        "message": "no complete development result bundle exists",
    }


@pytest.mark.parametrize(
    "command", [pytest.param("report", id="report"), pytest.param("verify", id="verify")]
)
def test_should_answer_as_for_the_named_bundle_when_every_found_bundle_verifies(
    measured_bundle: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], command: str
) -> None:
    # Given: a state root whose only result bundle verifies.
    state_root = _state_root(tmp_path)
    complete = _place(measured_bundle, state_root)

    # When: the same read runs by discovery and with the bundle named explicitly.
    discovered = _read(command, state_root, capsys)
    named = _read(command, state_root, capsys, complete)

    # Then: discovery succeeds with exactly the answer the named bundle gives.
    assert discovered[0] == 0
    assert discovered == named


def test_should_report_every_planned_cell_when_both_cells_of_a_job_verify(
    two_cell_bundles: tuple[Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: both complete result bundles of one two-cell job.
    state_root = _state_root(tmp_path)
    placed = [_place(bundle, state_root) for bundle in two_cell_bundles]

    # When: a viewer asks for the report by discovery and with both bundles named.
    discovered = _read("report", state_root, capsys)
    named = _read("report", state_root, capsys, *placed)

    # Then: discovery reports both planned cells, exactly as naming both bundles does.
    assert discovered[0] == 0
    assert discovered == named
    data = require_object(discovered[1]["data"], "report data")
    cell_reports = require_array(data["cell_reports"], "cell reports")
    assert [require_object(row, "cell report")["cell_id"] for row in cell_reports] == list(
        _TWO_CELLS
    )


@pytest.mark.parametrize(
    "command", [pytest.param("report", id="report"), pytest.param("verify", id="verify")]
)
def test_should_name_the_failing_cell_bundle_when_one_cell_of_a_job_fails(
    two_cell_bundles: tuple[Path, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    command: str,
) -> None:
    # Given: a two-cell job whose second cell's bundle gained a byte after publication.
    state_root = _state_root(tmp_path)
    second = [_place(bundle, state_root) for bundle in two_cell_bundles][1]
    _break(second, "grown-artifact")

    # When: a viewer asks for results without naming a bundle.
    exit_code, envelope = _read(command, state_root, capsys)

    # Then: the failing cell is named, not reported as a missing or duplicated planned cell.
    assert exit_code == 1
    assert _error(envelope) == {
        "code": "BENCH_RESULTS_UNVERIFIED",
        "message": _FAILED + _named(second, state_root, "BENCH_MANIFEST_DIGEST"),
    }


def test_should_count_the_unlisted_failures_when_their_names_exceed_the_message_limit(
    measured_bundle: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: a 24-cell job using an unknown manifest schema; its 62-character cell identifiers
    # make the failing bundles' names longer than one envelope message.
    state_root = _state_root(tmp_path)
    failing = [
        _place(
            measured_bundle,
            state_root,
            cell_bank=f"network2-dotnet-batch{ordinal:02d}-start8-16-max512-wall7200-sessioncase",
        )
        for ordinal in range(24)
    ]
    for bundle in failing:
        _break(bundle, "unknown-manifest-schema")

    # When: a viewer asks for verification without naming a bundle.
    exit_code, envelope = _read("verify", state_root, capsys)

    # Then: the refusal stays a valid envelope that lists the first failures in path order and
    # counts the rest.
    message = str(_error(envelope)["message"])
    listed = [
        bundle for bundle in failing if _named(bundle, state_root, "BENCH_PUBLIC_SCHEMA") in message
    ]
    assert exit_code == 1
    assert _error(envelope)["code"] == "BENCH_RESULTS_UNVERIFIED"
    assert 0 < len(listed) < len(failing)
    assert listed == failing[: len(listed)]
    assert message.endswith(f"; {len(failing) - len(listed)} more not listed")
    assert len(message) <= _ENVELOPE_MESSAGE_CHARACTERS
