"""Learning commands stay explicit; public schemas retain the actual result variants."""

import dataclasses
import json
import shutil
import urllib.request
from copy import deepcopy
from pathlib import Path

import pytest
from kamerton_benchmark import cli
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    load_json,
    public_schema_dependencies,
    require_array,
    require_object,
    validate_public_document,
)
from kamerton_benchmark.learning import check as learning_check
from kamerton_benchmark.learning.cli import load_task

from learning.learning_task_support import LearningBank

_ROOT = Path(__file__).resolve().parents[4]
_SCHEMA = "command-envelope.schema.json"


def test_should_expose_optional_commands_when_learning_help_is_requested() -> None:
    # Given: the normal benchmark command parser.
    parser = cli._create_parser()
    # When: the user explicitly chooses a download rather than a check or timed benchmark.
    arguments = parser.parse_args(
        [
            "learning",
            "download",
            "--dataset",
            "fashion_mnist",
            "--cache",
            "/cache/fashion-mnist",
        ]
    )
    # Then: no action executes during parsing and the command has its own explicit handler.
    assert arguments.command_name == "learning.download"
    assert arguments.dataset == "fashion_mnist"
    assert arguments.cache == Path("/cache/fashion-mnist")


@pytest.mark.parametrize(
    "version",
    (
        pytest.param("v1", id="current"),
        pytest.param("v2", id="unknown"),
    ),
)
def test_should_accept_only_current_tasks_when_no_threshold_has_been_selected(
    tmp_path: Path,
    version: str,
) -> None:
    # Given: supplied artifact references without an invented acceptance threshold.
    path = tmp_path / "task.json"
    path.write_bytes(
        canonical_json_bytes(
            {
                "schema": "kamerton.learning-task/" + version,
                "reference_initial_state": {},
                "heldout_batches": [],
                "threshold": None,
            }
        )
    )
    # When: the command reads the task declaration (actual artifact admission happens at execution).
    if version == "v1":
        task = load_task(path)
        # Then: the absence of a passmark remains explicit.
        assert task.threshold is None
    else:
        # Another version is refused, not read by a compatibility shim.
        with pytest.raises(BenchmarkError, match="version is unsupported"):
            load_task(path)


def _envelope(result: JsonObject) -> JsonObject:
    return {
        "command": "learning.check",
        "data": {"result": result, "bundle": "TEST_ONLY_bundle", "training_qualification": False},
        "errors": [],
        "schema": cli.COMMAND_SCHEMA,
        "status": "success",
    }


def _public_invocation(
    bank: LearningBank, monkeypatch: pytest.MonkeyPatch
) -> learning_check.LearningInvocation:
    for name in ("reverify_route_inputs", "verify_bound_launch"):
        monkeypatch.setattr(learning_check, name, lambda *_args, **_kwargs: None)
    return dataclasses.replace(
        bank.invocation,
        verify_route=learning_check.prepared_route_check(
            bank.root, bank.invocation.route_binding, bank.invocation.storage.store, 10
        ),
    )


@pytest.mark.parametrize(
    "variant",
    (
        pytest.param("passed", id="judged-pass"),
        pytest.param("failed", id="judged-fail"),
        pytest.param("observed_unjudged", id="no-threshold"),
        pytest.param("cannot-train", id="not-started-capabilities"),
        pytest.param("no-profile", id="not-started-without-training-profile"),
        pytest.param("dtype-false", id="dtype-admission-refusal"),
        pytest.param("init", id="init-pair-refusal"),
        pytest.param("train", id="train-pair-refusal"),
        pytest.param("forward", id="heldout-pair-refusal"),
    ),
)
def test_should_close_actual_result_when_learning_producer_returns_a_variant(
    learning_bank: LearningBank, monkeypatch: pytest.MonkeyPatch, variant: str
) -> None:
    # Given: the existing fake route; the actual route-check callback emits its public shape.
    bank = learning_bank
    invocation = _public_invocation(bank, monkeypatch)
    task = bank.task
    if variant == "failed":
        bank.route.behaviour = "stalls"
    elif variant == "observed_unjudged":
        task = dataclasses.replace(task, threshold=None)
    elif variant in {"cannot-train", "no-profile"}:
        bank.route.training_status = "not_started"
        if variant == "no-profile":
            invocation = dataclasses.replace(
                invocation, cell=dataclasses.replace(invocation.cell, training_profile=None)
            )
    elif variant == "dtype-false":

        def refuse_dtype(*_args: object, **_kwargs: object) -> JsonObject:
            raise BenchmarkError("BENCH_CAPABILITY_EVIDENCED_FALSE", "TEST_ONLY false dtype")

        monkeypatch.setattr(learning_check, "verified_capabilities", refuse_dtype)
    elif variant in {"init", "train", "forward"}:
        bank.route.refusal = (variant, "software_managed_shared_memory_route_present", 5)
    # When: the real learning result/check/artifact owners produce the retained result.
    result = learning_check.run_learning_check(invocation, task)
    envelope = _envelope(result)
    validate_public_document(_ROOT, _SCHEMA, envelope)
    # Then: no nested result object silently admits an adjacent unknown member.
    for target in _nested_result_objects(result, variant):
        target["adjacent_unknown"] = True
        with pytest.raises(BenchmarkError) as failure:
            validate_public_document(_ROOT, _SCHEMA, envelope)
        assert failure.value.code == "BENCH_PUBLIC_SCHEMA"
        del target["adjacent_unknown"]


def _nested_result_objects(result: JsonObject, variant: str) -> list[JsonObject]:
    targets = [
        result,
        require_object(
            require_array(result["route_verification"], "route checks")[0], "route check"
        ),
    ]
    if result["workload"] is not None:
        targets.append(require_object(result["workload"], "workload"))
    if "initial_state" in result:
        initial = require_object(result["initial_state"], "initial state")
        heldout = require_object(require_array(result["heldout_batches"], "heldout")[0], "batch")
        targets.extend([initial, require_object(initial["initial_parameters"], "member"), heldout])
        targets.append(require_object(heldout["input"], "heldout input"))
        if result["assessment"] is not None:
            assessment = require_object(result["assessment"], "assessment")
            targets.extend([assessment, require_object(assessment["reference_record"], "record")])
    else:
        evidence = require_object(result["refusal_evidence"], "refusal evidence")
        targets.append(evidence)
        if variant in {"cannot-train", "no-profile"}:
            targets.append(require_object(evidence["capabilities"], "capabilities"))
        elif variant == "dtype-false":
            targets.append(require_object(evidence["admission_error"], "admission error"))
        else:
            request = require_object(evidence["request"], "request")
            report = require_object(evidence["report"], "report")
            response = require_object(evidence["worker_response"], "worker response")
            targets.extend(
                [
                    request,
                    require_object(request["configuration"], "configuration"),
                    report,
                    require_object(report["provenance"], "provenance"),
                    require_object(report["refusal"], "refusal"),
                    response,
                    require_object(response["stdout"], "stdout"),
                    require_object(evidence["advertised_predicate"], "predicate"),
                ]
            )
    return targets


def test_should_retain_crash_result_when_the_cli_has_no_successful_payload(
    learning_bank: LearningBank, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: the real failure producer retains an error without completed-step/route claims.
    bank = learning_bank
    bank.route.refusal = ("train", "software_managed_shared_memory_route_present", 3)
    with pytest.raises(BenchmarkError) as failure:
        learning_check.run_learning_check(bank.invocation, bank.task)
    result = bank.result_document()
    assert result["status"] == "failed" and "step_count" not in result
    assert "workload" not in result and "route_verification" not in result
    _validate_retained_failure(bank.root, result)
    with pytest.raises(BenchmarkError):
        validate_public_document(_ROOT, _SCHEMA, _envelope(result))

    def failed_handler(*_args: object) -> JsonObject:
        raise failure.value

    monkeypatch.setattr("kamerton_benchmark.learning.cli._check", failed_handler)
    monkeypatch.setattr(cli, "_resolve_roots", lambda _arguments: (_ROOT, None))
    # When: the actual CLI catches that same error, rather than returning the retained record.
    assert (
        cli.main(
            [
                "learning",
                "check",
                "--plan",
                "unused",
                "--cell",
                "unused",
                "--task",
                "unused",
                "--run-id",
                "unused",
                "--json",
            ]
        )
        == 1
    )
    envelope = json.loads(capsys.readouterr().out)
    # Then: its closed error envelope has null data and no invented successful learning result.
    assert envelope["command"] == "learning.check" and envelope["data"] is None
    assert envelope["errors"] == [{"code": failure.value.code, "message": str(failure.value)}]
    validate_public_document(_ROOT, _SCHEMA, envelope)


def _validate_retained_failure(root: Path, result: JsonObject) -> None:
    schema = _copy_public_schemas(root)
    schema["oneOf"] = [{"$ref": "#/$defs/learningObservation"}]
    (root / "benchmarks/schemas" / _SCHEMA).write_bytes(canonical_json_bytes(schema))
    validate_public_document(root, _SCHEMA, result)
    mutation = deepcopy(result)
    require_object(mutation["error"], "error")["adjacent_unknown"] = True
    with pytest.raises(BenchmarkError):
        validate_public_document(root, _SCHEMA, mutation)


def _copy_public_schemas(root: Path) -> JsonObject:
    schemas = root / "benchmarks/schemas"
    schemas.mkdir(parents=True)
    schema = load_json(_ROOT / "benchmarks/schemas" / _SCHEMA, "schema")
    (schemas / _SCHEMA).write_bytes(canonical_json_bytes(schema))
    for dependency in public_schema_dependencies(_SCHEMA):
        shutil.copyfile(_ROOT / "benchmarks/schemas" / dependency, schemas / dependency)
    return schema


def test_should_invalidate_cached_validator_when_referenced_schema_bytes_change(
    learning_bank: LearningBank, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: an actual not-started result uses the existing closed capability report schema.
    bank = learning_bank
    bank.route.training_status = "not_started"
    result = learning_check.run_learning_check(_public_invocation(bank, monkeypatch), bank.task)
    _copy_public_schemas(bank.root)
    envelope = _envelope(result)
    validate_public_document(bank.root, _SCHEMA, envelope)
    # When: only that dependency's accepted report status changes after the first validation.
    path = bank.root / "benchmarks/schemas/cell-artifact-manifest.schema.json"
    dependency = load_json(path, "dependency schema")
    definitions = require_object(dependency["$defs"], "definitions")
    report = require_object(definitions["engineReport"], "report schema")
    require_object(report["properties"], "report properties")["status"] = {"const": "changed"}
    path.write_bytes(canonical_json_bytes(dependency))
    # Then: the cached original validator cannot silently accept the now-invalid result.
    with pytest.raises(BenchmarkError) as failure:
        validate_public_document(bank.root, _SCHEMA, envelope)
    assert failure.value.code == "BENCH_PUBLIC_SCHEMA"


@pytest.mark.parametrize(
    "reference",
    (
        pytest.param("https://unregistered.invalid/unknown.schema.json", id="remote"),
        pytest.param("file:///unregistered/unknown.schema.json", id="unregistered-file"),
    ),
)
def test_should_refuse_unknown_schema_reference_when_network_retrieval_is_not_attempted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reference: str
) -> None:
    # Given: an unknown remote reference in a test-owned copy of the public schema.
    schema = _copy_public_schemas(tmp_path)
    schema["oneOf"] = [{"$ref": reference}]
    (tmp_path / "benchmarks/schemas" / _SCHEMA).write_bytes(canonical_json_bytes(schema))

    def unexpected_network(*_args: object, **_kwargs: object) -> None:
        pytest.fail("public schema validation attempted network retrieval")

    monkeypatch.setattr(urllib.request, "urlopen", unexpected_network)
    # When: the ordinary public validator encounters the reference.
    with pytest.raises(BenchmarkError) as failure:
        validate_public_document(tmp_path, _SCHEMA, {})
    # Then: only the fixed offline resources are available and the ordinary error is retained.
    assert failure.value.code == "BENCH_PUBLIC_SCHEMA"
