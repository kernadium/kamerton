"""Synthetic successor answers; never hardware or numerical qualification evidence."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
from benchmark_capability_answer_support import synthetic_assessment_predicate
from benchmark_fake_engine import fake_capability_fixture
from jsonschema import Draft202012Validator
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.measurement.measurement_admission import verify_route_capability_answers
from kamerton_benchmark.results.evidence import _verify_capability_predicate

from capability_admission.capability_evidence_fixture_support import REACTANT, attach_assessment


def _synthetic_topology(
    key: JsonObject, output: JsonObject, producer: JsonValue, facts: tuple[str, ...]
) -> JsonObject:
    slots: dict[str, JsonObject] = {
        fact: {
            "slot_state": "not_exposed",
            "reason_code": "synthetic_runtime_query_not_exposed",
            "non_exposure_evidence": {
                "provenance_class": "runtime_query",
                "executed_device_identity": copy.deepcopy(key),
                "query_id": "SYNTHETIC." + fact,
                "evidence_path": output["path"],
                "evidence_media_type": output["media_type"],
                "evidence_byte_count": output["byte_count"],
                "evidence_sha256": output["sha256"],
                "evidence_json_pointer": f"/topology_queries/{index}/query_result",
                "producer_identity_sha256": producer,
                "producer_argv": ["SYNTHETIC capability fixture"],
                "producer_exit_code": 0,
            },
        }
        for index, fact in enumerate(facts)
    }
    cache: JsonObject = {
        level: {
            field: slots[f"cache_hierarchy.{level}.{field}"] for field in ("capacity", "line_size")
        }
        for level in ("l1", "l2", "llc")
    }
    return {
        "compute_unit_count": slots["compute_unit_count"],
        "wave_width": slots["wave_width"],
        "shared_memory_size": slots["shared_memory_size"],
        "cache_hierarchy": cache,
    }


def _synthetic_predicates(
    key: JsonObject,
    dtypes: list[JsonValue],
    evidence: JsonObject,
    output: JsonObject,
    *,
    mapped: bool,
) -> list[JsonValue]:
    prefix = ".".join(str(key[name]) for name in ("engine_id", "backend_id", "provider_id"))
    predicates: list[JsonValue] = []
    for index, value in enumerate(dtypes):
        dtype = require_object(value, "dtype")
        for kind in ("type_present", "library_accelerated", "native_matrix_core_on_this_device"):
            identity = prefix + "." + str(dtype["dtype"]) + "." + kind
            row: JsonObject = key | {
                "predicate_id": identity,
                "predicate_value": dtype[kind],
                "evidence_reference": None,
            }
            if dtype[kind] == "not_claimed":
                row["missing_proof"] = "SYNTHETIC fixture has no emitted native-instruction proof"
            else:
                row["evidence_reference"] = {
                    "provenance_class": "compile_target",
                    "target_identity": key["target_identity"],
                    "capability_predicate": {
                        "predicate_id": identity,
                        "predicate_value": dtype[kind],
                    },
                    "evidence_path": output["path"],
                    "evidence_media_type": output["media_type"],
                    "evidence_byte_count": output["byte_count"],
                    "evidence_sha256": output["sha256"],
                    "evidence_json_pointer": "/predicate_values/" + identity
                    if mapped
                    else f"/dtype_predicates/{index}/{kind}",
                    "producer_identity_sha256": evidence["producer_identity_sha256"],
                    "producer_argv": ["SYNTHETIC capability fixture"],
                    "producer_exit_code": 0,
                }
            predicates.append(row)
    return predicates


def answer_fixture(mapped: bool) -> tuple[JsonObject, JsonObject, JsonObject, JsonObject]:
    """A proved fixture negative and a missing-proof answer remain separate."""
    execution: JsonObject = {
        "engine_id": "julia",
        "backend_id": "reactant_xla",
        "provider_id": "reactant_project_owned_optimizer",
        "device_id": "gfx1151",
    }
    key = execution | {"target_identity": {"scheme": "hip_gcn_arch_name", "value": "gfx1151"}}
    prefix = ".".join(str(execution[name]) for name in ("engine_id", "backend_id", "provider_id"))
    dtypes: list[JsonValue] = [
        {
            "dtype": dtype,
            "type_present": True,
            "library_accelerated": False,
            "native_matrix_core_on_this_device": "not_claimed",
        }
        for dtype in ("bf16", "fp32")
    ]
    values = {
        prefix + "." + str(require_object(row, "dtype")["dtype"]) + "." + kind: require_object(
            row, "dtype"
        )[kind]
        for row in dtypes
        for kind in ("type_present", "library_accelerated", "native_matrix_core_on_this_device")
    }
    facts = (
        "compute_unit_count",
        "wave_width",
        "shared_memory_size",
        *(
            f"cache_hierarchy.{level}.{field}"
            for level in ("l1", "l2", "llc")
            for field in ("capacity", "line_size")
        ),
    )
    evidence: JsonObject = {
        "schema": "kamerton.julia_reactant_capability_evidence/v1",
        "device_key": copy.deepcopy(key),
        "producer_identity_sha256": "a" * 64,
        "topology_queries": [
            {
                "fact_id": fact,
                "query_result": "not_exposed",
                "reason_code": "synthetic_runtime_query_not_exposed",
            }
            for fact in facts
        ],
    }
    evidence["predicate_values" if mapped else "dtype_predicates"] = (
        values if mapped else copy.deepcopy(dtypes)
    )
    attach_assessment(evidence, REACTANT)
    payload = canonical_json_bytes(evidence)
    output: JsonObject = {
        "path": "outputs/capability.json",
        "media_type": "application/json",
        "byte_count": str(len(payload)),
        "sha256": sha256_bytes(payload),
    }
    predicates = _synthetic_predicates(key, dtypes, evidence, output, mapped=mapped)
    predicates.append(synthetic_assessment_predicate(key, evidence, output))
    topology = _synthetic_topology(key, output, evidence["producer_identity_sha256"], facts)
    report: JsonObject = {
        "capabilities": {
            "device_rows": [
                key | {"dtype_capabilities": dtypes, "instruction_routes": [], "topology": topology}
            ],
            "predicate_rows": predicates,
        }
    }
    return report, evidence, output, execution


@pytest.mark.parametrize(
    "mapped", [pytest.param(False, id="dtype-rows"), pytest.param(True, id="predicate-map")]
)
def test_should_preserve_unknown_and_false_when_successor_answers_are_replayed(
    mapped: bool,
) -> None:
    # Given: synthetic negative proof and a distinct unclaimed instruction answer.
    report, evidence, output, execution = answer_fixture(mapped)
    # When: the same reader used by ordinary route capture and replay authenticates them.
    verify_route_capability_answers(report, evidence, output, execution)
    # Then: false retains evidence; unknown retains missing proof and no fabricated reference.
    predicates = require_array(
        require_object(report["capabilities"], "capabilities")["predicate_rows"], "predicates"
    )
    negative = require_object(predicates[1], "negative")
    unknown = require_object(predicates[2], "unknown")
    assert negative["predicate_value"] is False and negative["evidence_reference"] is not None
    assert unknown["predicate_value"] == "not_claimed" and unknown["evidence_reference"] is None
    assert (
        require_object(negative["evidence_reference"], "negative proof")["evidence_sha256"]
        == output["sha256"]
    )
    assert "emitted native-instruction proof" in str(unknown["missing_proof"])


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        pytest.param("blank-proof", "unknown answer must name missing proof", id="blank-proof"),
        pytest.param("claimed-proof", "unknown answer must name missing proof", id="claimed-proof"),
        pytest.param("string-false", "proven answer must be boolean", id="string-false"),
        pytest.param(
            "false-without-proof", "answer evidence must be an object", id="false-without-proof"
        ),
        pytest.param("join", "dtype/predicate answers do not join", id="answer-join"),
        pytest.param("digest", "proven answer evidence does not join", id="proof-digest"),
        pytest.param("extra-fp16", "required dtype answers differ", id="fp16-capability-row"),
        pytest.param(
            "instruction", "unknown or negative answer cannot claim matrix", id="unknown-isa-claim"
        ),
    ],
)
def test_should_reject_missing_or_invented_proof_when_successor_answers_change(
    fault: str, message: str
) -> None:
    # Given: one synthetic valid join with a deliberately changed answer or proof.
    report, evidence, output, execution = answer_fixture(False)
    capability = require_object(report["capabilities"], "capabilities")
    predicates = require_array(capability["predicate_rows"], "predicates")
    unknown = require_object(predicates[2], "unknown")
    device = require_object(require_array(capability["device_rows"], "devices")[0], "device")
    dtypes = require_array(device["dtype_capabilities"], "dtypes")
    if fault == "blank-proof":
        unknown["missing_proof"] = "  "
    elif fault == "claimed-proof":
        unknown["evidence_reference"] = {}
    elif fault == "string-false":
        unknown["predicate_value"] = "false"
        require_object(dtypes[0], "dtype")["native_matrix_core_on_this_device"] = "false"
    elif fault == "false-without-proof":
        unknown["predicate_value"] = False
        require_object(dtypes[0], "dtype")["native_matrix_core_on_this_device"] = False
        unknown.pop("missing_proof")
    elif fault == "join":
        unknown["predicate_value"] = False
    elif fault == "digest":
        require_object(require_object(predicates[0], "known")["evidence_reference"], "reference")[
            "evidence_sha256"
        ] = "b" * 64
    elif fault == "extra-fp16":
        dtypes.append(require_object(dtypes[0], "dtype") | {"dtype": "fp16"})
    else:
        device["instruction_routes"] = [
            {"claimed": True, "mechanism_kind": "matrix", "dtype": "bf16"}
        ]
    # When: normal capture/replay validates the changed public answers.
    with pytest.raises(BenchmarkError, match=message) as failure:
        verify_route_capability_answers(report, evidence, output, execution)
    # Then: malformed evidence cannot turn unknown into false or an instruction claim.
    assert failure.value.code == (
        "BENCH_SCHEMA_TYPE" if fault == "false-without-proof" else "BENCH_ROUTE_CAPABILITY"
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        pytest.param("producer_exit_code", 5, id="nonzero-producer"),
        pytest.param("producer_identity_sha256", "b" * 64, id="foreign-producer"),
        pytest.param(
            "evidence_json_pointer", "/dtype_predicates/0/library_accelerated", id="other-question"
        ),
        pytest.param("evidence_path", "outputs/other.json", id="other-artifact"),
        pytest.param("evidence_byte_count", "1", id="different-length"),
        pytest.param("evidence_media_type", "text/plain", id="different-format"),
    ],
)
def test_should_reject_unjoined_proof_when_a_resolving_reference_is_perturbed(
    field: str, value: JsonValue
) -> None:
    # Given: a proven positive fixture with one changed producer, pointer or artifact join.
    report, evidence, output, execution = answer_fixture(False)
    row = require_object(
        require_array(
            require_object(report["capabilities"], "capabilities")["predicate_rows"], "rows"
        )[0],
        "row",
    )
    require_object(row["evidence_reference"], "reference")[field] = value
    # When: the actual capture/replay reader verifies the same question.
    with pytest.raises(BenchmarkError, match="proven answer evidence does not join") as failure:
        verify_route_capability_answers(report, evidence, output, execution)
    # Then: a reference cannot borrow the same Boolean from another producer or question.
    assert failure.value.code == "BENCH_ROUTE_CAPABILITY"


@pytest.mark.parametrize(
    "foreign_device",
    [pytest.param(False, id="bound-runtime"), pytest.param(True, id="foreign-runtime")],
)
def test_should_join_runtime_query_when_the_reference_names_an_executed_device(
    foreign_device: bool,
) -> None:
    # Given: one fixture question resolved by runtime-query rather than compile-target scope.
    report, evidence, output, execution = answer_fixture(False)
    capabilities = require_object(report["capabilities"], "capabilities")
    row = require_object(require_array(capabilities["predicate_rows"], "rows")[0], "row")
    device = require_object(require_array(capabilities["device_rows"], "devices")[0], "device")
    reference = require_object(row["evidence_reference"], "reference")
    reference.update(
        provenance_class="runtime_query",
        query_id="SYNTHETIC-type-question",
        executed_device_identity={name: device[name] for name in execution}
        | {"target_identity": device["target_identity"]},
    )
    reference.pop("capability_predicate")
    reference.pop("target_identity")
    if foreign_device:
        require_object(reference["executed_device_identity"], "executed device")["device_id"] = (
            "foreign-device"
        )
    # When: ordinary route answer authentication resolves this runtime-bound question.
    if foreign_device:
        with pytest.raises(BenchmarkError, match="proven answer evidence does not join") as failure:
            verify_route_capability_answers(report, evidence, output, execution)
        observed_code = failure.value.code
    else:
        verify_route_capability_answers(report, evidence, output, execution)
        observed_code = None
    # Then: only the foreign scope is refused; the matched runtime retains its proven positive.
    assert observed_code == ("BENCH_ROUTE_CAPABILITY" if foreign_device else None)
    assert row["predicate_value"] is True


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        pytest.param("route", "capability answers belong to another route", id="foreign-route-key"),
        pytest.param(
            "answer", "proven answer evidence does not join", id="retained-boolean-disagreement"
        ),
        pytest.param(
            "unknown",
            "unknown answer differs from retained evidence",
            id="retained-unknown-disagreement",
        ),
    ],
)
def test_should_reject_disagreement_when_route_or_retained_answer_is_changed(
    fault: str, message: str
) -> None:
    # Given: independently retained evidence and a matching complete route answer.
    report, evidence, output, execution = answer_fixture(False)
    if fault == "route":
        capability = require_object(report["capabilities"], "capabilities")
        require_object(require_array(capability["device_rows"], "devices")[0], "device")[
            "device_id"
        ] = "foreign-device"
    else:
        dtype = require_object(require_array(evidence["dtype_predicates"], "dtypes")[0], "dtype")
        dtype["type_present" if fault == "answer" else "native_matrix_core_on_this_device"] = False
    # When: the actual generic route proof join reads the changed artifact or device.
    with pytest.raises(BenchmarkError, match=message) as failure:
        verify_route_capability_answers(report, evidence, output, execution)
    # Then: neither a new route key nor substituted bytes inherit the original proof.
    assert failure.value.code == "BENCH_ROUTE_CAPABILITY"


@pytest.mark.parametrize(
    ("fault", "message", "code"),
    [
        pytest.param(
            "device",
            "capability predicate device differs",
            "BENCH_ENGINE_EVIDENCE",
            id="foreign-device",
        ),
        pytest.param(
            "provider-unknown",
            "unclaimed capability proof differs",
            "BENCH_ENGINE_EVIDENCE",
            id="unknown-provider-question",
        ),
        pytest.param(
            "boolean-missing",
            "proven capability must be boolean with proof",
            "BENCH_ENGINE_EVIDENCE",
            id="boolean-with-missing-proof",
        ),
        pytest.param(
            "boolean-no-reference",
            "predicate evidence must be an object",
            "BENCH_SCHEMA_TYPE",
            id="boolean-without-reference",
        ),
    ],
)
def test_should_reject_invalid_dotnet_proof_when_private_evidence_boundary_is_targeted(
    fault: str, message: str, code: str
) -> None:
    # Given: the synthetic educational producer, with a targeted invalid strict-provider row.
    capabilities, evidence = fake_capability_fixture()
    row = next(
        require_object(value, "predicate")
        for value in require_array(capabilities["predicate_rows"], "predicates")
        if str(require_object(value, "predicate")["predicate_id"]).endswith(
            "execution_environment_strict_scalar_semantics"
        )
    )
    device = require_object(evidence["device_key"], "device")
    reference = require_object(row["evidence_reference"], "reference")
    output = {
        name: reference["evidence_" + name]
        for name in ("path", "media_type", "byte_count", "sha256")
    }
    if fault == "device":
        row["device_id"] = "foreign-device"
    elif fault == "provider-unknown":
        row.update(
            predicate_value="not_claimed",
            evidence_reference=None,
            missing_proof="SYNTHETIC absent provider proof",
        )
        evidence["predicate_value"] = "not_claimed"
    elif fault == "boolean-missing":
        row["missing_proof"] = "SYNTHETIC contradictory proof"
    else:
        row["evidence_reference"] = None
    # When: the engine-evidence predicate branch is reached without preceding schema refusal.
    with pytest.raises(BenchmarkError, match=message) as failure:
        _verify_capability_predicate(
            row, evidence, output, device, str(evidence["producer_identity_sha256"])
        )
    # Then: the planted branch fires with its specific typed error, not an unrelated failure.
    assert failure.value.code == code


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param(None, id="valid-unclaimed"),
        pytest.param("missing", id="missing-proof"),
        pytest.param("blank", id="blank-proof"),
        pytest.param("provider", id="provider-not-dtype"),
        pytest.param("reference", id="unknown-with-reference"),
        pytest.param("boolean", id="boolean-with-missing-proof"),
        pytest.param("fact", id="unknown-fact-predicate"),
    ],
)
def test_should_keep_unknown_in_dtype_rows_when_successor_schema_is_applied(
    fault: str | None,
) -> None:
    # Given: the existing public schema and a synthetic unclaimed dtype row.
    report, _evidence, _output, _execution = answer_fixture(False)
    row = require_object(
        require_array(
            require_object(report["capabilities"], "capabilities")["predicate_rows"], "rows"
        )[2],
        "row",
    )
    schema = load_json(
        Path(__file__).resolve().parents[4]
        / "benchmarks/schemas/cell-artifact-manifest.schema.json",
        "schema",
    )
    definition = "predicateRow"
    if fault == "missing":
        row.pop("missing_proof")
    elif fault == "blank":
        row["missing_proof"] = "  "
    elif fault == "provider":
        row["predicate_id"] = "julia.reactant_xla.provider.target_identity_observed"
    elif fault == "reference":
        row["evidence_reference"] = {}
    elif fault == "boolean":
        row["predicate_value"] = False
    elif fault == "fact":
        row = {"predicate_id": row["predicate_id"], "predicate_value": "not_claimed"}
        definition = "predicateReference"
    # When: the same schema validates public result and fact-slot predicate shapes.
    errors = list(
        Draft202012Validator(
            {"$defs": schema["$defs"], "$ref": "#/$defs/" + definition}
        ).iter_errors(row)
    )
    # Then: only a dtype unknown with explicit missing proof is valid; fact predicates stay boolean.
    assert bool(errors) == (fault is not None)
