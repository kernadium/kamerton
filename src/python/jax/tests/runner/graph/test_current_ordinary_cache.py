"""Current ordinary cache transport, exact restoration and original-producer authority controls."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

import pytest
import rfc8785
from kamerton_python_shared.runner.artifact_formats import PROTOCOL_CONTRACT, TENSORPACK_FORMAT

from kamerton_jax import engine
from kamerton_jax._internal import ordinary_runtime
from kamerton_jax.runner.__main__ import execute_ordinary_operation, main
from kamerton_jax.runner._ordinary_graph import tensor_records
from runner.graph.test_current_ordinary_graph import (
    _execute_host_source,
    _graph_document,
    _standing,
)


def _producer(
    directory: Path,
    compute: Literal["fp32", "bf16"],
    loss: Literal["mean_squared_error", "softmax_cross_entropy"] = "mean_squared_error",
    mode: Literal["jax_grad"] = "jax_grad",
) -> tuple[dict[str, Any], dict[str, Any]]:
    document = _graph_document(directory, "forward", loss, compute)
    document["configuration"]["execution_configuration"]["configuration_id"] = mode
    document["requested_execution"]["configuration_id"] = mode
    document["expected_outputs"].append(
        {
            "name": "activation_cache",
            "contract_id": TENSORPACK_FORMAT[0],
            "media_type": TENSORPACK_FORMAT[1],
            "path": "graph-outputs/cache.tpk",
        }
    )
    report_path = directory / "graph-outputs/forward-report.json"
    report = _execute_host_source(document, directory, report_path)
    assert report.exit_code == 0, report_path.read_text()
    return document, json.loads(report_path.read_bytes())


def _report_reference(directory: Path, path: str) -> dict[str, str]:
    payload = (directory / path).read_bytes()
    return {
        "name": "activation_cache_report",
        "contract_id": PROTOCOL_CONTRACT,
        "media_type": "application/json",
        "path": path,
        "byte_count": str(len(payload)),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def _consumer(
    directory: Path, source: dict[str, Any], report: dict[str, Any], verb: str
) -> dict[str, Any]:
    configuration = source["configuration"].copy()
    outputs = {item["name"]: item for item in report["outputs"]}
    inputs = [
        outputs["activation_cache"],
        _report_reference(directory, "graph-outputs/forward-report.json"),
    ]
    if verb == "backward-from-cache":
        names: tuple[str, ...] = ("backward_output", "gradient_snapshot")
        inputs.extend(item for item in source["inputs"] if item["name"] in ("parameters", "target"))
    else:
        names = ("activation_cache",)
        configuration["workload_configuration"] = None
    return {
        **source,
        "request_id": "consumer_" + verb,
        "verb": verb,
        "configuration": configuration,
        "inputs": inputs,
        "output_directory": "consumer-outputs",
        "expected_outputs": [
            {
                "name": name,
                "contract_id": TENSORPACK_FORMAT[0],
                "media_type": TENSORPACK_FORMAT[1],
                "path": f"consumer-outputs/{verb}-{name}.tpk",
            }
            for name in names
        ],
    }


class WhenCurrentOrdinaryCacheIsTransported:
    @pytest.mark.parametrize(
        "compute",
        ("fp32", "bf16"),
        ids=(
            "fp32",
            "bf16",
        ),
    )
    @pytest.mark.parametrize(
        "loss",
        ("mean_squared_error", "softmax_cross_entropy"),
        ids=(
            "mean_squared_error",
            "softmax_cross_entropy",
        ),
    )
    def should_retain_only_output_when_forward_omits_backward_cache(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        compute: Literal["fp32", "bf16"],
        loss: Literal["mean_squared_error", "softmax_cross_entropy"],
    ) -> None:
        # Given: a same-input cached baseline and a request explicitly omitting the cache
        _standing(monkeypatch)
        source, producer = _producer(tmp_path, compute, loss)
        plain = {
            **source,
            "output_directory": "plain-outputs",
            "expected_outputs": [
                {**item, "path": "plain-outputs/" + item["name"] + ".tpk"}
                for item in source["expected_outputs"]
                if item["name"] != "activation_cache"
            ],
        }
        monkeypatch.setattr(
            engine,
            "forward",
            lambda *_args, **_kwargs: pytest.fail("omitted cache entered retaining forward"),
        )

        # When: the actual process chooses the private output-only graph route
        report = _execute_host_source(plain, tmp_path, tmp_path / "plain-outputs/report.json")

        # Then: neither cache authority nor a residual pack is returned or represented
        assert report.exit_code == 0, (tmp_path / "plain-outputs/report.json").read_text()
        expected = {item["name"]: item for item in producer["outputs"]}
        for item in report.outputs:
            assert (tmp_path / item.path).read_bytes() == (
                tmp_path / expected[item.name]["path"]
            ).read_bytes()
        assert {item.name for item in report.outputs} == {"output", "loss"}
        assert (
            json.loads((tmp_path / "plain-outputs/report.json").read_bytes())["provenance"][
                "snapshots"
            ]
            == []
        )

    @pytest.mark.parametrize(
        "compute",
        ("fp32", "bf16"),
        ids=(
            "fp32",
            "bf16",
        ),
    )
    @pytest.mark.parametrize(
        "loss",
        ("mean_squared_error", "softmax_cross_entropy"),
        ids=(
            "mean_squared_error",
            "softmax_cross_entropy",
        ),
    )
    def should_restore_backward_and_dump_exact_bytes_when_original_forward_report_is_supplied(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        compute: Literal["fp32", "bf16"],
        loss: Literal["mean_squared_error", "softmax_cross_entropy"],
    ) -> None:
        # Given: actual original cache production and a separately executed direct backward baseline
        _standing(monkeypatch)
        source, producer = _producer(tmp_path, compute, loss)
        direct = {
            **source,
            "verb": "backward",
            "output_directory": "direct-outputs",
            "expected_outputs": [
                {
                    "name": name,
                    "contract_id": TENSORPACK_FORMAT[0],
                    "media_type": TENSORPACK_FORMAT[1],
                    "path": f"direct-outputs/{name}.tpk",
                }
                for name in ("backward_output", "gradient_snapshot")
            ],
        }
        baseline = _execute_host_source(direct, tmp_path, tmp_path / "direct-outputs/report.json")
        assert baseline.exit_code == 0
        monkeypatch.setattr(
            engine, "forward", lambda *_args, **_kwargs: pytest.fail("cache consumer reran forward")
        )

        # When: the actual ordinary process entry consumes exact stored cache tensors
        backward = _consumer(tmp_path, source, producer, "backward-from-cache")
        request = tmp_path / "consumer.json"
        request.write_bytes(json.dumps(backward).encode())
        report_path = tmp_path / "consumer-outputs/backward-report.json"
        # This fixture exercises the actual public FP32 CLI route, not BF16 qualification.
        exit_code = (
            _execute_host_source(backward, tmp_path, report_path).exit_code
            if compute == "bf16"
            else main(
                ["backward-from-cache", "--request", str(request), "--report", str(report_path)]
            )
        )
        assert exit_code == 0, report_path.read_text()
        observed = json.loads(report_path.read_bytes())

        # Then: backward bytes equal the direct owned route and the new snapshot names its own phase
        expected = {item.name: (tmp_path / item.path).read_bytes() for item in baseline.outputs}
        for item in observed["outputs"]:
            assert (tmp_path / item["path"]).read_bytes() == expected[item["name"]]
        assert (
            observed["provenance"]["snapshots"][0]["snapshot_identity"]["producer_verb"]
            == "backward-from-cache"
        )

        # And: device-free dumping preserves cache metadata and the original snapshot
        dump = _consumer(tmp_path, source, producer, "dump-activations")
        monkeypatch.setattr(
            ordinary_runtime, "create_device_anchor", lambda: pytest.fail("dump allocated")
        )
        dumped = _execute_host_source(
            dump, tmp_path, tmp_path / "consumer-outputs/dump-report.json"
        )
        assert dumped.exit_code == 0
        original = next(item for item in producer["outputs"] if item["name"] == "activation_cache")
        payload = (tmp_path / dumped.outputs[0].path).read_bytes()
        assert payload == (tmp_path / original["path"]).read_bytes()
        metadata = next(
            item
            for item in tensor_records(payload, dumped.outputs[0].sha256)
            if item.name == "activation_cache.configuration"
        )
        assert json.loads(metadata.payload)["workload_configuration"] is not None
        dumped_wire = json.loads((tmp_path / "consumer-outputs/dump-report.json").read_bytes())
        assert dumped_wire["provenance"]["snapshots"] == producer["provenance"]["snapshots"]

    def should_refuse_unsupported_configuration_id_when_backward_from_cache_admits_request(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # Given: a real forward cache whose consumer names an unsupported configuration_id
        _standing(monkeypatch)
        source, producer = _producer(tmp_path, "fp32", mode="jax_grad")
        document = _consumer(tmp_path, source, producer, "backward-from-cache")
        document["configuration"]["execution_configuration"]["configuration_id"] = (
            "unsupported_route_id"
        )
        document["requested_execution"]["configuration_id"] = "unsupported_route_id"
        monkeypatch.setattr(
            ordinary_runtime,
            "create_device_anchor",
            lambda: pytest.fail("unsupported mode allocated"),
        )
        monkeypatch.setattr(
            engine, "forward", lambda *_args, **_kwargs: pytest.fail("unsupported mode replayed")
        )

        # When: backward-from-cache admission inspects the unsupported configuration_id
        result = execute_ordinary_operation(
            json.dumps(document).encode(), tmp_path, tmp_path / "consumer-outputs/refusal.json"
        )

        # Then: the unsupported configuration_id is refused fail-closed before any device allocation
        assert result.exit_code == 2 and not result.outputs
        assert result.error is not None and "jax_grad" in result.error.message

    @pytest.mark.parametrize(
        "tampering",
        ("build", "parameters", "target", "configuration"),
        ids=(
            "build",
            "parameters",
            "target",
            "configuration",
        ),
    )
    def should_refuse_before_upload_when_producer_or_consumer_identity_differs(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, tampering: str
    ) -> None:
        # Given: real native cache bytes and an independently changed producer/consumer join
        _standing(monkeypatch)
        source, producer = _producer(tmp_path, "fp32")
        document = _consumer(tmp_path, source, producer, "backward-from-cache")
        if tampering == "build":
            producer["provenance"]["snapshots"][0]["producer_identity"]["source"]["commit"] = (
                "0" * 40
            )
            (tmp_path / "graph-outputs/forward-report.json").write_bytes(rfc8785.dumps(producer))
            document["inputs"][1] = _report_reference(tmp_path, "graph-outputs/forward-report.json")
        elif tampering == "parameters":
            next(item for item in document["inputs"] if item["name"] == "parameters")["sha256"] = (
                "0" * 64
            )
        elif tampering == "target":
            next(item for item in document["inputs"] if item["name"] == "target")["sha256"] = (
                "0" * 64
            )
        else:
            document["configuration"]["workload_configuration"]["batch_size"] = 3
        monkeypatch.setattr(
            ordinary_runtime, "create_device_anchor", lambda: pytest.fail("invalid cache allocated")
        )

        # When: current cache producer/configuration/content admission is attempted
        result = execute_ordinary_operation(
            json.dumps(document).encode(), tmp_path, tmp_path / "consumer-outputs/refusal.json"
        )

        # Then: no stale cache authority, fallback forward or partial artifacts appear
        assert result.exit_code == (4 if tampering == "target" else 2)
        assert not result.outputs

    def should_refuse_dump_report_when_original_forward_authority_is_missing(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # Given: a lawful exact dump preserving its original forward snapshot
        _standing(monkeypatch)
        source, producer = _producer(tmp_path, "fp32")
        dump = _consumer(tmp_path, source, producer, "dump-activations")
        report_path = tmp_path / "consumer-outputs/dump-report.json"
        dumped = execute_ordinary_operation(json.dumps(dump).encode(), tmp_path, report_path)
        assert dumped.exit_code == 0
        consumer = _consumer(tmp_path, source, producer, "backward-from-cache")
        consumer["inputs"][0] = asdict(dumped.outputs[0])
        consumer["inputs"][1] = _report_reference(tmp_path, "consumer-outputs/dump-report.json")
        monkeypatch.setattr(
            ordinary_runtime, "create_device_anchor", lambda: pytest.fail("dump report allocated")
        )

        # When: a republication report is incorrectly used instead of the original forward report
        result = execute_ordinary_operation(
            json.dumps(consumer).encode(), tmp_path, tmp_path / "consumer-outputs/refusal.json"
        )

        # Then: the original producer remains the only cache authority
        assert result.exit_code == 2 and not result.outputs
