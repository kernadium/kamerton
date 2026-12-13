"""Given/When/Then call-level proof that executed Triton routes enter no canonical implementation.

The import census shows what is loaded; this module shows what executes. Each scenario runs in a
fresh isolated interpreter that finishes every import first and then records each canonical
function body started (``sys.monitoring`` PY_START on CO_OPTIMIZED code) while one Triton product
route runs. The declared data_type tail may be loaded, but section 3.1 makes dtype conversion
engine-owned, so none of its functions may execute on an Triton route; the one declared designated
call must enter only through its declared designated entry points. Dataclass methods generated
from strings carry no canonical file and fall outside this instrument; explicit ``__post_init__``
validation is inside it. On a host without an executable ROCm device the forward route stops at
device-anchor creation and train-step at producer runtime metadata, so these traces cover the
host-executable prefix there and the complete routes on a ROCm host.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path
from typing import Final, cast

import pytest

from kamerton_triton.configuration import NumericDataType, OptimizerVariant
from tests.architecture.canonical_closure_test_support import (
    CANONICAL,
    CANONICAL_SOURCE_ROOT,
    DESIGNATED_CANONICAL_CLOSURE,
    ENGINE_SOURCE_ROOT,
    REPOSITORY_ROOT,
    canonical_violations,
    fresh_modules,
)
from tests.engine.graph.graph_forward_test_support import admitted_graph_configuration
from tests.runner.capabilities.capability_test_support import capabilities_request
from tests.runner.ordinary.forward.ordinary_forward_test_support import request_document
from tests.runner.ordinary.train.ordinary_train_step_test_support import training_document
from tests.runner.reset.reset_neurons_test_support import reset_document


class WhenADesignatedComparisonIdentityLeafIsImported:
    def should_load_no_producer_when_only_the_moved_identity_symbol_is_requested(self) -> None:
        # Given: the moved identity-only symbol, not its old runner producer module.
        # When: a fresh interpreter imports only that designated leaf.
        loaded = fresh_modules(
            f"from {CANONICAL}.diagnostics.tolerance_comparison_identity "
            "import phase_comparison_id",
            (CANONICAL_SOURCE_ROOT,),
            (CANONICAL,),
        )
        # Then: neither graph math nor any runner producer entered its actual import closure.
        assert f"{CANONICAL}.diagnostics.tolerance_comparison_identity" in loaded
        assert not any(
            module.startswith(
                (f"{CANONICAL}.engine", f"{CANONICAL}.kernels", f"{CANONICAL}.runner")
            )
            for module in loaded
        )


_CALL_TRACE_PROBE: Final = """
import json
import sys

plan = json.loads(sys.argv[1])
sys.path[:0] = plan["roots"]
root = plan["canonical_root"]
if plan["mode"] == "route":
    from kamerton_triton.runner.__main__ import main

    def exercise():
        return main(plan["argv"])
elif plan["mode"] == "structural_route":
    # Test-side setup only (untraced): CPU device doubles replace device selection and programs.
    sys.path.insert(0, plan["project_root"])
    sys.path.insert(0, plan["project_root"] + "/../../../tools/test-harness/tests")
    import pytest
    from tests.runner.reset.reset_neurons_test_support import install_structural_reset_boundary
    from kamerton_triton.runner.__main__ import main

    install_structural_reset_boundary(pytest.MonkeyPatch())

    def exercise():
        return main(plan["argv"])
elif plan["mode"] == "conversion":
    from kamerton_triton.runner.data_type_binding import (
        derive_conversion_request,
        resolve_conversion_binding,
    )
    from kamerton_triton.data_type import ElementDataType, convert_scalar

    def exercise():
        matched = sum(
            convert_scalar(int(source, 16), ElementDataType(dtype)) == int(expected, 16)
            for source, expected, dtype in plan["vectors"]
        )
        routes = [
            resolve_conversion_binding(
                derive_conversion_request(ElementDataType.FP64, ElementDataType(dtype))
            ).value.resolved_route_identity.route_identity.route_id
            for dtype in ("fp32", "bf16")
        ]
        return {"matched": matched, "routes": routes}
elif plan["mode"] == "configuration_rounding_control":
    from kamerton_canonical.configuration.optimizer import _materialize_value, _round_binary32

    def exercise():
        if plan["entry"] == "direct_primitive":
            _round_binary32(0.9, role="unowned_primitive_control")
        elif plan["entry"] == "direct_materializer":
            _materialize_value(
                value=0.9, name="unowned_configuration_control", domain="unit_interval"
            )
        else:
            raise AssertionError("unknown configuration-rounding control")
        return "configuration_primitive_executed"
else:
    import hashlib

    import numpy
    from kamerton_canonical.configuration import (
        parse_configuration,
        plan_parameter_shapes,
        validate_configuration,
    )
    from kamerton_canonical.optimizer.ports import (
        OptimizerRegistryError,
        authenticate_optimizer_parameter_registry,
        optimizer_parameter_specifications,
    )

    payload = bytes.fromhex(plan["configuration_hex"])
    record = validate_configuration(
        parse_configuration(
            payload,
            expected_byte_count=len(payload),
            expected_sha256=hashlib.sha256(payload).hexdigest(),
        )
    )
    parameter_plan = plan_parameter_shapes(record.model_configuration)
    registry = {
        specification.name: numpy.zeros(specification.shape, dtype=numpy.float32)
        for specification in optimizer_parameter_specifications(parameter_plan)
    }

    def exercise():
        try:
            authenticate_optimizer_parameter_registry(
                parameter_plan=parameter_plan, registry=registry, registry_port=None
            )
        except OptimizerRegistryError:
            return "refused_after_snapshot"
        return "admitted"

calls = set()
entries = set()
watched = set(plan.get("watch", ()))
monitoring = sys.monitoring
tool = monitoring.PROFILER_ID
monitoring.use_tool_id(tool, "python_triton-call-closure")


def qualified(code):
    module = code.co_filename[len(root):].removesuffix(".py").replace("/", ".")
    return module.removesuffix(".__init__") + ":" + code.co_qualname


def started(code, offset):
    if not code.co_filename.startswith(root) or not code.co_flags & 1:
        return monitoring.DISABLE
    name = qualified(code)
    calls.add(name)
    if name not in watched:
        return monitoring.DISABLE
    # Walk out through canonical and string-compiled dataclass frames to the Triton boundary; the
    # outermost canonical frame is the designated entry that python_triton itself called.
    frame, entry = sys._getframe(1), None
    while frame is not None and frame.f_code.co_filename.startswith((root, "<")):
        entry = frame if frame.f_code.co_filename.startswith(root) else entry
        frame = frame.f_back
    entries.add(name + ">" + qualified(entry.f_code))
    return None


monitoring.register_callback(tool, monitoring.events.PY_START, started)
monitoring.set_events(tool, monitoring.events.PY_START)
try:
    outcome = exercise()
finally:
    monitoring.set_events(tool, monitoring.events.NO_EVENTS)
    monitoring.free_tool_id(tool)
loaded = sorted(name for name in sys.modules if name.split(".")[0] == "kamerton_canonical")
traced = {"calls": sorted(calls), "entries": sorted(entries)}
print(json.dumps({"outcome": outcome, **traced, "loaded": loaded}))
"""
# Configuration validation, serialization, record construction, and the closed optimizer-state
# compatibility projection may materialize their scalar coefficients through designated
# kamerton_canonical.configuration entry points; direct primitive/helper use remains refused.
_DECLARED_DESIGNATED_CALLS: Final = {
    f"{CANONICAL}.configuration.optimizer:_round_binary32": frozenset(
        {
            f"{CANONICAL}.configuration.codec:serialize_configuration",
            f"{CANONICAL}.configuration.codec:validate_configuration",
            f"{CANONICAL}.configuration.optimizer:OptimizerConfiguration.__post_init__",
            f"{CANONICAL}.configuration.records:ConfigurationRecord.__post_init__",
            f"{CANONICAL}.configuration.optimizer_state_compatibility:"
            "derive_optimizer_state_compatibility",
            f"{CANONICAL}.configuration.optimizer_state_compatibility:"
            "OptimizerStateCompatibility.__post_init__",
            f"{CANONICAL}.optimizer.state_persistence.state_artifact:decode_optimizer_state_artifact",
        }
    )
}

# The existing single-vote RNG arithmetic moves; it does not admit direct FMA or dtype math.
_ARITHMETIC_MODULE: Final = f"{CANONICAL}.data_type.binary32"
_ARITHMETIC_ENTRIES: Final = frozenset(
    {
        _ARITHMETIC_MODULE + ":multiply_binary32_bits",
        _ARITHMETIC_MODULE + ":stable_inverse_square_root_bits",
    }
    | {
        f"{CANONICAL}.random_number_generation.strict_normal_math:CanonicalNormalMath.{method}"
        for method in ("__init__", "log32", "div32", "sqrt32")
    }
    | {
        f"{CANONICAL}.random_number_generation.normal:{method}"
        for method in ("normal_conversion", "explicit_neuron_reset_normal_conversion")
    }
)
_DECLARED_DESIGNATED_CALLS.update(
    {
        _ARITHMETIC_MODULE + ":" + node.name: _ARITHMETIC_ENTRIES
        for node in ast.parse(
            (CANONICAL_SOURCE_ROOT / "kamerton_canonical/data_type/binary32.py").read_text()
        ).body
        if isinstance(node, ast.FunctionDef)
    }
)


def _traced(plan: dict[str, object]) -> dict[str, object]:
    """Run one scenario in a fresh isolated interpreter and return its canonical call trace."""

    roots = [
        ENGINE_SOURCE_ROOT.as_posix(),
        CANONICAL_SOURCE_ROOT.as_posix(),
        (ENGINE_SOURCE_ROOT.parents[1] / "shared/src").as_posix(),
        (REPOSITORY_ROOT / "tools/test-harness/src").as_posix(),
    ]
    argument = json.dumps(
        {**plan, "roots": roots, "canonical_root": f"{CANONICAL_SOURCE_ROOT.as_posix()}/"}
    )
    completed = subprocess.run(
        (sys.executable, "-I", "-B", "-c", _CALL_TRACE_PROBE, argument),
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    return cast(dict[str, object], json.loads(completed.stdout.splitlines()[-1]))


def _called_modules(trace: dict[str, object]) -> frozenset[str]:
    return frozenset(
        call.partition(":")[0]
        for call in cast(list[str], trace["calls"])
        if call != f"{CANONICAL}.data_type:__getattr__"
    )


def _data_type_calls(trace: dict[str, object]) -> tuple[str, ...]:
    prefix = f"{CANONICAL}.data_type"
    return tuple(
        call
        for call in cast(list[str], trace["calls"])
        if call.partition(":")[0] == prefix or call.startswith(f"{prefix}.")
        if call.partition(":")[0] != _ARITHMETIC_MODULE and call != prefix + ":__getattr__"
    )


def _declared(entry: str) -> bool:
    callee, _separator, designated_entry = entry.partition(">")
    return designated_entry in _DECLARED_DESIGNATED_CALLS.get(callee, frozenset())


def _route_request(directory: Path, verb: str, option: object) -> list[str]:
    if verb == "train-step":
        document = training_document(directory, variant=cast(OptimizerVariant, option))
    elif verb == "forward":
        document = request_document(directory, dtype=cast(NumericDataType, option))
    elif verb == "capabilities":
        document = capabilities_request(directory)
    elif verb == "reset-neurons":
        document = reset_document(directory)
    else:
        document = dict(request_document(directory), verb=verb, request_id="call-closure-route")
    request = directory / "request.json"
    request.write_text(json.dumps(document))
    return [verb, "--request", str(request), "--report", str(directory / "outputs/report.json")]


class WhenAnEngineRouteRunsInAFreshTracedInterpreter:
    @pytest.mark.parametrize(
        ("verb", "option"),
        (
            pytest.param("reset-neurons", None, id="reset_neurons"),
            pytest.param("backward", None, id="backward_unimplemented"),
            pytest.param("capabilities", None, id="capabilities"),
            pytest.param("forward", NumericDataType.FP32, id="forward_fp32"),
            pytest.param("forward", NumericDataType.BF16, id="forward_bf16"),
            pytest.param("train-step", OptimizerVariant.ADAMW32, id="train_step_adamw32"),
            pytest.param(
                "train-step", OptimizerVariant.HYBRID_BLOCKWISE_ADAMW8BIT, id="train_step_hybrid_q8"
            ),
        ),
    )
    def should_execute_only_designated_contract_functions_and_no_data_type_function(
        self, tmp_path: Path, verb: str, option: object
    ) -> None:
        # Given: one real request for the Triton process entry, prepared outside the traced child
        argv = _route_request(tmp_path, verb, option)

        # When: the child finishes every import, then traces canonical function starts in main
        trace = _traced(
            {"mode": "route", "argv": argv, "watch": sorted(_DECLARED_DESIGNATED_CALLS)}
        )
        report = json.loads((tmp_path / "outputs/report.json").read_bytes())

        # Then: a contract report was published and only designated contract functions ran; a
        # declared designated call is observed on train-step and only through declared entries
        assert report["exit_code"] == trace["outcome"]
        assert _called_modules(trace) <= DESIGNATED_CANONICAL_CLOSURE
        assert _data_type_calls(trace) == ()
        assert canonical_violations(frozenset(cast(list[str], trace["loaded"]))) == ((), ())
        entries = cast(list[str], trace["entries"])
        assert bool(entries) is (verb in ("train-step", "reset-neurons"))
        assert [entry for entry in entries if not _declared(entry)] == []

    @pytest.mark.parametrize(
        "variant",
        [
            pytest.param(OptimizerVariant.ADAMW32, id="adamw32"),
            pytest.param(OptimizerVariant.HYBRID_BLOCKWISE_ADAMW8BIT, id="hybrid_q8"),
        ],
    )
    def should_execute_only_designated_contract_functions_when_a_complete_reset_runs(
        self, tmp_path: Path, variant: OptimizerVariant
    ) -> None:
        # Given: a complete initial-state reset; only device selection and programs are CPU doubles
        document = reset_document(tmp_path, variant=variant)
        (tmp_path / "request.json").write_text(json.dumps(document))
        argv = [
            "reset-neurons",
            "--request",
            str(tmp_path / "request.json"),
            "--report",
            str(tmp_path / "outputs/report.json"),
        ]

        # When: the traced child runs the live reset route to its five-artifact publication
        trace = _traced(
            {
                "mode": "structural_route",
                "argv": argv,
                "project_root": REPOSITORY_ROOT.joinpath("src/python/triton").as_posix(),
                "watch": sorted(_DECLARED_DESIGNATED_CALLS),
            }
        )
        report = json.loads((tmp_path / "outputs/report.json").read_bytes())
        calls = cast(list[str], trace["calls"])

        # Then: the reset really ran (event encoded, ledger encoded) and every canonical function
        # it executed is a designated contract leaf; declared calls stay on declared entries
        assert (trace["outcome"], report["exit_code"], report["status"]) == (0, 0, "success")
        assert (
            f"{CANONICAL}.optimizer.neuron_reset.neuron_reset_event:encode_neuron_reset_event"
            in calls
        )
        assert (
            f"{CANONICAL}.optimizer.neuron_reset.neuron_reset_ledger:"
            "encode_neuron_reset_generation_ledger" in calls
        )
        assert _called_modules(trace) <= DESIGNATED_CANONICAL_CLOSURE
        assert _data_type_calls(trace) == ()
        entries = cast(list[str], trace["entries"])
        assert [entry for entry in entries if not _declared(entry)] == []


class WhenTheCallTraceInstrumentMeetsAKnownDefectShape:
    @pytest.mark.parametrize(
        ("entry", "function_name"),
        (
            pytest.param("direct_primitive", "_round_binary32", id="direct-primitive"),
            pytest.param("direct_materializer", "_materialize_value", id="direct-materializer"),
        ),
    )
    def should_reject_configuration_rounding_when_an_unowned_primitive_entry_executes(
        self, entry: str, function_name: str
    ) -> None:
        # Given: real adjacent configuration calls, not fabricated callee/entry strings.
        primitive = f"{CANONICAL}.configuration.optimizer:_round_binary32"
        # When: the same fresh-interpreter monitor observes actual execution outside admission.
        trace = _traced(
            {"mode": "configuration_rounding_control", "entry": entry, "watch": [primitive]}
        )
        observed = cast(list[str], trace["entries"])
        # Then: execution is visible but neither direct entry receives compatibility permission.
        assert trace["outcome"] == "configuration_primitive_executed"
        assert primitive in cast(list[str], trace["calls"])
        assert observed == [
            primitive + ">" + f"{CANONICAL}.configuration.optimizer:{function_name}"
        ]
        assert [value for value in observed if not _declared(value)] == observed

    def should_reject_direct_fma_and_foreign_entries_when_arithmetic_moves_owner(self) -> None:
        # Given: the same moved arithmetic helpers, not a new engine numerical designation.
        multiply = _ARITHMETIC_MODULE + ":multiply_binary32_bits"
        fused = _ARITHMETIC_MODULE + ":fused_multiply_add_binary32_bits"
        # When: designated and adjacent forbidden entry/callee pairs are attributed.
        allowed = _declared(multiply + ">" + multiply)
        direct_fma = _declared(fused + ">" + fused)
        foreign_entry = _declared(multiply + ">" + CANONICAL + ".kernels.foreign:run")
        # Then: moving the leaf preserves RNG entries without admitting direct FMA or producers.
        assert allowed
        assert not direct_fma
        assert not foreign_entry

    def should_report_data_type_functions_reached_through_a_loaded_contract_leaf(self) -> None:
        # Given: the hard path; a loaded contract leaf (optimizer.ports) that itself calls the
        # co-located data_type tensor and finite helpers, as a delegating python_triton route would
        configuration = admitted_graph_configuration().serialize()

        # When: that leaf runs under the same traced fresh-interpreter instrument
        trace = _traced({"mode": "control", "configuration_hex": configuration.hex()})

        # Then: the instrument attributes the indirect data_type executions it must reject
        assert trace["outcome"] == "refused_after_snapshot"
        assert f"{CANONICAL}.optimizer.ports:authenticate_optimizer_parameter_registry" in (
            cast(list[str], trace["calls"])
        )
        assert {
            f"{CANONICAL}.data_type.tensor:immutable_float_tensor",
            f"{CANONICAL}.data_type.tensor:require_finite",
        } <= set(_data_type_calls(trace))
