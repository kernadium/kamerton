"""Static canonical-import firewall and host persistence parity tests for python_jax."""

from __future__ import annotations

import ast
import json
import struct
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final, cast

import pytest
from kamerton_canonical.configuration import (
    CONFIGURATION_CONTRACT_ID,
    ConfigurationRecord,
    ExecutionConfiguration,
    ModelConfiguration,
    OptimizerConfiguration,
    OptimizerVariantPayload,
    plan_parameter_shapes,
)
from kamerton_canonical.optimizer.state_persistence.state_records import optimizer_state_layout
from kamerton_canonical.optimizer.state_persistence.state_resource_budget import (
    optimizer_state_resource_budget as canonical_state_resource_budget,
)
from kamerton_canonical.tensorpack import TensorDType, TensorRecord

from kamerton_jax.configuration import OptimizerVariant
from kamerton_jax.optimizer.errors import OptimizerStateError, OptimizerStateErrorCode
from kamerton_jax.optimizer.inventory import build_state_inventory
from kamerton_jax.optimizer.persistence_codec import (
    optimizer_state_resource_budget,
    validate_state_records,
)

_REPOSITORY_ROOT: Final = Path(__file__).resolve().parents[5]
_JAX_PRODUCTION_ROOT: Final = _REPOSITORY_ROOT / "src/python/jax/src/kamerton_jax"
_LAYOUT_PATH: Final = _REPOSITORY_ROOT / "spec/python-package-layout.json"

_DYNAMIC_IMPORT_CALLS: Final[frozenset[str]] = frozenset(
    {"__import__", "builtins.__import__", "import_module", "importlib.import_module"}
)


@dataclass(frozen=True, slots=True)
class _CanonicalDesignation:
    allowed_modules: frozenset[str]
    allowed_symbols: Mapping[str, frozenset[str]]
    import_owners: Mapping[tuple[str, str], frozenset[str]]


def _load_jax_canonical_designation() -> _CanonicalDesignation:
    document = cast(Mapping[str, object], json.loads(_LAYOUT_PATH.read_text(encoding="utf-8")))
    designation = cast(Mapping[str, object], document["shared_python_designation"])
    extensions = cast(list[Mapping[str, object]], designation["consumer_extensions"])
    extension = next(row for row in extensions if row.get("engine_id") == "python_jax")
    allowed_modules = frozenset(cast(list[str], extension["designated_modules"]))
    allowed_symbols = {
        cast(str, row["module"]): frozenset(cast(list[str], row["symbols"]))
        for row in cast(list[Mapping[str, object]], extension["designated_symbols"])
    }
    import_owners: dict[tuple[str, str], frozenset[str]] = {}
    for row in cast(list[Mapping[str, object]], extension["import_owners"]):
        module = cast(str, row["module"])
        paths = frozenset(cast(list[str], row["consumer_paths"]))
        symbols = (
            (cast(str, row["symbol"]),)
            if "symbol" in row
            else tuple(sorted(allowed_symbols.get(module, frozenset())))
        )
        for symbol in symbols:
            key = (module, symbol)
            import_owners[key] = import_owners.get(key, frozenset()) | paths
    return _CanonicalDesignation(
        allowed_modules=allowed_modules,
        allowed_symbols=allowed_symbols,
        import_owners=import_owners,
    )


def _dotted_name(expression: ast.expr) -> str | None:
    parts: list[str] = []
    current: ast.expr = expression
    while isinstance(current, ast.Attribute):
        parts.append(current.attr)
        current = current.value
    if not isinstance(current, ast.Name):
        return None
    parts.append(current.id)
    return ".".join(reversed(parts))


def _is_canonical_module(module_name: str) -> bool:
    return module_name == "kamerton_canonical" or module_name.startswith("kamerton_canonical.")


def _canonical_imports_in_call(
    syntax_node: ast.Call,
) -> tuple[tuple[int, str, tuple[str, ...]], ...]:
    callee = _dotted_name(syntax_node.func)
    if callee not in _DYNAMIC_IMPORT_CALLS or not syntax_node.args:
        return ()
    first_arg = syntax_node.args[0]
    if isinstance(first_arg, ast.Constant) and isinstance(first_arg.value, str):
        if _is_canonical_module(first_arg.value):
            return ((syntax_node.lineno, first_arg.value, ()),)
        return ()
    return ((syntax_node.lineno, "<dynamic-import>", ()),)


def _canonical_imports_in_node(
    syntax_node: ast.AST,
) -> tuple[tuple[int, str, tuple[str, ...]], ...]:
    if isinstance(syntax_node, ast.Import):
        return tuple(
            (syntax_node.lineno, alias.name, ())
            for alias in syntax_node.names
            if _is_canonical_module(alias.name)
        )
    if isinstance(syntax_node, ast.ImportFrom):
        module_name = syntax_node.module or ""
        if _is_canonical_module(module_name):
            names = tuple(alias.name for alias in syntax_node.names)
            return ((syntax_node.lineno, module_name, names),)
        return ()
    if isinstance(syntax_node, ast.Call):
        return _canonical_imports_in_call(syntax_node)
    return ()


def _canonical_imports_in_file(source_path: Path) -> tuple[tuple[int, str, tuple[str, ...]], ...]:
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    discovered: list[tuple[int, str, tuple[str, ...]]] = []
    for syntax_node in ast.walk(tree):
        discovered.extend(_canonical_imports_in_node(syntax_node))
    return tuple(sorted(discovered))


def _check_canonical_import(
    relative_path: str,
    line_number: int,
    module_name: str,
    imported_symbols: tuple[str, ...],
    designation: _CanonicalDesignation,
) -> str | None:
    if module_name == "<dynamic-import>":
        return f"{relative_path}:{line_number}: non-literal dynamic import is forbidden"
    if module_name not in designation.allowed_modules:
        return f"{relative_path}:{line_number}: undesignated canonical module {module_name}"
    if not imported_symbols:
        return f"{relative_path}:{line_number}: bare canonical module import {module_name}"
    allowed = designation.allowed_symbols.get(module_name, frozenset())
    for symbol in imported_symbols:
        if symbol not in allowed:
            return (
                f"{relative_path}:{line_number}: undesignated canonical symbol "
                f"{module_name}.{symbol}"
            )
        owners = designation.import_owners.get((module_name, symbol))
        if owners is not None and not any(
            relative_path == owner or relative_path.startswith(f"{owner}/") for owner in owners
        ):
            return (
                f"{relative_path}:{line_number}: canonical symbol {module_name}.{symbol} "
                "is outside its designated consumer paths"
            )
    return None


def _scan_canonical_import_violations(
    source_paths: Iterable[Path],
    relative_root: Path,
) -> tuple[str, ...]:
    designation = _load_jax_canonical_designation()
    violations: list[str] = []
    for source_path in sorted(source_paths):
        relative_path = source_path.relative_to(relative_root).as_posix()
        for line_number, module_name, imported_symbols in _canonical_imports_in_file(source_path):
            finding = _check_canonical_import(
                relative_path, line_number, module_name, imported_symbols, designation
            )
            if finding is not None:
                violations.append(finding)
    return tuple(violations)


def _optimizer_configuration(variant: OptimizerVariant) -> ConfigurationRecord:
    width = 64 if variant is OptimizerVariant.HYBRID_BLOCKWISE_ADAMW8BIT else 4
    return ConfigurationRecord(
        contract_id=CONFIGURATION_CONTRACT_ID,
        model_configuration=ModelConfiguration(
            input_width=width,
            model_width=width,
            intermediate_width=width,
            block_count=1,
            output_width=2,
            output_bias=True,
            rms_epsilon=1.0e-6,
        ),
        execution_configuration=ExecutionConfiguration(
            engine_id="python_jax",
            backend_id="gpu_jax",
            provider_id="project_owned_jax",
            configuration_id="canonical_import_firewall_test",
            target_id="gpu",
            device_id="hip_gpu0",
            master_dtype="fp32",
            compute_dtype="fp32",
            accumulation_dtype="fp32",
            storage_dtype="fp32",
            materialization_permission="none",
        ),
        optimizer_configuration=OptimizerConfiguration(
            optimizer_variant=variant.wire_value,
            learning_rate=1e-3,
            beta_one=0.9,
            beta_two=0.999,
            optimizer_epsilon=1e-8,
            weight_decay=0.01,
            variant_payload=OptimizerVariantPayload(),
        ),
        workload_configuration=None,
    )


def _element_count(shape: tuple[int, ...]) -> int:
    total = 1
    for dimension in shape:
        total *= dimension
    return total


def _valid_state_records(
    configuration: ConfigurationRecord,
) -> tuple[TensorRecord, ...]:
    optimizer = configuration.optimizer_configuration
    assert optimizer is not None
    plan = plan_parameter_shapes(configuration.model_configuration)
    layout = optimizer_state_layout(plan, optimizer.optimizer_variant)
    records: list[TensorRecord] = []
    for name, (dtype, shape) in layout.items():
        if dtype is TensorDType.UINT64:
            payload = struct.pack("<Q", 3)
        elif dtype is TensorDType.UINT8:
            zero_code = 127 if ".first_moment.moment_code" in name else 0
            payload = bytes((zero_code,)) * _element_count(shape)
        else:
            word = 0x3F80_0000 if name.endswith("_beta_product") else 0
            payload = struct.pack("<I", word) * _element_count(shape)
        records.append(TensorRecord(name=name, dtype=dtype, shape=shape, payload=payload))
    records.sort(key=lambda record: record.name.encode("utf-8"))
    return tuple(records)


class WhenPythonJaxProductionCodeImportsCanonicalModules:
    def should_import_only_designated_format_and_selftest_checking_symbols(self) -> None:
        # Given: every production source file under kamerton_jax
        production_files = tuple(
            source_path
            for source_path in _JAX_PRODUCTION_ROOT.rglob("*.py")
            if "__pycache__" not in source_path.parts
        )

        # When: the static canonical-import firewall scans the complete production tree
        violations = _scan_canonical_import_violations(production_files, _REPOSITORY_ROOT)

        # Then: no ordinary module imports forbidden reference modules or unlisted symbols
        assert production_files
        assert violations == ()

    @pytest.mark.parametrize(
        ("relative_file", "source_text", "expected_fragment"),
        (
            pytest.param(
                "src/python/jax/src/kamerton_jax/engine/planted.py",
                "from kamerton_canonical.data_type import FloatTensor\n",
                "kamerton_canonical.data_type",
                id="canonical-data-type",
            ),
            pytest.param(
                "src/python/jax/src/kamerton_jax/optimizer/planted.py",
                "from kamerton_canonical.optimizer.state_persistence.state_codec import "
                "OptimizerStateArtifactPayloads\n",
                "state_codec",
                id="canonical-state-codec",
            ),
            pytest.param(
                "src/python/jax/src/kamerton_jax/optimizer/planted.py",
                "from kamerton_canonical.optimizer.state_persistence.state_resource_budget "
                "import optimizer_state_resource_budget\n",
                "state_resource_budget",
                id="canonical-state-resource-budget",
            ),
            pytest.param(
                "src/python/jax/src/kamerton_jax/optimizer/planted.py",
                "from kamerton_canonical.optimizer.state_persistence.state_records import "
                "optimizer_state_tensors_from_records\n",
                "state_records",
                id="ordinary-state-records",
            ),
            pytest.param(
                "src/python/jax/src/kamerton_jax/optimizer/planted.py",
                "from kamerton_canonical.optimizer.state_persistence.state_records import "
                "optimizer_state_from_records\n",
                "outside its designated consumer paths",
                id="selftest-symbol-outside-owner",
            ),
            pytest.param(
                "src/python/jax/src/kamerton_jax/engine/planted.py",
                "from kamerton_canonical.engine.inference import forward\n",
                "kamerton_canonical.engine",
                id="canonical-engine-producer",
            ),
            pytest.param(
                "src/python/jax/src/kamerton_jax/optimizer/planted.py",
                "import importlib\n"
                "importlib.import_module('kamerton_canonical.optimizer.update.core')\n",
                "kamerton_canonical.optimizer.update",
                id="dynamic-canonical-update",
            ),
        ),
    )
    def should_reject_planted_forbidden_canonical_imports(
        self,
        tmp_path: Path,
        relative_file: str,
        source_text: str,
        expected_fragment: str,
    ) -> None:
        # Given: a temporary source tree containing one planted forbidden canonical import
        planted_path = tmp_path / relative_file
        planted_path.parent.mkdir(parents=True, exist_ok=True)
        planted_path.write_text(source_text, encoding="utf-8")

        # When: the same static canonical-import scanner inspects that planted file
        violations = _scan_canonical_import_violations((planted_path,), tmp_path)

        # Then: the scanner reports the exact file and forbidden target
        assert len(violations) == 1
        assert relative_file in violations[0]
        assert expected_fragment in violations[0]

    @pytest.mark.parametrize(
        "variant",
        (
            pytest.param(OptimizerVariant.ADAMW32, id="adamw32"),
            pytest.param(OptimizerVariant.HYBRID_BLOCKWISE_ADAMW8BIT, id="q8"),
        ),
    )
    def should_match_canonical_budget_and_validate_persisted_state_locally(
        self,
        variant: OptimizerVariant,
    ) -> None:
        # Given: one authenticated optimizer configuration and its local inventory
        configuration = _optimizer_configuration(variant)
        plan = plan_parameter_shapes(configuration.model_configuration)
        inventory = build_state_inventory(
            configuration.model_configuration, plan, variant.wire_value
        )
        valid_records = _valid_state_records(configuration)

        # When: JAX derives its own TensorPack budget and validates persisted records
        local_budget = optimizer_state_resource_budget(inventory)
        expected_budget = canonical_state_resource_budget(plan, variant.wire_value)
        validate_state_records(configuration, valid_records)

        # Then: the local budget matches canonical bytes and valid records pass
        assert local_budget == expected_budget

    @pytest.mark.parametrize(
        ("record_suffix", "replacement_prefix", "expected_message_fragment"),
        (
            pytest.param(
                ".first_moment.moment_code",
                b"\x7e",
                ".first_moment.moment_code zero-scale block must use its canonical zero code",
                id="first-moment-bad-zero-code",
            ),
            pytest.param(
                ".first_moment.moment_scale",
                struct.pack("<I", 0x3F80_0000),
                ".first_moment.moment_code nonzero block must contain its endpoint code",
                id="first-moment-missing-endpoint",
            ),
            pytest.param(
                ".second_moment.moment_code",
                b"\x01",
                ".second_moment.moment_code zero-scale block must use its canonical zero code",
                id="second-moment-bad-zero-code",
            ),
            pytest.param(
                ".second_moment.moment_scale",
                struct.pack("<I", 0x3F80_0000),
                ".second_moment.moment_code nonzero block must contain its endpoint code",
                id="second-moment-missing-endpoint",
            ),
            pytest.param(
                ".second_moment.moment_scale",
                struct.pack("<I", 0x8000_0000),
                ".second_moment.moment_scale must use nonnegative positive-signed scales",
                id="second-moment-negative-zero-scale",
            ),
        ),
    )
    def should_refuse_invalid_q8_zero_scale_and_missing_endpoint_blocks(
        self,
        record_suffix: str,
        replacement_prefix: bytes,
        expected_message_fragment: str,
    ) -> None:
        # Given: valid q8 persisted state records with one corrupted signed or unsigned q8 block
        configuration = _optimizer_configuration(OptimizerVariant.HYBRID_BLOCKWISE_ADAMW8BIT)
        valid_records = _valid_state_records(configuration)
        target_index = next(
            index
            for index, record in enumerate(valid_records)
            if record.name.endswith(record_suffix)
        )
        corrupted = list(valid_records)
        target_record = valid_records[target_index]
        corrupted[target_index] = replace(
            target_record,
            payload=replacement_prefix + target_record.payload[len(replacement_prefix) :],
        )

        # When: JAX persisted-state validation inspects the corrupted q8 record set
        with pytest.raises(OptimizerStateError) as refused:
            validate_state_records(configuration, tuple(corrupted))

        # Then: the OPT-STATE-001 invariant refuses with INVALID_ARTIFACT and the exact message
        assert refused.value.code is OptimizerStateErrorCode.INVALID_ARTIFACT
        assert expected_message_fragment in str(refused.value)
