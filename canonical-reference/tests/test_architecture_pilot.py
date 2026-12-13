"""Behavioral proof for the configuration and optimizer-port architecture pilot."""

import inspect
from pathlib import Path

import numpy as np
import pytest

import kamerton_canonical.configuration as configuration_module
import kamerton_canonical.engine as engine_module
import kamerton_canonical.kernels as kernel_module
from kamerton_canonical import optimizer as optimizer_module
from kamerton_canonical.configuration import (
    ConfigurationError as FacadeConfigurationError,
)
from kamerton_canonical.configuration import (
    ModelConfiguration,
    ModelConfigurationError,
    OptimizerConfiguration,
    OptimizerConfigurationError,
    OptimizerVariantPayload,
    WorkloadConfiguration,
    WorkloadConfigurationError,
    plan_parameter_shapes,
)
from kamerton_canonical.configuration.errors import (
    ConfigurationError as OwnedConfigurationError,
)
from kamerton_canonical.data_type import (
    DataTypeError,
    require_numeric_mode,
)
from kamerton_canonical.engine.registry import ParameterSpec as OwnedParameterSpec
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.neuron_reset import neuron_reset as optimizer_neuron_reset_module
from kamerton_canonical.optimizer.ports import (
    OptimizerError,
    OptimizerRegistryError,
    authenticate_optimizer_parameter_registry,
)
from kamerton_canonical.optimizer.state_persistence import storage as optimizer_storage
from kamerton_canonical.optimizer.state_persistence.codec import encode_first_moment
from kamerton_canonical.optimizer.update import core as optimizer_core
from kamerton_canonical.runner.optimizer_composition.optimizer_registry_adapter import (
    canonical_optimizer_parameter_registry_port,
)
from tests.dependency_inspection import (
    DependencyInspection,
    depends_on,
    inspect_module_dependencies,
    module_name_for_path,
    package_concerns,
)

_PACKAGE_NAME = "kamerton_canonical"
_PACKAGE_ROOT = Path(__file__).parents[1] / "src" / _PACKAGE_NAME


def _graph_configuration() -> ModelConfiguration:
    return ModelConfiguration(
        input_width=2,
        model_width=2,
        intermediate_width=2,
        block_count=1,
        output_width=1,
        rms_epsilon=1.0e-6,
        output_bias=True,
    )


def _optimizer_configuration() -> OptimizerConfiguration:
    return OptimizerConfiguration(
        optimizer_variant="adamw32",
        learning_rate=0.01,
        beta_one=0.9,
        beta_two=0.999,
        optimizer_epsilon=1.0e-8,
        weight_decay=0.1,
        variant_payload=OptimizerVariantPayload(),
    )


def _inspect(module_path: Path) -> DependencyInspection:
    return inspect_module_dependencies(
        module_path,
        module_name_for_path(
            module_path,
            package_root=_PACKAGE_ROOT,
            package_name=_PACKAGE_NAME,
        ),
    )


class WhenConfigurationOwnershipIsInspected:
    def should_export_configuration_values_only_from_their_owner(self) -> None:
        # Given: concern-owned types and the reviewed public surfaces
        owned_error = OwnedConfigurationError
        owned_optimizer_configuration = OptimizerConfiguration

        # When: their concrete owner and compatibility identities are observed
        observed = (
            owned_error.__module__,
            owned_optimizer_configuration.__module__,
            CanonicalReferenceError is owned_error,
            FacadeConfigurationError is owned_error,
            OwnedConfigurationError is owned_error,
            not hasattr(optimizer_module, "OptimizerConfiguration"),
        )

        # Then: the facade export identifies the owner without ruled-out alias modules
        assert observed == (
            "kamerton_canonical.configuration.errors",
            "kamerton_canonical.configuration.optimizer",
            False,
            True,
            True,
            True,
        )
        assert not (_PACKAGE_ROOT / "configuration_records.py").exists()
        assert not hasattr(configuration_module, "GraphConfiguration")

    def should_raise_concern_owned_subtypes_when_configuration_or_registry_values_fail(
        self,
    ) -> None:
        # Given: invalid graph, optimizer configuration, data-type, registry, and codec values
        graph_configuration = _graph_configuration()

        # When: each owning concern validates its input
        # Then: each raises its own subtype while retaining the compatibility base
        with pytest.raises(ModelConfigurationError, match="input_width"):
            ModelConfiguration(
                input_width=0,
                model_width=2,
                intermediate_width=2,
                block_count=1,
                output_width=1,
                rms_epsilon=1.0e-6,
                output_bias=True,
            )
        with pytest.raises(WorkloadConfigurationError, match="batch_size"):
            WorkloadConfiguration(batch_size=0, loss_identity=None)
        with pytest.raises(OptimizerConfigurationError, match="greater than positive zero"):
            OptimizerConfiguration(
                optimizer_variant="adamw32",
                learning_rate=0.0,
                beta_one=0.9,
                beta_two=0.999,
                optimizer_epsilon=1.0e-8,
                weight_decay=0.1,
                variant_payload=OptimizerVariantPayload(),
            )
        with pytest.raises(OptimizerRegistryError, match="names or order"):
            authenticate_optimizer_parameter_registry(
                parameter_plan=plan_parameter_shapes(graph_configuration),
                registry={},
                registry_port=canonical_optimizer_parameter_registry_port(),
            )
        with pytest.raises(DataTypeError, match="exactly fp32 or bf16"):
            require_numeric_mode("float32")
        with pytest.raises(OptimizerError, match="finite"):
            encode_first_moment(np.asarray([np.nan], dtype=np.float32))
        assert issubclass(ModelConfigurationError, OwnedConfigurationError)
        assert issubclass(WorkloadConfigurationError, OwnedConfigurationError)
        assert issubclass(OptimizerConfigurationError, OwnedConfigurationError)
        assert issubclass(DataTypeError, CanonicalReferenceError)
        assert issubclass(OptimizerError, CanonicalReferenceError)
        assert issubclass(OptimizerRegistryError, OptimizerError)


class WhenEngineOwnershipIsInspected:
    def should_export_implemented_values_only_from_the_engine_facade(self) -> None:
        # Given: the implemented engine facade and the owning registry module
        expected_names = (
            "ActivationRecord",
            "BackwardRequest",
            "BackwardResult",
            "BlockActivationRecord",
            "CachedForwardRequest",
            "ForwardEvaluation",
            "ForwardEvaluationRequest",
            "ForwardNumericRequest",
            "ForwardResult",
            "GradientRegistry",
            "NeuronResetSliceAddress",
            "NeuronResetWeightSlices",
            "ParameterKind",
            "ParameterRole",
            "ParameterSpec",
            "backward",
            "block_prefix",
            "evaluate_forward",
            "forward",
            "initialize_parameters",
            "materialize_neuron_reset_weights",
            "parameter_fingerprint",
            "parameter_specs",
            "random_matrix_ordinal",
            "validate_parameters",
        )

        # When: the concrete owner and facade surface are observed
        observed = (
            OwnedParameterSpec.__module__,
            OwnedParameterSpec is engine_module.ParameterSpec,
            tuple(engine_module.__all__),
        )

        # Then: graph execution and registry identity have one owned facade
        assert observed == (
            "kamerton_canonical.engine.registry",
            True,
            expected_names,
        )
        assert not hasattr(engine_module, "canonical_optimizer_parameter_registry_port")
        assert not (_PACKAGE_ROOT / "registry.py").exists()
        assert not (_PACKAGE_ROOT / "optimizer_registry_adapter.py").exists()
        assert not (_PACKAGE_ROOT / "engine" / "optimizer_registry_adapter.py").exists()

    def should_keep_graph_execution_modules_out_of_the_package_root(self) -> None:
        # Given: graph execution belongs to the engine package.
        production_modules = tuple(_PACKAGE_ROOT.rglob("*.py"))
        root_module_names = (
            f"{_PACKAGE_NAME}.activation_cache",
            f"{_PACKAGE_NAME}.inference",
            f"{_PACKAGE_NAME}.training",
        )

        # When: the package root and production imports are inspected.
        root_paths = tuple(
            _PACKAGE_ROOT / f"{module_name.rsplit('.', maxsplit=1)[1]}.py"
            for module_name in root_module_names
        )

        # Then: the root neither exposes these modules nor serves as their import path.
        assert all(not path.exists() for path in root_paths)
        assert all(
            not depends_on(_inspect(module), root_module_name)
            for module in production_modules
            for root_module_name in root_module_names
        )


class WhenKernelDependenciesAreInspected:
    def should_expose_only_the_implemented_kernel_surface(self) -> None:
        # Given: the kernels facade and the exact implemented operator surface
        expected_names = (
            "DenseBackwardResult",
            "RmsCache",
            "SwiGLUBackwardResult",
            "dense_backward",
            "dense_forward",
            "loss_value",
            "matrix_multiplication",
            "rms_norm",
            "rms_norm_backward",
            "swiglu_backward",
            "swiglu_forward",
        )

        # When: the explicit facade export list is observed
        exported_names = tuple(kernel_module.__all__)

        # Then: no missing protected operation or private helper is invented as public
        assert exported_names == expected_names

    def should_depend_only_on_the_lower_registered_concerns(self) -> None:
        # Given: every production unit in the extracted kernel package
        kernel_root = _PACKAGE_ROOT / "kernels"
        kernel_modules = tuple(sorted(kernel_root.glob("*.py")))
        production_modules = tuple(_PACKAGE_ROOT.rglob("*.py"))
        removed_modules = (
            f"{_PACKAGE_NAME}.graph_elementary",
            f"{_PACKAGE_NAME}.graph_losses",
            f"{_PACKAGE_NAME}.numeric_trace",
            f"{_PACKAGE_NAME}.operators",
        )

        # When: every kernel module dependency and package boundary is inspected
        kernel_dependencies = tuple(_inspect(module) for module in kernel_modules)

        # Then: the facade is closed over its admitted lower concerns with no stale aliases
        assert kernel_modules
        assert all(
            package_concerns(value) <= {"configuration", "data_type", "errors", "kernels"}
            and not value.nonliteral_dynamic_import_lines
            and not value.forbidden_primitive_lines
            for value in kernel_dependencies
        )
        assert all(
            not (_PACKAGE_ROOT / f"{name}.py").exists()
            for name in (
                "graph_elementary",
                "graph_losses",
                "numeric_trace",
                "operators",
            )
        )
        assert all(
            not depends_on(_inspect(module), removed_module)
            for module in production_modules
            for removed_module in removed_modules
        )


class WhenDataTypeDependenciesAreInspected:
    def should_admit_only_the_registered_tensor_shape_dependency(self) -> None:
        # Given: the owned packages, shared TensorShape value, and inert error boundary
        data_type_root = _PACKAGE_ROOT / "data_type"
        data_type_modules = tuple(sorted(data_type_root.glob("*.py")))
        configuration_modules = tuple(sorted((_PACKAGE_ROOT / "configuration").glob("*.py")))

        # When: every syntactic import form is resolved to its semantic target
        data_type_inspections = {module.name: _inspect(module) for module in data_type_modules}
        configuration_inspections = tuple(_inspect(module) for module in configuration_modules)
        production_modules = tuple(_PACKAGE_ROOT.rglob("*.py"))

        # Then: only the two TensorView units directly consume configuration-owned TensorShape
        assert all(
            package_concerns(value) <= {"configuration", "data_type", "errors"}
            and not value.nonliteral_dynamic_import_lines
            for value in data_type_inspections.values()
        )
        assert {
            name
            for name, value in data_type_inspections.items()
            if "configuration" in package_concerns(value)
        } == {"numpy_tensor_view.py", "tensor_view.py"}
        assert all(
            package_concerns(value) <= {"configuration", "errors"}
            and "data_type" not in package_concerns(value)
            and not value.nonliteral_dynamic_import_lines
            for value in configuration_inspections
        )
        # And: removed aliases have no hidden consumers
        assert package_concerns(_inspect(_PACKAGE_ROOT / "errors.py")) == frozenset()
        assert not (_PACKAGE_ROOT / "dtypes.py").exists()
        assert not (_PACKAGE_ROOT / "bf16_codec.py").exists()
        assert all(
            not depends_on(_inspect(module), f"{_PACKAGE_NAME}.dtypes")
            and not depends_on(_inspect(module), f"{_PACKAGE_NAME}.bf16_codec")
            for module in production_modules
        )


class WhenOptimizerDependenciesAreInspected:
    def should_isolate_provider_knowledge_inside_the_typed_adapter(self) -> None:
        # Given: every production unit owned by or extracted solely for the optimizer concern
        optimizer_root = _PACKAGE_ROOT / "optimizer"
        protected_paths = tuple(sorted(optimizer_root.rglob("*.py")))

        # When: imports, package attributes, and runtime-import primitives are resolved
        protected = {
            path.relative_to(optimizer_root).as_posix(): _inspect(path) for path in protected_paths
        }
        adapter = _inspect(
            _PACKAGE_ROOT / "runner" / "optimizer_composition" / "optimizer_registry_adapter.py"
        )
        composition = _inspect(
            _PACKAGE_ROOT / "runner" / "optimizer_composition" / "optimizer_composition.py"
        )
        reset_composition = _inspect(
            _PACKAGE_ROOT / "runner" / "optimizer_composition" / "optimizer_reset_material.py"
        )
        records = _inspect(_PACKAGE_ROOT / "configuration" / "records.py")

        # Then: provider knowledge is confined to runner-owned composition boundaries
        assert all(
            not depends_on(value, f"{_PACKAGE_NAME}.engine")
            and not depends_on(value, f"{_PACKAGE_NAME}.neuron_reset_event_replay")
            and not depends_on(value, f"{_PACKAGE_NAME}.initialization")
            and not value.nonliteral_dynamic_import_lines
            and not value.forbidden_primitive_lines
            and not depends_on(value, "importlib")
            and not depends_on(value, "builtins")
            and not depends_on(value, "sys")
            and _PACKAGE_NAME not in value.modules
            for value in protected.values()
        )
        assert {
            "engine",
            "optimizer",
        } <= package_concerns(adapter)
        assert all(
            depends_on(composition, dependency)
            for dependency in (
                f"{_PACKAGE_NAME}.optimizer",
                f"{_PACKAGE_NAME}.runner.optimizer_composition.neuron_reset_event_replay",
                f"{_PACKAGE_NAME}.runner.optimizer_composition.optimizer_registry_adapter",
                f"{_PACKAGE_NAME}.runner.optimizer_composition.optimizer_reset_material",
            )
        )
        assert {
            "configuration",
            "engine",
            "optimizer",
        } <= package_concerns(reset_composition)
        assert "optimizer" not in package_concerns(records)

    def should_require_validated_parameter_plans_on_every_storage_api(self) -> None:
        # Given: the three provider-neutral optimizer storage operations
        operations = (
            optimizer_storage.validate_and_decode_payload,
            optimizer_storage.store_payload,
            optimizer_storage.create_fresh_payload,
        )

        # When: their runtime signatures are inspected
        parameters = tuple(inspect.signature(operation).parameters for operation in operations)

        # Then: storage consumes the configuration-owned plan, not a provider facade
        assert all("parameter_plan" in value for value in parameters)
        assert all(
            value["parameter_plan"].default is inspect.Parameter.empty for value in parameters
        )
        assert all("registry_port" not in value for value in parameters)

    def should_require_explicit_ports_on_every_optimizer_transaction_api(self) -> None:
        # Given: all provider-neutral optimizer state and neuron reset transactions
        registry_operations = (
            optimizer_core.validate_optimizer_state,
            optimizer_core.create_state,
            optimizer_core.apply_step,
        )

        # When: their runtime signatures are inspected
        registry_parameters = tuple(
            inspect.signature(operation).parameters for operation in registry_operations
        )
        neuron_reset_parameters = inspect.signature(
            optimizer_neuron_reset_module.reset_neurons
        ).parameters

        # Then: neither registry nor reset-material composition can be hidden in the core
        assert all("parameter_registry_port" in value for value in registry_parameters)
        assert all(
            value["parameter_registry_port"].default is inspect.Parameter.empty
            for value in registry_parameters
        )
        assert "parameter_registry_port" not in neuron_reset_parameters
        assert "reset_material_provider" not in neuron_reset_parameters
        assert neuron_reset_parameters["ports"].default is inspect.Parameter.empty
        assert tuple(
            optimizer_neuron_reset_module.OptimizerNeuronResetPorts.__dataclass_fields__
        ) == ("parameter_registry_port", "reset_material_provider")
