"""Current python_jax initialization fixtures; the retained eight-word KAT is unchanged."""

import hashlib
from collections.abc import Callable

from kamerton_canonical.configuration import (
    CONFIGURATION_CONTRACT_ID,
    ConfigurationRecord,
    ExecutionConfiguration,
    ModelConfiguration,
)
from kamerton_canonical.configuration.initialization_input import (
    decode_initialization_input,
    initialization_input_bytes,
)

from kamerton_jax.data_type import TensorView
from kamerton_jax.engine import ParameterInitializationError, ParameterRegistry, initialize

EXPECTED_NAMES = (
    "input_projection.weight",
    "blocks.00000000.normalization_scale",
    "blocks.00000000.up_projection.weight",
    "blocks.00000000.gate_projection.weight",
    "blocks.00000000.down_projection.weight",
    "final_normalization.normalization_scale",
    "output_projection.weight",
    "output_projection.bias",
)
EXPECTED_BITS = {
    "input_projection.weight": (0xBE9E_2D6B,),
    "blocks.00000000.normalization_scale": (0x3F80_0000,),
    "blocks.00000000.up_projection.weight": (0xBF21_9F10,),
    "blocks.00000000.gate_projection.weight": (0x3F98_6B26,),
    "blocks.00000000.down_projection.weight": (0xBEAB_1EAB,),
    "final_normalization.normalization_scale": (0x3F80_0000,),
    "output_projection.weight": (0x3F7A_C237,),
    "output_projection.bias": (0x0000_0000,),
}
EXPECTED_GENERATION_ID = "b4ce620ba9ffc6f93c9601d17ed6dcadbedd69e9e38953e942edc925b48a5bab"


def capture_initialization_error(action: Callable[[], object]) -> ParameterInitializationError:
    try:
        action()
    except ParameterInitializationError as error:
        return error
    raise AssertionError("expected engine.initialize to refuse")


def initialization_configuration(*, output_bias: bool = True) -> ConfigurationRecord:
    return ConfigurationRecord(
        contract_id=CONFIGURATION_CONTRACT_ID,
        model_configuration=ModelConfiguration(
            input_width=1,
            model_width=1,
            intermediate_width=1,
            block_count=1,
            output_width=1,
            output_bias=output_bias,
            rms_epsilon=1.0e-6,
        ),
        workload_configuration=None,
        optimizer_configuration=None,
        execution_configuration=ExecutionConfiguration(
            engine_id="python_jax",
            backend_id="gpu_jax",
            provider_id="project_owned_jax",
            configuration_id="initialization_test",
            target_id="gpu",
            device_id="hip_gpu0",
            master_dtype="fp32",
            compute_dtype="fp32",
            accumulation_dtype="fp32",
            storage_dtype="fp32",
            materialization_permission="none",
        ),
    )


def initialize_for_test(
    configuration: ConfigurationRecord, anchor: TensorView, *, parameter_seed: int = 0
) -> ParameterRegistry:
    payload = initialization_input_bytes(parameter_seed)
    seed = decode_initialization_input(
        payload,
        expected_byte_count=len(payload),
        expected_sha256=hashlib.sha256(payload).hexdigest(),
    )
    return initialize(configuration, anchor, initialization_input=seed)
