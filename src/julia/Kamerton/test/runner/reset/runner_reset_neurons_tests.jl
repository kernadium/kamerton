# Ordinary reset-neurons on the host route (PROTOCOL-001; OPT-AGE-001 neuron_reset_transaction) and applies
# 3 and 4 of the four-apply golden cells through the chain: train-step apply 1; backward adopting it and
# apply-optimizer apply 2; reset-neurons on apply 2's state with the golden selection; backward adopting the
# reset with its event and apply 3 with the event; backward adopting apply 3 and apply 4 with the event.
# Measured first (logs 225, 228): at the engine level the reset of the golden apply-2 state under the golden
# generator's authorities reproduces the golden reset parameters, state and ledger byte for byte, and
# its event differs only in the engine-derived post generation; through the chain every reset and apply
# ledger is golden, the reset event differs from the golden in exactly the three fields the protocol makes
# the verb's own, and the bf16 stores of applies 3 and 4 are golden. Helpers: runner_training_golden_support.jl;
# the golden reset inputs and reset_differing live in optimizer/optimizer_golden_test_support.jl.


"""The golden reset at the engine level, under the golden generator's authorities (its action identity and configuration)."""
function reset_engine_golden(golden)
    bytes = golden["configuration"]
    configuration = validate_configuration(
        parse_configuration(
            bytes;
            expected_byte_count = length(bytes),
            expected_sha256 = configuration_sha256(bytes),
        ),
    )
    digest = configuration_sha256(bytes)
    inputs = reset_golden_inputs(golden, configuration, digest)
    candidate = Kamerton.reset_state(
        configuration.model_configuration,
        configuration.optimizer_configuration,
        digest,
        Kamerton.OptimizerResetRequest(
            inputs.parameters,
            inputs.state,
            inputs.coordinates,
            inputs.ledger,
            inputs.authorities,
        ),
        Kamerton._InitializationResetMaterialProvider(configuration, inputs.initialization),
    )
    dump = Kamerton.dump_state(
        OptimizerStateBindings(configuration, candidate.parameter_registry),
        candidate.state_and_ledger,
    )
    return (; candidate, dump, before = inputs.state, event = inputs.event, digest)
end

include("runner_reset_golden_continuation_tests.jl")
include("runner_reset_process_tests.jl")
include("runner_reset_admission_tests.jl")
