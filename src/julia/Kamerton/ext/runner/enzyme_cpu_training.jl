Kamerton._runner_host_train_step_products(
    request::RunnerRequest,
    configuration::ConfigurationRecord,
    artifacts::Dict,
    admitted,
    provenance,
) = Kamerton._cpu_train_step_products(
    request,
    configuration,
    artifacts,
    admitted,
    provenance,
)

"""Run the registered CPU reverse operation with Enzyme when its extension is loaded."""
Kamerton._runner_backward_numerics(
    ::Kamerton._RunnerForwardExecutor,
    ::RunnerRequest,
    configuration::ConfigurationRecord,
    sources,
) = Kamerton._cpu_backward_products(configuration, sources)

"""Prepare resident CPU training when the Enzyme extension is loaded."""
Kamerton._runner_prepare_training_session(
    ::Kamerton._RunnerForwardExecutor,
    request::RunnerRequest,
    configuration::ConfigurationRecord,
    sources,
) = Kamerton._cpu_prepare_training_session(request, configuration, sources)

"""Execute the ordinary training request through the same CPU training owner."""
Kamerton._runner_train_execution_steps(
    ::Kamerton._RunnerForwardExecutor,
    request::RunnerRequest,
    configuration::ConfigurationRecord,
    artifacts,
    admitted,
    ordinals,
) = Kamerton._cpu_run_training_steps(request, configuration, artifacts, admitted, ordinals)
