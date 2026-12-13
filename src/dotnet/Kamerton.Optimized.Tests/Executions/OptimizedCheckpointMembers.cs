using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.Optimized.Engine.State;
using Kamerton.Optimized.Optimizer.State;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.Optimized.Runner.Optimizer;
using Kamerton.RunnerSupport;
using Kamerton.TensorPack;

namespace Kamerton.Optimized.Tests.Executions;

/// <summary>
/// Builds checkpoints from chosen members, so the failure tests can pair members that do not belong together.
/// </summary>
internal static class OptimizedCheckpointMembers
{
    /// <summary>
    /// Dumps explicit state members as a checkpoint; a wrong generation forges the parameter identity.
    /// </summary>
    internal static OptimizedExecutionCheckpoint Dump(
        ConfigurationRecord configuration,
        OptimizedParameterRegistry parameters,
        OptimizerState state,
        NeuronResetGenerationLedger ledger,
        InitializationRecord initializationRecord,
        NeuronResetEvent? resetEvent,
        bool wrongGeneration = false
    )
    {
        RunnerTensorPackStage parameterStage = new();
        OptimizerStateArtifactSources? optimizer = null;
        try
        {
            EngineStateArtifact artifact = EngineStateOperations.DumpState(
                new EngineStateDumpRequest(configuration, parameters, parameterStage)
            );
            string configurationSha256 = ConfigurationCodec.ComputeSha256(ConfigurationCodec.Serialize(configuration));
            using RunnerOptimizerArtifactStageSet stage = new();
            optimizer = OptimizerStateCodec.Dump(
                new OptimizerStateBindings(
                    ParameterShapePlan.Create(configuration.ModelConfiguration),
                    configuration.OptimizerConfiguration!,
                    configurationSha256,
                    new OptimizerParameterSourceAdapter(parameters),
                    "fp32"
                ),
                new OptimizerStateAndLedger(state, ledger, configurationSha256),
                stage
            );
            if (wrongGeneration)
            {
                artifact = artifact with
                {
                    ParameterGenerationId = Kamerton.Contracts.Semantics.ParameterGenerationId.Parse(
                        new string('f', 64)
                    ),
                };
            }

            return new OptimizedExecutionCheckpoint(
                configurationSha256,
                state.CohortAges.UpdateCount,
                parameterStage,
                artifact,
                optimizer,
                initializationRecord,
                resetEvent
            );
        }
        catch
        {
            optimizer?.Dispose();
            parameterStage.Dispose();
            throw;
        }
    }
}
