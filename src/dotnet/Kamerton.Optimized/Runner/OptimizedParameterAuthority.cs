using System;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Text.Json;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.Optimized.Optimizer.Reset;
using Kamerton.Optimized.Runner.Forward;
using Kamerton.Optimized.Runner.Reset;
using Kamerton.Optimized.Runner.Training;
using Kamerton.RunnerSupport;
using Kamerton.SnapshotArtifacts;

namespace Kamerton.Optimized.Runner;

/// <summary>Joins graph and training parameters to an authenticated current-format state producer.</summary>
internal static class OptimizedParameterAuthority
{
    internal static OptimizedParameterRegistry ReadGraph(
        OptimizedRunnerDispatchRequest dispatch,
        ConfigurationRecord configuration
    )
    {
        ArtifactReference parameters = StateProducerReport.Single(dispatch.Request.Inputs, "parameters");
        OptimizedParameterRegistry registry = OptimizedForwardInputs.Parameters(
            dispatch.Invocation.RequestPath,
            parameters,
            configuration
        );
        ArtifactReference? authority = dispatch.Request.Inputs.SingleOrDefault(input =>
            input.Name == "parameter_state_report"
        );
        if (authority is null)
        {
            return registry;
        }

        EngineReport producer = OptimizedStateProducerReport.Read(dispatch.Invocation.RequestPath, authority);
        StateProducerReport.RequireMappedIdentity(
            parameters,
            StateProducerReport.Single(producer.Outputs, "next_parameters")
        );
        ArtifactReference? reset = dispatch.Request.Inputs.SingleOrDefault(input => input.Name == "last_reset_event");
        bool resetProducer = producer.Verb == "reset-neurons";
        if (resetProducer != (reset is not null))
        {
            throw new ArgumentException("Graph last_reset_event is required exactly for a direct reset producer.");
        }

        ParameterGenerationId generation = ProducedGeneration(dispatch, producer, reset, configuration, registry);
        return registry.RestoreGeneration(generation);
    }

    internal static void RequireState<TStorage>(
        OptimizedRunnerDispatchRequest dispatch,
        ConfigurationRecord configuration,
        OptimizedTrainingSnapshot<TStorage> state,
        ArtifactReference authority
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        EngineReport producer = OptimizedStateProducerReport.Read(dispatch.Invocation.RequestPath, authority);
        foreach (
            string role in new[]
            {
                "parameters",
                "optimizer_state",
                "optimizer_state_tensorpack",
                "neuron_reset_ledger",
            }
        )
        {
            StateProducerReport.RequireMappedIdentity(
                StateProducerReport.Single(dispatch.Request.Inputs, role),
                StateProducerReport.Single(producer.Outputs, "next_" + role)
            );
        }

        ParameterGenerationId generation = ProducedGeneration(
            dispatch,
            producer,
            dispatch.Request.Inputs.SingleOrDefault(input => input.Name == "last_reset_event"),
            configuration,
            state.Parameters
        );
        if (!generation.Equals(state.Parameters.ParameterGenerationId))
        {
            throw new ArgumentException(
                "State producer generation disagrees with the authenticated optimizer descriptor."
            );
        }
    }

    private static ParameterGenerationId ProducedGeneration(
        OptimizedRunnerDispatchRequest dispatch,
        EngineReport producer,
        ArtifactReference? reset,
        ConfigurationRecord configuration,
        OptimizedParameterRegistry parameters
    )
    {
        if (producer.Verb != "reset-neurons")
        {
            return StateProducerReport.UpdatedGeneration(producer);
        }

        ArtifactReference artifact = reset
            ?? throw new ArgumentException("Reset producer requires its retained event.");
        SnapshotJson.RequireEqual(
            producer.Provenance.GetProperty("update_evidence"),
            JsonSerializer.SerializeToElement<object?>(null),
            "reset update_evidence"
        );
        StateProducerReport.RequireMappedIdentity(
            artifact,
            StateProducerReport.Single(producer.Outputs, "neuron_reset_event")
        );
        byte[] bytes = ArtifactPath.ReadAuthenticatedMetadata(dispatch.Invocation.RequestPath, artifact);
        try
        {
            NeuronResetEvent value = NeuronResetEventCodec.Decode(bytes, artifact.Sha256);
            if (
                value.PostNeuronResetGenerationLedgerSha256
                    != StateProducerReport.Single(producer.Outputs, "next_neuron_reset_ledger").Sha256
                || value.InitializationEventIdentitySha256
                    != StateProducerReport.Single(producer.Inputs, "initialization_record").Sha256
                || value.ActionIdentitySha256 != producer.RequestSha256
                || value.PreParameterGenerationId == value.PostParameterGenerationId
            )
            {
                throw new ArgumentException(
                    "Reset producer does not bind event action, ledger, initialization and generation advance."
                );
            }

            NeuronResetEventFactory.RequirePostGeneration(value);
            OptimizedResetParameterMaterial.Require(configuration.ModelConfiguration, value, parameters);
            return ParameterGenerationId.Parse(value.PostParameterGenerationId);
        }
        catch (OptimizerException error)
        {
            throw new InvalidDataException("Invalid retained reset event.", error);
        }
    }
}
