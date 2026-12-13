using System;
using System.IO;
using System.Linq;
using System.Text.Json;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Runner.Forward;
using Kamerton.Educational.Runner.Reset;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.Admission;
using Kamerton.SnapshotArtifacts;

namespace Kamerton.Educational.Runner.Graph;

/// <summary>
/// Explicit producer-report generation adoption; bare TensorPacks remain graph-only fingerprint captures.
/// </summary>
internal static class GraphParameterInputs
{
    internal static ParameterRegistry Read(RunnerInvocation invocation, EngineRequest request, ModelConfiguration model)
    {
        ArtifactReference parameters = request.Inputs.Single(input => input.Name == "parameters");
        ParameterRegistry registry = ParameterRegistry.Capture(
            model,
            ForwardTensorInputs.ReadParameters(invocation.RequestPath, parameters, model)
        );
        ArtifactReference? authority = request.Inputs.SingleOrDefault(input => input.Name == "parameter_state_report");
        if (authority is null)
        {
            return registry;
        }

        EngineReport producer = SnapshotProducerReport.Read(invocation.RequestPath, authority);
        ArtifactReference produced = StateProducerReport.Single(producer.Outputs, "next_parameters");
        StateProducerReport.RequireMappedIdentity(parameters, produced);
        ArtifactReference? reset = request.Inputs.SingleOrDefault(input => input.Name == "last_reset_event");
        bool resetProducer = producer.Verb == "reset-neurons";
        if (resetProducer != (reset is not null))
        {
            throw new ArgumentException("Graph last_reset_event is required exactly for a reset parameter producer.");
        }

        ParameterGenerationId generation = ProducedGeneration(invocation, producer, reset, value =>
            ResetParameterMaterial.Require(model, value, registry)
        );
        return registry.RestoreGeneration(generation);
    }

    internal static ParameterGenerationId ProducedGeneration(
        RunnerInvocation invocation,
        EngineReport producer,
        ArtifactReference? reset,
        Action<NeuronResetEvent> requireResetMaterial
    )
    {
        return producer.Verb == "reset-neurons"
            ? ReadReset(
                invocation,
                producer,
                reset ?? throw new ArgumentException("Reset producer requires its retained event."),
                requireResetMaterial
            )
            : StateProducerReport.UpdatedGeneration(producer);
    }

    private static ParameterGenerationId ReadReset(
        RunnerInvocation invocation,
        EngineReport producer,
        ArtifactReference artifact,
        Action<NeuronResetEvent> requireResetMaterial
    )
    {
        SnapshotJson.RequireEqual(
            producer.Provenance.GetProperty("update_evidence"),
            JsonSerializer.SerializeToElement<object?>(null),
            "reset update_evidence"
        );
        StateProducerReport.RequireMappedIdentity(
            artifact,
            StateProducerReport.Single(producer.Outputs, "neuron_reset_event")
        );
        byte[] bytes = ArtifactPath.ReadAuthenticatedMetadata(invocation.RequestPath, artifact);
        try
        {
            NeuronResetEvent reset = NeuronResetEventCodec.Decode(bytes, artifact.Sha256);
            ArtifactReference ledger = StateProducerReport.Single(producer.Outputs, "next_neuron_reset_ledger");
            ArtifactReference initialization = StateProducerReport.Single(producer.Inputs, "initialization_record");
            if (
                reset.PostNeuronResetGenerationLedgerSha256 != ledger.Sha256
                || reset.InitializationEventIdentitySha256 != initialization.Sha256
                || reset.ActionIdentitySha256 != producer.RequestSha256
                || reset.PreParameterGenerationId == reset.PostParameterGenerationId
            )
            {
                throw new ArgumentException(
                    "Reset producer does not bind the event's action, ledger, initialization lineage and generation advance."
                );
            }

            requireResetMaterial(reset);
            return ParameterGenerationId.Parse(reset.PostParameterGenerationId);
        }
        catch (OptimizerException error)
        {
            throw new InvalidDataException("Invalid retained reset event.", error);
        }
    }
}
