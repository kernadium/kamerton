using System;
using System.Linq;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Graph;
using Kamerton.Educational.Runner.Reset;
using Kamerton.RunnerSupport.Admission;
using Kamerton.SnapshotArtifacts;

namespace Kamerton.Educational.Runner;

/// <summary>
/// Joins a state's four current members to its actual producer, or to exact authenticated initialization.
/// </summary>
internal static class StateParameterAuthority
{
    internal static void Require(RunnerInvocation invocation, EngineRequest request, EducationalExecution owner)
    {
        ArtifactReference? reference = request.Inputs.SingleOrDefault(input => input.Name == "parameter_state_report");
        if (reference is null)
        {
            owner.RequireInitialStateAuthority(
                StateProducerReport.Single(request.Inputs, "parameters"),
                StateProducerReport.Single(request.Inputs, "optimizer_state_tensorpack")
            );
            return;
        }

        EngineReport report = SnapshotProducerReport.Read(invocation.RequestPath, reference);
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
                StateProducerReport.Single(request.Inputs, role),
                StateProducerReport.Single(report.Outputs, "next_" + role)
            );
        }

        EducationalExecutionSnapshot snapshot = owner.Snapshot;
        ParameterGenerationId generation = GraphParameterInputs.ProducedGeneration(
            invocation,
            report,
            request.Inputs.SingleOrDefault(input => input.Name == "last_reset_event"),
            value => ResetParameterMaterial.Require(owner.ModelConfiguration, value, snapshot.Registry)
        );
        if (!generation.Equals(snapshot.ParameterGenerationId))
        {
            throw new ArgumentException(
                "State producer generation disagrees with the authenticated current optimizer descriptor."
            );
        }
    }

    internal static void RequireInitialIdentity(ArtifactReference current, ArtifactReference initial)
    {
        if (
            current.Name is not ("parameters" or "optimizer_state_tensorpack")
            || initial.Name != "initial_" + current.Name
        )
        {
            throw new ArgumentException("Initial state roles are not an explicitly allowed mapping.");
        }

        ArtifactReference relocated = new(
            current.Name,
            initial.ContractId,
            initial.MediaType,
            initial.Path,
            initial.ByteCount,
            initial.Sha256
        );
        SnapshotJson.RequireEqual(
            GraphSnapshotBinding.ContentIdentity(current),
            GraphSnapshotBinding.ContentIdentity(relocated),
            "initial state content"
        );
    }
}
