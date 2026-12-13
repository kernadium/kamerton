using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Kernels;
using Kamerton.Educational.Runner.Artifact;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Graph;
using Kamerton.Educational.Runner.Training;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.Admission;
using Kamerton.RunnerSupport.RequestContracts;
using NonFiniteException = Kamerton.DataTypes.NonFiniteException;

namespace Kamerton.Educational.Runner.Reset;

/// <summary>
/// Executes one native reset from authenticated state and publishes its actual event and complete next state.
/// </summary>
internal static class ResetOperation
{
    internal static int Execute(
        RunnerInvocation invocation,
        EngineRequest request,
        string requestSha256,
        ArtifactPublicationPlan plan,
        ValidatedExecutionConfiguration execution
    )
    {
        bool numericalExecutionStarted = false;
        string? sourceStateConfigurationSha256 = null;
        try
        {
            AdmittedConfiguration configuration = ResetRequestContract.Admit(request);
            if (AdmittedRequestExecution.HasUnactivatedDiagnosticCapture(request))
            {
                return AdmittedRequestExecution.PublishNotImplemented(request, requestSha256, plan, execution);
            }
            IReadOnlyList<NeuronCoordinate> coordinates = ResetSelection.Read(
                invocation.RequestPath,
                request.Inputs.Single(input => input.Name == "reset_selection"),
                configuration.ModelConfiguration
            );
            EducationalExecution owner = TrainingStateInputs.Resume(invocation, request, configuration, execution);
            StateParameterAuthority.Require(invocation, request, owner);
            EducationalExecutionSnapshot before = owner.Snapshot;
            sourceStateConfigurationSha256 = before.SourceStateConfigurationSha256;
            numericalExecutionStarted = true;
            EducationalExecutionSnapshot after = owner.ResetNeurons(
                coordinates,
                requestSha256,
                policyIdentitySha256: null
            );
            if (
                after.UpdateCount != before.UpdateCount
                || after.ParameterGenerationId.Equals(before.ParameterGenerationId)
            )
            {
                throw new InvalidOperationException(
                    "Reset must advance generation without incrementing optimizer update count."
                );
            }

            PublishNextState(request, requestSha256, plan, execution, owner, before.SourceStateConfigurationSha256);
            return ProtocolConstants.SuccessExitCode;
        }
        catch (Exception error)
            when (error
                    is ArgumentException
                        or NonFiniteException
                        or IOException
                        or InvalidDataException
                        or JsonException
                        or UnauthorizedAccessException
                        or OperatorException
                        or ParameterRegistryException
                        or OverflowException
                        or InvalidOperationException
                        or OptimizerException
            )
        {
            return GraphOperationReport.StateFailure(
                request,
                requestSha256,
                plan,
                execution,
                error,
                numericalExecutionStarted,
                sourceStateConfigurationSha256
            );
        }
    }

    /// <summary>Stages the complete next state and commits the success report bound to the source state.</summary>
    private static void PublishNextState(
        EngineRequest request,
        string requestSha256,
        ArtifactPublicationPlan plan,
        ValidatedExecutionConfiguration execution,
        EducationalExecution owner,
        string? sourceStateConfigurationSha256
    )
    {
        using EducationalExecutionCheckpoint checkpoint = owner.DumpState();
        using ArtifactPublicationTransaction transaction = new(plan, new FileSystemStagedArtifactStore());
        IReadOnlyList<ArtifactReference> outputs = TrainingStateOutputs.Stage(transaction, checkpoint);
        transaction.Commit(
            GraphOperationReport.Create(
                request,
                requestSha256,
                execution,
                ProtocolConstants.SuccessStatus,
                ProtocolConstants.SuccessExitCode,
                outputs,
                null,
                sourceStateConfigurationSha256: sourceStateConfigurationSha256
            )
        );
    }
}
