using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Kernels;
using Kamerton.Educational.Runner.Artifact;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Graph;
using Kamerton.Educational.Runner.Optimizer;
using Kamerton.Educational.Runner.Training;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.Admission;
using Kamerton.RunnerSupport.RequestContracts;
using Kamerton.SnapshotArtifacts;
using NonFiniteException = Kamerton.DataTypes.NonFiniteException;

namespace Kamerton.Educational.Runner.ApplyOptimizer;

/// <summary>One update of a private resumed state using only the supplied authenticated gradient snapshot.</summary>
internal static class ApplyOptimizerOperation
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
            AdmittedConfiguration configuration = ApplyOptimizerRequestContract.Admit(request);
            SnapshotVersions versions = SnapshotVersions.ReadEmbedded(
                configuration.OptimizerConfiguration?.OptimizerVariant
            );
            string[] freeze = OptimizerFreezeSelection.Read(
                invocation.RequestPath,
                request.Inputs.Single(input => input.Name == "freeze_selection"),
                configuration.ModelConfiguration
            );
            EducationalExecution owner = TrainingStateInputs.Resume(invocation, request, configuration, execution);
            EducationalExecutionSnapshot before = owner.Snapshot;
            (GradientRegistry gradients, OptimizerPhaseIdentity phase) = GradientSnapshotAdmission.Read(
                invocation,
                request,
                configuration,
                execution,
                owner,
                versions
            );
            sourceStateConfigurationSha256 = before.SourceStateConfigurationSha256;
            numericalExecutionStarted = true;
            EducationalExecutionSnapshot after = owner.ApplyOptimizerGradients(gradients, phase, freeze);
            using EducationalExecutionCheckpoint checkpoint = owner.DumpState();
            using ArtifactPublicationTransaction transaction = new(plan, new FileSystemStagedArtifactStore());
            IReadOnlyList<ArtifactReference> outputs = TrainingStateOutputs.Stage(transaction, checkpoint);
            JsonElement evidence = TrainingStateOutputs.Evidence(request, before, after, outputs);
            transaction.Commit(
                GraphOperationReport.Create(
                    request,
                    requestSha256,
                    execution,
                    ProtocolConstants.SuccessStatus,
                    ProtocolConstants.SuccessExitCode,
                    outputs,
                    null,
                    updateEvidence: evidence,
                    sourceStateConfigurationSha256: before.SourceStateConfigurationSha256
                )
            );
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
                        or GradientRegistryException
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
}
