using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Kernels;
using Kamerton.Educational.Runner.ActivationCaches;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Forward;
using Kamerton.Educational.Runner.Graph;
using Kamerton.Educational.Runner.Optimizer;
using Kamerton.Educational.Runner.Snapshot;
using Kamerton.Educational.Runner.Training;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.Admission;
using Kamerton.RunnerSupport.RequestContracts;
using Kamerton.SnapshotArtifacts;
using NonFiniteException = Kamerton.DataTypes.NonFiniteException;

namespace Kamerton.Educational.Runner.TrainStep;

/// <summary>One private forward/backward/update composition; no partial state escapes a failed request.</summary>
internal static class TrainStepOperation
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
            TrainStepRequestContract contract = TrainStepRequestContract.Admit(request);
            return AdmittedRequestExecution.HasUnactivatedDiagnosticCapture(request)
                ? AdmittedRequestExecution.PublishNotImplemented(request, requestSha256, plan, execution)
                : ExecutePrepared(
                    invocation,
                    request,
                    requestSha256,
                    plan,
                    execution,
                    contract,
                    SnapshotProducer.ReadActual,
                    ref numericalExecutionStarted,
                    ref sourceStateConfigurationSha256
                );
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

    /// <summary>
    /// Engine-owned execution primitive; ordinary dispatch must pass the unchanged held-variant guard first.
    /// </summary>
    internal static int ExecutePrepared(
        RunnerInvocation invocation,
        EngineRequest request,
        string requestSha256,
        ArtifactPublicationPlan plan,
        ValidatedExecutionConfiguration execution,
        TrainStepRequestContract contract,
        Func<SnapshotSourceContext?, JsonElement> readProducer,
        ref bool numericalExecutionStarted,
        ref string? sourceStateConfigurationSha256
    )
    {
        AdmittedConfiguration configuration = contract.Configuration;
        Dictionary<string, ArtifactReference> inputs = request.Inputs.ToDictionary(
            input => input.Name,
            StringComparer.Ordinal
        );
        GraphDiagnosticCapture selection = contract.CaptureDiagnostics
            ? DiagnosticCaptureSelection.Read(invocation.RequestPath, inputs["diagnostic_capture_selection"])
            : GraphDiagnosticCapture.None;
        string[] freeze = OptimizerFreezeSelection.Read(
            invocation.RequestPath,
            inputs["freeze_selection"],
            configuration.ModelConfiguration
        );
        (TensorView input, TensorView target) = ReadBatches(invocation.RequestPath, inputs, configuration);
        EducationalExecution owner = TrainingStateInputs.Resume(invocation, request, configuration, execution);
        StateParameterAuthority.Require(invocation, request, owner);
        EducationalExecutionSnapshot before = owner.Snapshot;
        sourceStateConfigurationSha256 = before.SourceStateConfigurationSha256;
        JsonElement producer = readProducer(invocation.SourceContext);
        SnapshotVersions versions = SnapshotVersions.ReadEmbedded(
            configuration.OptimizerConfiguration?.OptimizerVariant
        );
        numericalExecutionStarted = true;
        EducationalExecutionForwardResult forward = owner.ForwardForBackward(
            configuration.WorkloadConfiguration!,
            input,
            target,
            inputs["input"].Sha256
        );
        string? cacheSha256 =
            selection == GraphDiagnosticCapture.None
                ? null
                : SnapshotTensorArtifacts.ComputeSha256(
                    ActivationCacheArtifacts.Capture(configuration, execution, forward.ActivationCache!)
                );
        EducationalExecutionBackwardResult backward = owner.BackwardWithDiagnostics(
            configuration.WorkloadConfiguration!,
            forward,
            target,
            inputs["input"].Sha256,
            selection
        );
        EducationalExecutionSnapshot after = owner.ApplyOptimizer(backward, freeze);
        using EducationalExecutionCheckpoint checkpoint = owner.DumpState();
        TrainStepOutputs.Publish(
            request,
            requestSha256,
            plan,
            configuration,
            execution,
            before,
            after,
            forward,
            backward,
            checkpoint,
            selection,
            cacheSha256,
            producer,
            versions
        );
        return ProtocolConstants.SuccessExitCode;
    }

    /// <summary>Reads the input and target batches, then checks the target against the selected loss.</summary>
    private static (TensorView Input, TensorView Target) ReadBatches(
        string requestPath,
        Dictionary<string, ArtifactReference> inputs,
        AdmittedConfiguration configuration
    )
    {
        TensorView input = ForwardTensorInputs.ReadBatch(
            requestPath,
            inputs["input"],
            configuration.ModelConfiguration,
            configuration.WorkloadConfiguration!
        );
        TensorView target = ForwardTensorInputs.ReadBatch(
            requestPath,
            inputs["target"],
            configuration.ModelConfiguration,
            configuration.WorkloadConfiguration!
        );
        Loss.RequireTarget(configuration.ModelConfiguration, configuration.WorkloadConfiguration!, target);
        return (input, target);
    }
}
