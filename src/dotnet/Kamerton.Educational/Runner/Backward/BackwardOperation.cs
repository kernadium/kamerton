using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Engine.ActivationCaches;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Kernels;
using Kamerton.Educational.Runner.ActivationCaches;
using Kamerton.Educational.Runner.Artifact;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Forward;
using Kamerton.Educational.Runner.Graph;
using Kamerton.Educational.Runner.Snapshot;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.Admission;
using Kamerton.RunnerSupport.RequestContracts;
using Kamerton.SnapshotArtifacts;
using Kamerton.TensorPack;
using NonFiniteException = Kamerton.DataTypes.NonFiniteException;

namespace Kamerton.Educational.Runner.Backward;

/// <summary>
/// One backward publication path over private ordinary inputs or separately authenticated retained cache authority.
/// </summary>
internal static class BackwardOperation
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
        try
        {
            BackwardRequestContract contract = BackwardRequestContract.Admit(request);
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
                    ref numericalExecutionStarted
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
            )
        {
            (string status, int exitCode, string reason) = GraphOperationReport.Classify(error, "backward");
            string lifecycle =
                request.Verb != "backward-from-cache" ? string.Empty
                : numericalExecutionStarted
                    ? " Numerical backward execution began; this invocation's cache authority was consumed. Execute forward again before retrying backward."
                : " Numerical backward execution did not begin; cache authority is unchanged.";
            AdmittedRequestExecution.PublishReport(
                plan,
                GraphOperationReport.Create(
                    request,
                    requestSha256,
                    execution,
                    status,
                    exitCode,
                    [],
                    new ProtocolError(reason, error.Message + lifecycle)
                )
            );
            return exitCode;
        }
    }

    private static PreparedBackward PrepareFromCache(
        RunnerInvocation invocation,
        EngineRequest request,
        AdmittedConfiguration configuration,
        ValidatedExecutionConfiguration execution,
        JsonElement producer,
        SnapshotVersions versions
    )
    {
        Dictionary<string, ArtifactReference> inputs = request.Inputs.ToDictionary(
            input => input.Name,
            StringComparer.Ordinal
        );
        ModelConfiguration model = configuration.ModelConfiguration;
        WorkloadConfiguration workload = configuration.WorkloadConfiguration!;
        Dictionary<string, TensorView> parameters = ForwardTensorInputs.ReadParameters(
            invocation.RequestPath,
            inputs["parameters"],
            model
        );
        TensorView target = ForwardTensorInputs.ReadBatch(invocation.RequestPath, inputs["target"], model, workload);
        Loss.RequireTarget(model, workload, target);
        (ActivationCache cache, ArtifactReference input, ParameterRegistry admittedParameters) =
            ActivationCacheAdmission.Read(
                invocation,
                request,
                configuration,
                execution,
                ParameterRegistry.Capture(model, parameters),
                producer,
                versions
            );
        EducationalExecution owner = EducationalExecution.AdoptGraphParameters(
            model,
            request.RequestedExecution,
            admittedParameters
        );
        EducationalExecutionForwardResult forward = owner.RestoreActivationCache(workload, cache);
        return new PreparedBackward(owner, forward, target, input);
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
        BackwardRequestContract contract,
        Func<SnapshotSourceContext?, JsonElement> readProducer,
        ref bool numericalExecutionStarted
    )
    {
        GraphDiagnosticCapture selection = contract.CaptureDiagnostics
            ? DiagnosticCaptureSelection.Read(
                invocation.RequestPath,
                request.Inputs.Single(input => input.Name == "diagnostic_capture_selection")
            )
            : GraphDiagnosticCapture.None;
        JsonElement producer = readProducer(invocation.SourceContext);
        SnapshotVersions versions = SnapshotVersions.ReadEmbedded(
            contract.Configuration.OptimizerConfiguration?.OptimizerVariant
        );
        PreparedBackward prepared = contract.FromCache
            ? PrepareFromCache(invocation, request, contract.Configuration, execution, producer, versions)
            : PrepareOrdinary(invocation, request, contract.Configuration);
        if (selection != GraphDiagnosticCapture.None)
        {
            prepared = prepared with
            {
                Capture = selection,
                CacheSha256 = contract.FromCache
                    ? request.Inputs.Single(input => input.Name == "activation_cache").Sha256
                    : SnapshotTensorArtifacts.ComputeSha256(
                        ActivationCacheArtifacts.Capture(
                            contract.Configuration,
                            execution,
                            prepared.Forward.ActivationCache!
                        )
                    ),
            };
        }

        numericalExecutionStarted = true;
        EducationalExecutionBackwardResult backward = prepared.Owner.BackwardWithDiagnostics(
            contract.Configuration.WorkloadConfiguration!,
            prepared.Forward,
            prepared.Target,
            prepared.Input.Sha256,
            selection
        );
        Publish(
            request,
            requestSha256,
            plan,
            contract.Configuration,
            execution,
            prepared,
            backward,
            producer,
            versions
        );
        return ProtocolConstants.SuccessExitCode;
    }

    private static PreparedBackward PrepareOrdinary(
        RunnerInvocation invocation,
        EngineRequest request,
        AdmittedConfiguration configuration
    )
    {
        ModelConfiguration model = configuration.ModelConfiguration;
        WorkloadConfiguration workload = configuration.WorkloadConfiguration!;
        OrdinaryGraphInputs inputs = OrdinaryGraphInputs.Read(invocation, request, model, workload);
        TensorView target = ForwardTensorInputs.ReadBatch(
            invocation.RequestPath,
            inputs.Artifacts["target"],
            model,
            workload
        );
        Loss.RequireTarget(model, workload, target);
        // All explicit sources authenticate before ownership or numerical execution; no initialization or optimizer
        // state is used.
        EducationalExecution owner = EducationalExecution.AdoptGraphParameters(
            model,
            request.RequestedExecution,
            inputs.Parameters
        );
        EducationalExecutionForwardResult forward = owner.ForwardForBackward(
            workload,
            inputs.Input,
            target,
            inputs.Artifacts["input"].Sha256
        );
        return new PreparedBackward(owner, forward, target, inputs.Artifacts["input"]);
    }

    private static void Publish(
        EngineRequest request,
        string requestSha256,
        ArtifactPublicationPlan plan,
        AdmittedConfiguration configuration,
        ValidatedExecutionConfiguration execution,
        PreparedBackward prepared,
        EducationalExecutionBackwardResult backward,
        JsonElement producer,
        SnapshotVersions versions
    )
    {
        using ArtifactPublicationTransaction transaction = new(plan, new FileSystemStagedArtifactStore());
        List<ArtifactReference> outputs = [];
        List<JsonElement> snapshots = [];
        foreach (OutputDeclaration output in request.ExpectedOutputs)
        {
            TensorPackRecord[] records = GraphOutputRecords.Capture(
                output.Name,
                configuration,
                execution,
                backward,
                prepared.Capture,
                prepared.CacheSha256,
                null
            );
            SnapshotPayload payload = SnapshotPublication.Stage(transaction, output.Name, records);
            outputs.Add(payload.Artifact);
            JsonElement? snapshot = GraphSnapshotBinding.ForOutput(
                output.Name,
                configuration,
                request,
                execution,
                prepared.Owner.Snapshot,
                prepared.Input,
                request.Inputs.Single(input => input.Name == "target"),
                payload,
                producer,
                versions
            );
            if (snapshot is not null)
            {
                snapshots.Add(snapshot.Value);
            }
        }

        transaction.Commit(
            GraphOperationReport.Create(
                request,
                requestSha256,
                execution,
                ProtocolConstants.SuccessStatus,
                ProtocolConstants.SuccessExitCode,
                outputs,
                null,
                snapshots
            )
        );
    }
}

internal sealed record PreparedBackward(
    EducationalExecution Owner,
    EducationalExecutionForwardResult Forward,
    TensorView Target,
    ArtifactReference Input,
    GraphDiagnosticCapture Capture = GraphDiagnosticCapture.None,
    string? CacheSha256 = null
);
