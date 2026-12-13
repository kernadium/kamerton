using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Kernels;
using Kamerton.Educational.Runner.ActivationCaches;
using Kamerton.Educational.Runner.Artifact;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Graph;
using Kamerton.Educational.Runner.Snapshot;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.Admission;
using Kamerton.RunnerSupport.Session;
using Kamerton.SnapshotArtifacts;
using NonFiniteException = Kamerton.DataTypes.NonFiniteException;

namespace Kamerton.Educational.Runner.Forward;

/// <summary>Ordinary authenticated prediction and optional loss through the native educational graph.</summary>
internal static class ForwardOperation
{
    internal static int Execute(
        RunnerInvocation invocation,
        EngineRequest request,
        string requestSha256,
        ArtifactPublicationPlan plan,
        ValidatedExecutionConfiguration execution
    )
    {
        return Execute(invocation, request, requestSha256, plan, execution, SnapshotProducer.ReadActual);
    }

    internal static int Execute(
        RunnerInvocation invocation,
        EngineRequest request,
        string requestSha256,
        ArtifactPublicationPlan plan,
        ValidatedExecutionConfiguration execution,
        Func<SnapshotSourceContext?, JsonElement> readProducer
    )
    {
        try
        {
            ForwardRequestContract contract = ForwardRequestContract.Admit(request);
            return ExecutePrepared(invocation, request, requestSha256, plan, execution, contract, readProducer);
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
                        or OutOfMemoryException
            )
        {
            return Failure(request, requestSha256, plan, execution, error);
        }
    }

    internal static int Failure(
        EngineRequest request,
        string requestSha256,
        ArtifactPublicationPlan plan,
        ValidatedExecutionConfiguration execution,
        Exception error
    )
    {
        (string status, int exitCode, string reason) = GraphOperationReport.Classify(error, "forward");
        AdmittedRequestExecution.PublishReport(
            plan,
            GraphOperationReport.Create(
                request,
                requestSha256,
                execution,
                status,
                exitCode,
                [],
                new ProtocolError(reason, error.Message)
            )
        );
        return exitCode;
    }

    internal static (IOrdinarySessionOperation Operation, Func<Exception, int> Failure) PrepareSession(
        RunnerInvocation invocation,
        EngineRequest request,
        string requestSha256,
        ArtifactPublicationPlan plan,
        ValidatedExecutionConfiguration execution,
        int declaredWork
    )
    {
        ForwardRequestContract contract = ForwardRequestContract.Admit(request);
        if (!ForwardSequenceContract.IsSequence(request))
        {
            throw new ArgumentException("A forward session requires its authenticated ordinary input cycle and count.");
        }
        int count = ForwardSequenceContract.SessionWorkLimit(
            request,
            invocation.RequestPath,
            ForwardSequenceContract.OrderedInputs(request).Count
        );
        OrdinarySessionExecution.RequireAllowance(
            "forward",
            declaredWork,
            count,
            OrdinarySessionCompletionPolicy.PositivePrefixWithinLimit
        );
        PreparedForwardSession prepared = new(
            invocation,
            request,
            requestSha256,
            plan,
            execution,
            contract.Configuration,
            count
        );
        return (prepared, prepared.Failure);
    }

    private static (EducationalExecution Owner, EducationalExecutionForwardResult Forward) Evaluate(
        RunnerInvocation invocation,
        EngineRequest request,
        ForwardRequestContract contract
    )
    {
        AdmittedConfiguration configuration = contract.Configuration;
        ModelConfiguration model = configuration.ModelConfiguration;
        WorkloadConfiguration workload = configuration.WorkloadConfiguration!;
        OrdinaryGraphInputs inputs = OrdinaryGraphInputs.Read(invocation, request, model, workload);
        TensorView? target = inputs.Artifacts.TryGetValue("target", out ArtifactReference? artifact)
            ? ForwardTensorInputs.ReadBatch(invocation.RequestPath, artifact, model, workload)
            : null;
        EducationalExecution owner = EducationalExecution.AdoptGraphParameters(
            model,
            request.RequestedExecution,
            inputs.Parameters
        );
        // Supplied FP32 primaries are authoritative: no initializer, golden lookup or optimizer allocation occurs.
        return (
            owner,
            owner.Forward(
                workload,
                inputs.Input,
                inputs.Artifacts["input"].Sha256,
                target,
                retainActivationCache: contract.ExportCache
            )
        );
    }

    /// <summary>
    /// Engine-owned execution primitive; ordinary dispatch supplies the admitted forward roles and actual producer
    /// reader.
    /// </summary>
    internal static int ExecutePrepared(
        RunnerInvocation invocation,
        EngineRequest request,
        string requestSha256,
        ArtifactPublicationPlan plan,
        ValidatedExecutionConfiguration execution,
        ForwardRequestContract contract,
        Func<SnapshotSourceContext?, JsonElement> readProducer
    )
    {
        if (ForwardSequenceContract.IsSequence(request))
        {
            return ForwardSequenceOperation.Execute(
                invocation,
                request,
                requestSha256,
                plan,
                execution,
                contract.Configuration
            );
        }
        JsonElement? producer = contract.ExportCache ? readProducer(invocation.SourceContext) : null;
        SnapshotVersions? versions = contract.ExportCache
            ? SnapshotVersions.ReadEmbedded(contract.Configuration.OptimizerConfiguration?.OptimizerVariant)
            : null;
        (EducationalExecution owner, EducationalExecutionForwardResult forward) = Evaluate(
            invocation,
            request,
            contract
        );
        using ArtifactPublicationTransaction transaction = new(plan, new FileSystemStagedArtifactStore());
        List<ArtifactReference> outputs = [];
        List<JsonElement> snapshots = [];
        foreach (OutputDeclaration output in request.ExpectedOutputs)
        {
            if (output.Name == "activation_cache")
            {
                SnapshotPayload payload = SnapshotPublication.Stage(
                    transaction,
                    output.Name,
                    ActivationCacheArtifacts.Capture(contract.Configuration, execution, forward.ActivationCache!)
                );
                outputs.Add(payload.Artifact);
                snapshots.Add(
                    GraphSnapshotBinding.Forward(
                        contract.Configuration,
                        request,
                        execution,
                        owner.Snapshot,
                        request.Inputs.Single(input => input.Name == "input"),
                        payload,
                        producer!.Value,
                        versions!
                    )
                );
                continue;
            }

            TensorView tensor =
                output.Name == "output"
                    ? forward.Output
                    : TensorView.AdmitContiguous([forward.Loss!.Value], new TensorShape([]), ElementDType.Binary32);
            outputs.Add(ForwardTensorArtifacts.Stage(transaction, output.Name, tensor));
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
        return ProtocolConstants.SuccessExitCode;
    }
}
