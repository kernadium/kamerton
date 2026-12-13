using System;
using System.Collections.Generic;
using System.Globalization;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Kernels.KernelSet;
using FloatTensor = Kamerton.Optimized.Kernels.FloatTensor<float>;

namespace Kamerton.Optimized.Engine.Graph;

/// <content>Executes and retains the optimized GRAPH-001 forward composition.</content>
internal sealed partial class OptimizedGraphEngine<TStorage>
    where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
{
    internal OptimizedGraphForwardResult<TStorage> Forward(
        WorkloadConfiguration workload,
        TensorViewBinding input,
        string batchIdentity
    )
    {
        return Forward(workload, input, batchIdentity, static result => result);
    }

    /// <summary>Prepares the caller's result before publishing its backward authority.</summary>
    internal TResult Forward<TResult>(
        WorkloadConfiguration workload,
        TensorViewBinding input,
        string batchIdentity,
        Func<OptimizedGraphForwardResult<TStorage>, TResult> projectResult
    )
    {
        ArgumentNullException.ThrowIfNull(projectResult);
        lock (operationLock)
        {
            OptimizedGraphForwardResult<TStorage> result = Evaluate(
                workload,
                input,
                batchIdentity,
                retainActivationCache: true
            ).Forward!;
            TResult projected = projectResult(result);
            mostRecentActivationCache = result.ActivationCache;
            return projected;
        }
    }

    /// <summary>Evaluates only the requested scalar loss over an already computed graph output.</summary>
    internal FloatTensor ForwardLoss(
        WorkloadConfiguration workload,
        FloatTensor<TStorage> output,
        TensorViewBinding target,
        string batchIdentity
    )
    {
        ArgumentNullException.ThrowIfNull(workload);
        ArgumentNullException.ThrowIfNull(target);
        LossIdentity loss = workload.LossIdentity
            ?? throw new ArgumentException(
                "Loss evaluation requires a nonnull workload loss identity.",
                nameof(workload)
            );
        lock (operationLock)
        {
            KernelExecutionScope scope = new(BatchIdentity.Parse(batchIdentity), Parameters.ParameterGenerationId);
            return loss == LossIdentity.MeanSquaredError
                ? kernels.MeanSquaredErrorForward(Bind(output), target, scope).Value
                : kernels.SoftmaxCrossEntropyForward(Bind(output), target, scope).Value;
        }
    }

    private (FloatTensor<TStorage> Output, OptimizedGraphForwardResult<TStorage>? Forward) Evaluate(
        WorkloadConfiguration workload,
        TensorViewBinding input,
        string batchIdentity,
        bool retainActivationCache
    )
    {
        ArgumentNullException.ThrowIfNull(workload);
        ArgumentNullException.ThrowIfNull(input);
        return Evaluate(workload, input, BatchIdentity.Parse(batchIdentity), retainActivationCache, null);
    }

    private (FloatTensor<TStorage> Output, OptimizedGraphForwardResult<TStorage>? Forward) Evaluate(
        WorkloadConfiguration workload,
        TensorViewBinding input,
        BatchIdentity batchIdentity,
        bool retainActivationCache,
        OptimizedPredictionWorkspace<TStorage>? workspace
    )
    {
        ArgumentNullException.ThrowIfNull(workload);
        ArgumentNullException.ThrowIfNull(input);
        lock (operationLock)
        {
            RequireInput(workload, input);
            KernelExecutionScope? scope = retainActivationCache
                ? new(batchIdentity, Parameters.ParameterGenerationId)
                : null;
            if (!retainActivationCache && workspace is null)
            {
                if (predictionWorkspace?.BatchSize != workload.BatchSize)
                {
                    predictionWorkspace = PreparePrediction(workload);
                }
                workspace = predictionWorkspace;
            }
            ulong before = kernels.ProjectionWitness.Completed;
            (FloatTensor<TStorage> Output, OptimizedGraphForwardResult<TStorage>? Forward) result;
            if (!retainActivationCache && injectedPredictionReuse is not null)
            {
                FloatTensor<TStorage> cached = injectedPredictionReuse;
                injectedPredictionReuse = null;
                result = (cached, null);
            }
            else
            {
                result = EvaluateGraph(workload, input, scope, workspace);
            }
            if (!retainActivationCache)
            {
                RequirePredictionExecution(before);
            }
            return result;
        }
    }

    private (FloatTensor<TStorage> Output, OptimizedGraphForwardResult<TStorage>? Forward) EvaluateGraph(
        WorkloadConfiguration workload,
        TensorViewBinding input,
        KernelExecutionScope? scope,
        OptimizedPredictionWorkspace<TStorage>? workspace
    )
    {
        bool retainActivationCache = scope is not null;
        List<KernelExecutionReceipt>? operations = retainActivationCache ? [] : null;
        ForwardOperationContext context = new(scope, operations);
        FloatTensor<TStorage> residualStream = ProjectForward(
            input,
            workspace?.InputWeight ?? computeParameters["input_projection.weight"],
            context,
            workspace?.InputProjection
        );
        OptimizedBlockActivation<TStorage>[]? blocks = retainActivationCache
            ? new OptimizedBlockActivation<TStorage>[configuration.ModelConfiguration.BlockCount]
            : null;
        for (int blockNumber = 0; blockNumber < configuration.ModelConfiguration.BlockCount; blockNumber++)
        {
            (FloatTensor<TStorage> nextResidual, OptimizedBlockActivation<TStorage>? block) = ForwardBlock(
                residualStream,
                blockNumber,
                context,
                workspace
            );
            residualStream = nextResidual;
            blocks?[blockNumber] = block!;
        }

        (FloatTensor<TStorage> normalized, RmsNormForwardCache<TStorage>? normalizationCache) = NormalizeForward(
            BindForward(residualStream, workspace),
            workspace?.FinalScale ?? computeParameters["final_normalization.normalization_scale"],
            context,
            workspace is null ? null : (workspace.FinalNormalization, workspace.FinalStatistics)
        );
        (FloatTensor<TStorage> output, DenseForwardCache<TStorage>? denseOutput) = ForwardOutput(
            normalized,
            context,
            workspace
        );
        if (!retainActivationCache)
        {
            return (output, null);
        }

        OptimizedActivationCache<TStorage> cache = new(
            engineOwnerIdentity,
            configuration,
            workload,
            scope!,
            input.BindDirect<TStorage>("Graph input"),
            output,
            blocks!,
            new OptimizedFinalActivation<TStorage>(normalizationCache!, normalized, denseOutput)
        );
        OptimizedGraphReceipt receipt = new("engine.forward", scope!, kernels.Route, operations!);
        OptimizedGraphForwardResult<TStorage> result = new(output, cache, receipt);
        return (output, result);
    }

    private (FloatTensor<TStorage> NextResidual, OptimizedBlockActivation<TStorage>? Cache) ForwardBlock(
        FloatTensor<TStorage> residualStream,
        int blockNumber,
        ForwardOperationContext context,
        OptimizedPredictionWorkspace<TStorage>? workspace
    )
    {
        PredictionBlockStorage<TStorage>? storage = workspace?.Blocks[blockNumber];
        string prefix = storage is null
            ? "blocks." + blockNumber.ToString("D8", CultureInfo.InvariantCulture) + "."
            : string.Empty;
        (FloatTensor<TStorage> normalized, RmsNormForwardCache<TStorage>? normalizationCache) = NormalizeForward(
            BindForward(residualStream, workspace),
            storage?.Scale ?? computeParameters[prefix + "normalization_scale"],
            context,
            storage is null ? null : (storage.Normalized, storage.Statistics)
        );
        FloatTensor<TStorage> up = ProjectForward(
            BindForward(normalized, workspace),
            storage?.UpWeight ?? computeParameters[prefix + "up_projection.weight"],
            context,
            storage?.Up
        );
        FloatTensor<TStorage> gate = ProjectForward(
            BindForward(normalized, workspace),
            storage?.GateWeight ?? computeParameters[prefix + "gate_projection.weight"],
            context,
            storage?.Gate
        );
        (FloatTensor<TStorage> gated, SwiGluForwardCache<TStorage>? gateCache) = GateForward(
            BindForward(up, workspace),
            BindForward(gate, workspace),
            context,
            storage?.Gated
        );
        FloatTensor<TStorage> down = ProjectForward(
            BindForward(gated, workspace),
            storage?.DownWeight ?? computeParameters[prefix + "down_projection.weight"],
            context,
            storage?.Down
        );
        FloatTensor<TStorage> residual = AddResidualForward(
            BindForward(residualStream, workspace),
            BindForward(down, workspace),
            context,
            storage?.Residual
        );
        return (
            residual,
            context.Scope is not null
                ? new OptimizedBlockActivation<TStorage>(
                    blockNumber,
                    normalizationCache!,
                    normalized,
                    up,
                    gateCache!,
                    gated
                )
                : null
        );
    }

    private (FloatTensor<TStorage> Output, DenseForwardCache<TStorage>? DenseCache) ForwardOutput(
        FloatTensor<TStorage> finalNormalized,
        ForwardOperationContext context,
        OptimizedPredictionWorkspace<TStorage>? workspace
    )
    {
        if (configuration.ModelConfiguration.OutputBias)
        {
            if (workspace is not null)
            {
                kernels.DenseForwardInto(
                    BindForward(finalNormalized, workspace),
                    workspace.OutputWeight,
                    workspace.OutputBias!,
                    workspace.Output.Values,
                    workspace.Output.Rows!
                );
                return (workspace.Output.Tensor, null);
            }
            KernelForwardExecution<FloatTensor<TStorage>, DenseForwardCache<TStorage>> dense = kernels.DenseForward(
                Bind(finalNormalized),
                computeParameters["output_projection.weight"],
                computeParameters["output_projection.bias"],
                context.Scope!
            );
            Trace(context.Receipts, dense);
            return (dense.Value, dense.Cache);
        }

        return (
            ProjectForward(
                BindForward(finalNormalized, workspace),
                workspace?.OutputWeight ?? computeParameters["output_projection.weight"],
                context,
                workspace?.Output
            ),
            null
        );
    }

    private void RequireInput(WorkloadConfiguration workload, TensorViewBinding input)
    {
        FloatTensor<TStorage> tensor = input.BindDirect<TStorage>("Graph input");
        ModelConfiguration model = configuration.ModelConfiguration;
        if (
            tensor.Shape.Rank != 2
            || tensor.Shape[0] != (ulong)workload.BatchSize
            || tensor.Shape[1] != (ulong)model.InputWidth
        )
        {
            throw new KernelException(
                KernelException.DimensionMismatch,
                "Graph input dimensions must match batch size and input width."
            );
        }

        KernelGuard.RequireFinite(tensor, "Graph input");
    }
}
