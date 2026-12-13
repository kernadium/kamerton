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

/// <content>Executes the matching loss and complete optimized reverse composition.</content>
internal sealed partial class OptimizedGraphEngine<TStorage>
    where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
{
    internal OptimizedGraphBackwardResult<TStorage> Backward(
        WorkloadConfiguration workload,
        OptimizedActivationCache<TStorage> activationCache,
        TensorViewBinding target,
        string batchIdentity
    )
    {
        return Backward(workload, activationCache, target, batchIdentity, static result => result);
    }

    /// <summary>Prepares the caller's result before consuming its one-use backward authority.</summary>
    internal TResult Backward<TResult>(
        WorkloadConfiguration workload,
        OptimizedActivationCache<TStorage> activationCache,
        TensorViewBinding target,
        string batchIdentity,
        Func<OptimizedGraphBackwardResult<TStorage>, TResult> projectResult
    )
    {
        ArgumentNullException.ThrowIfNull(projectResult);
        ArgumentNullException.ThrowIfNull(activationCache);
        ArgumentNullException.ThrowIfNull(target);
        ArgumentNullException.ThrowIfNull(workload);
        if (workload.LossIdentity is null)
        {
            throw new ArgumentException("Backward requires a nonnull workload loss identity.", nameof(workload));
        }
        BatchIdentity checkedBatchIdentity = BatchIdentity.Parse(batchIdentity);
        lock (operationLock)
        {
            RequireCurrentCache(workload, activationCache, checkedBatchIdentity);
            List<KernelExecutionReceipt> operations = [];
            (FloatTensor loss, FloatTensor<TStorage> outputGradient) = BackwardLoss(
                workload,
                activationCache,
                target,
                operations
            );
            Dictionary<string, FloatTensor> gradients = [with(StringComparer.Ordinal)];
            FloatTensor<TStorage> residualGradient = BackwardOutputAndFinalNormalization(
                activationCache,
                outputGradient,
                operations,
                gradients
            );
            for (int index = activationCache.Blocks.Count - 1; index >= 0; index--)
            {
                residualGradient = BackwardBlock(
                    activationCache.Blocks[index],
                    residualGradient,
                    activationCache.Scope,
                    operations,
                    gradients
                );
            }

            KernelExecution<ProjectionBackwardResult<TStorage>> inputProjection = kernels.ProjectionBackward(
                Bind(activationCache.Input),
                computeParameters["input_projection.weight"],
                Bind(residualGradient),
                activationCache.Scope
            );
            Trace(operations, inputProjection);
            AddGradient(gradients, "input_projection.weight", inputProjection.Value.WeightGradient);
            OptimizedGradientRegistry registry = OptimizedGradientRegistry.CreateFromValidated(Parameters, gradients);
            OptimizedGraphReceipt receipt = new("engine.backward", activationCache.Scope, kernels.Route, operations);
            OptimizedGraphBackwardResult<TStorage> result = new(
                loss,
                inputProjection.Value.InputGradient,
                registry,
                receipt
            );
            TResult projected = projectResult(result);
            activationCache.CommitConsumption();
            mostRecentActivationCache = null;
            return projected;
        }
    }

    private (FloatTensor Loss, FloatTensor<TStorage> OutputGradient) BackwardLoss(
        WorkloadConfiguration workload,
        OptimizedActivationCache<TStorage> cache,
        TensorViewBinding target,
        ICollection<KernelExecutionReceipt> operations
    )
    {
        TensorViewBinding unitGradient = Bind(FloatTensor.Scalar(1.0F));
        if (workload.LossIdentity == LossIdentity.MeanSquaredError)
        {
            KernelForwardExecution<FloatTensor, MeanSquaredErrorForwardCache<TStorage>> forward =
                kernels.MeanSquaredErrorForward(Bind(cache.Output), target, cache.Scope);
            Trace(operations, forward);
            KernelExecution<FloatTensor<TStorage>> backward = kernels.MeanSquaredErrorBackward(
                forward.Cache,
                unitGradient,
                cache.Scope
            );
            Trace(operations, backward);
            return (forward.Value, backward.Value);
        }

        KernelForwardExecution<FloatTensor, SoftmaxCrossEntropyForwardCache> softmax =
            kernels.SoftmaxCrossEntropyForward(Bind(cache.Output), target, cache.Scope);
        Trace(operations, softmax);
        KernelExecution<FloatTensor<TStorage>> softmaxBackward = kernels.SoftmaxCrossEntropyBackward(
            softmax.Cache,
            unitGradient,
            cache.Scope
        );
        Trace(operations, softmaxBackward);
        return (softmax.Value, softmaxBackward.Value);
    }

    private FloatTensor<TStorage> BackwardOutputAndFinalNormalization(
        OptimizedActivationCache<TStorage> cache,
        FloatTensor<TStorage> outputGradient,
        ICollection<KernelExecutionReceipt> operations,
        IDictionary<string, FloatTensor> gradients
    )
    {
        FloatTensor<TStorage> normalizedGradient;
        if (configuration.ModelConfiguration.OutputBias)
        {
            DenseForwardCache<TStorage> denseCache = cache.FinalActivation.DenseOutput
                ?? throw new KernelException(
                    KernelException.StaleOrMissingCache,
                    "Biased output projection is missing its forward cache."
                );
            KernelExecution<DenseBackwardResult<TStorage>> output = kernels.DenseBackward(
                denseCache,
                Bind(outputGradient),
                cache.Scope
            );
            Trace(operations, output);
            normalizedGradient = output.Value.InputGradient;
            AddGradient(gradients, "output_projection.weight", output.Value.WeightGradient);
            AddGradient(gradients, "output_projection.bias", output.Value.BiasGradient);
        }
        else
        {
            KernelExecution<ProjectionBackwardResult<TStorage>> output = kernels.ProjectionBackward(
                Bind(cache.FinalActivation.Normalized),
                computeParameters["output_projection.weight"],
                Bind(outputGradient),
                cache.Scope
            );
            Trace(operations, output);
            normalizedGradient = output.Value.InputGradient;
            AddGradient(gradients, "output_projection.weight", output.Value.WeightGradient);
        }

        KernelExecution<RmsNormBackwardResult<TStorage>> normalization = kernels.RmsNormBackward(
            cache.FinalActivation.Normalization,
            Bind(normalizedGradient),
            cache.Scope
        );
        Trace(operations, normalization);
        AddGradient(
            gradients,
            "final_normalization.normalization_scale",
            normalization.Value.NormalizationScaleGradient
        );
        return normalization.Value.InputGradient;
    }

    private FloatTensor<TStorage> BackwardBlock(
        OptimizedBlockActivation<TStorage> block,
        FloatTensor<TStorage> residualGradient,
        KernelExecutionScope scope,
        ICollection<KernelExecutionReceipt> operations,
        IDictionary<string, FloatTensor> gradients
    )
    {
        string prefix = "blocks." + block.BlockNumber.ToString("D8", CultureInfo.InvariantCulture) + ".";
        KernelExecution<ResidualBackwardResult<TStorage>> residual = kernels.ResidualBackward(
            Bind(residualGradient),
            scope
        );
        Trace(operations, residual);
        KernelExecution<ProjectionBackwardResult<TStorage>> down = kernels.ProjectionBackward(
            Bind(block.GatedActivation),
            computeParameters[prefix + "down_projection.weight"],
            Bind(residual.Value.DownProjectionGradient),
            scope
        );
        Trace(operations, down);
        KernelExecution<SwiGluBackwardResult<TStorage>> gated = kernels.SwiGluBackward(
            block.SwiGlu,
            Bind(down.Value.InputGradient),
            scope
        );
        Trace(operations, gated);
        KernelExecution<ProjectionBackwardResult<TStorage>> up = kernels.ProjectionBackward(
            Bind(block.Normalized),
            computeParameters[prefix + "up_projection.weight"],
            Bind(gated.Value.UpProjectionGradient),
            scope
        );
        Trace(operations, up);
        KernelExecution<ProjectionBackwardResult<TStorage>> gate = kernels.ProjectionBackward(
            Bind(block.Normalized),
            computeParameters[prefix + "gate_projection.weight"],
            Bind(gated.Value.GateGradient),
            scope
        );
        Trace(operations, gate);
        KernelExecution<FloatTensor<TStorage>> normalizedGradient = kernels.ResidualForward(
            Bind(up.Value.InputGradient),
            Bind(gate.Value.InputGradient),
            scope
        );
        Trace(operations, normalizedGradient);
        KernelExecution<RmsNormBackwardResult<TStorage>> normalization = kernels.RmsNormBackward(
            block.Normalization,
            Bind(normalizedGradient.Value),
            scope
        );
        Trace(operations, normalization);
        KernelExecution<FloatTensor<TStorage>> nextResidualGradient = kernels.ResidualForward(
            Bind(residual.Value.ResidualStreamGradient),
            Bind(normalization.Value.InputGradient),
            scope
        );
        Trace(operations, nextResidualGradient);
        AddGradient(gradients, prefix + "normalization_scale", normalization.Value.NormalizationScaleGradient);
        AddGradient(gradients, prefix + "up_projection.weight", up.Value.WeightGradient);
        AddGradient(gradients, prefix + "gate_projection.weight", gate.Value.WeightGradient);
        AddGradient(gradients, prefix + "down_projection.weight", down.Value.WeightGradient);
        return nextResidualGradient.Value;
    }

    private void RequireCurrentCache(
        WorkloadConfiguration workload,
        OptimizedActivationCache<TStorage> activationCache,
        BatchIdentity batchIdentity
    )
    {
        if (!ReferenceEquals(activationCache, mostRecentActivationCache))
        {
            throw new KernelException(
                KernelException.StaleOrMissingCache,
                "Backward requires the engine's most recent forward cache."
            );
        }

        activationCache.RequireAuthority(
            engineOwnerIdentity,
            configuration,
            workload,
            batchIdentity,
            Parameters.ParameterGenerationId
        );
    }
}
