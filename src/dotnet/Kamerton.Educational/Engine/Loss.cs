using System;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine.Graph;
using Kamerton.Educational.Kernels;
using Kamerton.Educational.Kernels.MeanSquaredError;
using Kamerton.Educational.Kernels.NumericKernel;
using Kamerton.Educational.Kernels.SoftmaxCrossEntropy;
using DataTypeOperations = Kamerton.DataTypes.DataTypeOperations;

namespace Kamerton.Educational.Engine;

/// <summary>The two admitted losses as a closed family with their own evaluation behavior.</summary>
internal closed class Loss
{
    private Loss(LossIdentity identity)
    {
        Identity = identity;
    }

    internal LossIdentity Identity { get; }

    internal static Loss From(WorkloadConfiguration workload)
    {
        ArgumentNullException.ThrowIfNull(workload);
        LossIdentity identity = workload.LossIdentity
            ?? throw new ArgumentException(
                "Loss evaluation requires a nonnull workload loss identity.",
                nameof(workload)
            );
        return identity switch
        {
            LossIdentity.MeanSquaredError => MeanSquaredError.Instance,
            LossIdentity.SoftmaxCrossEntropy => SoftmaxCrossEntropy.Instance,
            _ => throw new ArgumentOutOfRangeException(
                nameof(workload),
                "Loss identity is outside the closed graph set."
            ),
        };
    }

    internal static void RequireTarget(
        ModelConfiguration configuration,
        WorkloadConfiguration workload,
        TensorView target
    )
    {
        ArgumentNullException.ThrowIfNull(target);
        From(workload).AdmitTarget(configuration, workload, target);
    }

    internal abstract void AdmitTarget(
        ModelConfiguration configuration,
        WorkloadConfiguration workload,
        TensorView target
    );

    internal abstract TensorView Forward(
        TensorView output,
        TensorView target,
        ValidatedExecutionConfiguration execution
    );

    internal abstract GraphLossBackwardResult Evaluate(
        TensorView output,
        TensorView target,
        ValidatedExecutionConfiguration execution,
        bool capturePerSampleLosses = false
    );

    private static TensorView UnitGradient()
    {
        return TensorView.AdmitContiguous([1.0F], new TensorShape([]), ElementDType.Binary32);
    }

    private sealed class MeanSquaredError() : Loss(LossIdentity.MeanSquaredError)
    {
        internal static MeanSquaredError Instance { get; } = new();

        internal override void AdmitTarget(
            ModelConfiguration configuration,
            WorkloadConfiguration workload,
            TensorView target
        )
        {
            NumericKernelTensor.RequireRank(target, 2, "Graph mean-squared-error target");
            if (target.Shape[0] != (ulong)workload.BatchSize || target.Shape[1] != (ulong)configuration.OutputWidth)
            {
                throw new OperatorException(
                    OperatorException.ShapeMismatch,
                    "Graph mean-squared-error target shape does not match the configuration."
                );
            }

            RequireFiniteBinary32Target(target);
        }

        private static void RequireFiniteBinary32Target(TensorView target)
        {
            if (target.ElementDType != ElementDType.Binary32)
            {
                throw new OperatorException(
                    OperatorException.UnsupportedSourceDType,
                    "Graph mean-squared-error target must use fp32 source storage."
                );
            }

            ReadOnlySpan<float> storage = target.GetReadOnlyStorage<float>();
            Span<ulong> indices = stackalloc ulong[2];
            for (ulong row = 0; row < target.Shape[0]; row++)
            {
                indices[0] = row;
                for (ulong column = 0; column < target.Shape[1]; column++)
                {
                    indices[1] = column;
                    DataTypeOperations.ValidateFinite(
                        storage[target.GetStorageIndex(indices)],
                        "Graph mean-squared-error target"
                    );
                }
            }
        }

        internal override TensorView Forward(
            TensorView output,
            TensorView target,
            ValidatedExecutionConfiguration execution
        )
        {
            return MeanSquaredErrorForward.Execute(output, DTypeConversion.Execute(target, execution), execution);
        }

        internal override GraphLossBackwardResult Evaluate(
            TensorView output,
            TensorView target,
            ValidatedExecutionConfiguration execution,
            bool capturePerSampleLosses
        )
        {
            TensorView lossGradient = UnitGradient();
            TensorView computeTarget = DTypeConversion.Execute(target, execution);
            (TensorView loss, TensorView? perSampleLosses) = MeanSquaredErrorForward.ExecuteWithDiagnostics(
                output,
                computeTarget,
                execution,
                capturePerSampleLosses
            );
            TensorView outputGradient = MeanSquaredErrorBackward.Execute(
                output,
                computeTarget,
                lossGradient,
                execution
            );
            return new GraphLossBackwardResult(loss, outputGradient, perSampleLosses);
        }
    }

    private sealed class SoftmaxCrossEntropy() : Loss(LossIdentity.SoftmaxCrossEntropy)
    {
        internal static SoftmaxCrossEntropy Instance { get; } = new();

        internal override void AdmitTarget(
            ModelConfiguration configuration,
            WorkloadConfiguration workload,
            TensorView target
        )
        {
            NumericKernelTensor.RequireRank(target, 1, "Graph softmax-cross-entropy target");
            if (target.Shape[0] != (ulong)workload.BatchSize || target.ElementDType != ElementDType.Unsigned32)
            {
                throw new OperatorException(
                    OperatorException.DimensionMismatch,
                    "Graph class-index target does not match the configured batch and dtype."
                );
            }

            ReadOnlySpan<uint> storage = target.GetReadOnlyStorage<uint>();
            Span<ulong> index = stackalloc ulong[1];
            for (ulong row = 0; row < target.Shape[0]; row++)
            {
                index[0] = row;
                if ((ulong)storage[target.GetStorageIndex(index)] >= (ulong)configuration.OutputWidth)
                {
                    throw new OperatorException(
                        OperatorException.ClassIndexOutOfRange,
                        "Graph class index is outside the configured output width."
                    );
                }
            }
        }

        internal override TensorView Forward(
            TensorView output,
            TensorView target,
            ValidatedExecutionConfiguration execution
        )
        {
            return SoftmaxCrossEntropyForward.Execute(output, target, execution).Loss;
        }

        internal override GraphLossBackwardResult Evaluate(
            TensorView output,
            TensorView target,
            ValidatedExecutionConfiguration execution,
            bool capturePerSampleLosses
        )
        {
            TensorView lossGradient = UnitGradient();
            SoftmaxCrossEntropyForwardResult forward = SoftmaxCrossEntropyForward.Execute(
                output,
                target,
                execution,
                capturePerSampleLosses
            );
            TensorView gradient = SoftmaxCrossEntropyBackward.Execute(
                forward.SoftmaxProbability,
                target,
                lossGradient,
                execution
            );
            return new GraphLossBackwardResult(forward.Loss, gradient, forward.PerSampleLosses);
        }
    }
}
