using System;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.RunnerSupport;

namespace Kamerton.Optimized.Runner.Capability;

/// <summary>Runs a minimal two-input cycle through the engine's public library owner.</summary>
internal static class OptimizedResidentForwardObservation
{
    internal static bool Observe(ExecutionConfiguration execution)
    {
        return Observe(execution, ObserveRoute);
    }

    internal static bool Observe(ExecutionConfiguration execution, Action<ExecutionConfiguration> executeProbe)
    {
        try
        {
            executeProbe(execution);
            return true;
        }
        catch (KernelException error) when (error.Code == KernelException.SimdUnavailable)
        {
            return false;
        }
    }

    private static void ObserveRoute(ExecutionConfiguration execution)
    {
        if (execution.ComputeDtype == "fp32")
        {
            Observe<float>(execution);
        }
        else
        {
            Observe<BFloat16>(execution);
        }
    }

    private static void Observe<TStorage>(ExecutionConfiguration execution)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        OptimizedExecution<TStorage> owner = OptimizedExecution.CreateGraph<TStorage>(
            ResidentForwardProbe.Model,
            execution,
            ResidentForwardProbe.Parameters(
                static (values, dimensions) => new FloatTensor<float>(values, new TensorShape(dimensions))
            )
        );
        TensorViewBinding[] inputs = ResidentForwardProbe.Inputs(
            static (values, dimensions) =>
                TensorViewBinding.Create(
                    new FloatTensor<TStorage>(
                        Array.ConvertAll(values, static value => TStorage.CreateChecked(value)),
                        new TensorShape(dimensions)
                    )
                )
        );
        owner.ObserveResidentForwardSequence(new WorkloadConfiguration(1, null), inputs);
    }
}
