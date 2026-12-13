using System;
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.ExceptionServices;
using System.Threading;
using System.Threading.Tasks;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Kernels.KernelSet;
using Kamerton.Optimized.Kernels.Simd;
using FloatTensor = Kamerton.Optimized.Kernels.FloatTensor<float>;

namespace Kamerton.Optimized.Engine.Graph;

/// <summary>One graph output, matching reverse authority, and route receipt.</summary>
internal sealed record OptimizedGraphForwardResult<TStorage>(
    FloatTensor<TStorage> Output,
    OptimizedActivationCache<TStorage> ActivationCache,
    OptimizedGraphReceipt Receipt
)
    where TStorage : unmanaged, IFloatingPointIeee754<TStorage>;

/// <summary>One scalar loss, input gradient, complete parameter gradients, and route receipt.</summary>
internal sealed record OptimizedGraphBackwardResult<TStorage>(
    FloatTensor Loss,
    FloatTensor<TStorage> InputGradient,
    OptimizedGradientRegistry Gradients,
    OptimizedGraphReceipt Receipt
)
    where TStorage : unmanaged, IFloatingPointIeee754<TStorage>;

/// <summary>Serialized dotnet_optimized graph operations over one immutable parameter generation.</summary>
internal sealed partial class OptimizedGraphEngine<TStorage>
    where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
{
    private readonly object engineOwnerIdentity = new();
    private readonly Lock operationLock = new();
    private readonly ConfigurationRecord configuration;
    private readonly OptimizedKernelSet<TStorage> kernels;
    private readonly Dictionary<string, TensorViewBinding> computeParameters;
    private readonly ReadOnlyMemory<float>[] primaryParameterStorage;
    private OptimizedActivationCache<TStorage>? mostRecentActivationCache;
    private FloatTensor<TStorage>? injectedPredictionReuse;
    private OptimizedPredictionWorkspace<TStorage>? predictionWorkspace;
    private readonly Func<MaterializationLimit?> queryPredictionLimit;

    internal OptimizedGraphEngine(
        ConfigurationRecord configuration,
        OptimizedParameterRegistry parameters,
        Func<MaterializationLimit?>? queryLimit = null,
        Func<TensorViewBinding, TensorViewBinding>? preparePrimary = null
    )
    {
        this.configuration = configuration ?? throw new ArgumentNullException(nameof(configuration));
        queryPredictionLimit = queryLimit ?? (() => MaterializationCapacity.HostLimit());
        Parameters = parameters ?? throw new ArgumentNullException(nameof(parameters));
        parameters.RequireBinding(configuration);
        kernels = new OptimizedKernelSet<TStorage>(configuration);
        if (configuration.OptimizerConfiguration is null)
        {
            // Weights-only construction only, never a per-training-step query.
            ParameterMaterializationBudget.RequirePrediction(
                configuration.ModelConfiguration,
                typeof(TStorage) == typeof(float) ? 0 : Unsafe.SizeOf<TStorage>(),
                (queryLimit ?? (() => MaterializationCapacity.HostLimit()))()
            );
        }
        computeParameters = new Dictionary<string, TensorViewBinding>(parameters.Count, StringComparer.Ordinal);
        primaryParameterStorage = new ReadOnlyMemory<float>[parameters.Count];
        PopulateComputeParameters(parameters, preparePrimary);
    }

    private void PopulateComputeParameters(
        OptimizedParameterRegistry parameters,
        Func<TensorViewBinding, TensorViewBinding>? preparePrimary
    )
    {
        for (int index = 0; index < parameters.Count; index++)
        {
            primaryParameterStorage[index] = parameters[index]
                .Tensor.BindDirectBinary32("Primary parameter")
                .BorrowMemory();
        }

        if (preparePrimary is null && typeof(TStorage) != typeof(float) && parameters.Count > 1)
        {
            TensorViewBinding[] prepared = new TensorViewBinding[parameters.Count];
            Exception?[] failures = new Exception?[parameters.Count];
            Parallel.For(
                0,
                parameters.Count,
                new ParallelOptions { MaxDegreeOfParallelism = ProcessorTopology.DefaultWorkerCount },
                index =>
                {
                    try
                    {
                        prepared[index] = OptimizedKernelSet<TStorage>.PreparePrimaryParameter(
                            parameters[index].Tensor
                        );
                    }
                    catch (Exception error)
                    {
                        failures[index] = error;
                    }
                }
            );
            foreach (Exception? failure in failures)
            {
                if (failure is not null)
                {
                    ExceptionDispatchInfo.Capture(failure).Throw();
                }
            }

            for (int index = 0; index < parameters.Count; index++)
            {
                computeParameters.Add(parameters[index].Name.CanonicalName, prepared[index]);
            }

            return;
        }

        Func<TensorViewBinding, TensorViewBinding> prepare = preparePrimary
            ?? OptimizedKernelSet<TStorage>.PreparePrimaryParameter;
        for (int index = 0; index < parameters.Count; index++)
        {
            computeParameters.Add(parameters[index].Name.CanonicalName, prepare(parameters[index].Tensor));
        }
    }

    internal OptimizedParameterRegistry Parameters { get; }

    /// <summary>Plants one cached return at the execution boundary; the production witness must refuse it.</summary>
    internal void InjectPredictionOutputReuseOnce(FloatTensor<TStorage> cached)
    {
        lock (operationLock)
        {
            injectedPredictionReuse = cached;
        }
    }

    private void RequirePredictionExecution(ulong before)
    {
        // GRAPH-001: one input/head projection and three projections per block.
        ulong expected = checked(2UL + (3UL * (ulong)configuration.ModelConfiguration.BlockCount));
        if (kernels.ProjectionWitness.Completed - before != expected)
        {
            throw new InvalidOperationException("Prediction did not execute every graph projection.");
        }
    }

    internal void RequireInspectionAuthority(OptimizedActivationCache<TStorage> cache, WorkloadConfiguration workload)
    {
        cache.RequireInspectionAuthority(
            engineOwnerIdentity,
            configuration,
            workload,
            Parameters.ParameterGenerationId
        );
    }

    private OptimizedGraphEngine(OptimizedGraphEngine<TStorage> source, SimdGemmWorkspace? gemmWorkspace = null)
    {
        configuration = source.configuration;
        queryPredictionLimit = source.queryPredictionLimit;
        Parameters = source.Parameters;
        computeParameters = source.computeParameters;
        primaryParameterStorage = source.primaryParameterStorage;
        kernels = new OptimizedKernelSet<TStorage>(configuration, gemmWorkspace);
    }

    internal OptimizedGraphEngine<TStorage> CreateExecution(SimdGemmWorkspace? gemmWorkspace = null)
    {
        return new OptimizedGraphEngine<TStorage>(this, gemmWorkspace);
    }

    internal void InvalidateActivationCache()
    {
        lock (operationLock)
        {
            mostRecentActivationCache?.CommitConsumption();
            mostRecentActivationCache = null;
        }
    }

    private static TensorViewBinding Bind<TValue>(FloatTensor<TValue> tensor)
        where TValue : unmanaged, IFloatingPointIeee754<TValue>
    {
        return TensorViewBinding.Create(tensor);
    }

    private static void AddGradient(
        IDictionary<string, FloatTensor> gradients,
        string canonicalName,
        FloatTensor gradient
    )
    {
        if (!gradients.TryAdd(canonicalName, gradient))
        {
            throw new ArgumentException($"Graph backward duplicated {canonicalName}.");
        }
    }

    private static void Trace<TValue>(ICollection<KernelExecutionReceipt>? receipts, KernelExecution<TValue> execution)
    {
        if (receipts is null)
        {
            return;
        }

        foreach (KernelExecutionReceipt receipt in execution.Receipts)
        {
            receipts.Add(receipt);
        }
    }

    private static void Trace<TValue, TCache>(
        ICollection<KernelExecutionReceipt>? receipts,
        KernelForwardExecution<TValue, TCache> execution
    )
    {
        receipts?.Add(execution.Receipt);
    }
}
