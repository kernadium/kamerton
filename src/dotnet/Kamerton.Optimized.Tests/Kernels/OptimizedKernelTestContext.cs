using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Kernels.Kernel;
using OptimizedKernelSet = Kamerton.Optimized.Kernels.KernelSet.OptimizedKernelSet<float>;

namespace Kamerton.Optimized.Tests.Kernels;

/// <summary>Minimal authenticated dotnet_optimized configuration and input builders for kernel tests.</summary>
internal static class OptimizedKernelTestContext
{
    internal const string DefaultParameterGenerationIdentity =
        "0000000000000000000000000000000000000000000000000000000000000007";

    internal static OptimizedKernelSet CreateKernelSet()
    {
        return new OptimizedKernelSet(CreateConfiguration());
    }

    internal static ConfigurationRecord CreateConfiguration(
        LossIdentity lossIdentity = LossIdentity.MeanSquaredError,
        bool outputBias = false,
        int batchSize = 1,
        double rmsEpsilon = 1.0E-6,
        int blockCount = 1,
        int intermediateWidth = 4
    )
    {
        ModelConfiguration model = new(2, 2, intermediateWidth, blockCount, 2, outputBias, rmsEpsilon);
        ConfigurationCandidate candidate = new(
            ConfigurationRecord.ContractId,
            model,
            new WorkloadConfiguration(batchSize, lossIdentity),
            OptimizerConfiguration: null,
            Execution()
        );
        return ConfigurationValidator.Validate(candidate);
    }

    internal static ConfigurationRecord CreateTrainingConfiguration(
        ModelConfiguration model,
        OptimizerConfiguration optimizer,
        WorkloadConfiguration? workload = null
    )
    {
        return ConfigurationValidator.Validate(
            new ConfigurationCandidate(ConfigurationRecord.ContractId, model, workload, optimizer, Execution())
        );
    }

    internal static WorkloadConfiguration Workload(
        LossIdentity? lossIdentity = LossIdentity.MeanSquaredError,
        int batchSize = 1
    )
    {
        return new WorkloadConfiguration(batchSize, lossIdentity);
    }

    internal static TensorViewBinding ContiguousView(float[] values, ulong[] dimensions)
    {
        OwnedTensorStorage<float> storage = OwnedTensorStorage<float>.TakeOwnership(values);
        TensorViewDescriptor descriptor = TensorViewDescriptor.CreateContiguous(
            new TensorShape(dimensions),
            storage.Extent,
            storage.Identity,
            ElementDType.Binary32
        );
        return TensorViewBinding.Create(storage, descriptor);
    }

    internal static TensorViewBinding ContiguousClassIndex(uint[] values, ulong[] dimensions)
    {
        OwnedTensorStorage<uint> storage = OwnedTensorStorage<uint>.TakeOwnership(values);
        TensorViewDescriptor descriptor = TensorViewDescriptor.CreateContiguous(
            new TensorShape(dimensions),
            storage.Extent,
            storage.Identity,
            ElementDType.Unsigned32
        );
        return TensorViewBinding.Create(storage, descriptor);
    }

    internal static KernelExecutionScope Scope(
        string batchIdentity = "batch_0001",
        string parameterGenerationIdentity = DefaultParameterGenerationIdentity
    )
    {
        return new KernelExecutionScope(
            BatchIdentity.Parse(batchIdentity),
            ParameterGenerationId.Parse(parameterGenerationIdentity)
        );
    }

    internal static ExecutionConfiguration Execution()
    {
        return new ExecutionConfiguration(
            "dotnet_optimized",
            "cpu_simd",
            "project_owned_simd",
            "dotnet_optimized_cpu_simd_fp32",
            "cpu",
            "host_cpu",
            "fp32",
            "fp32",
            "fp32",
            "fp32",
            "forbid"
        );
    }
}
