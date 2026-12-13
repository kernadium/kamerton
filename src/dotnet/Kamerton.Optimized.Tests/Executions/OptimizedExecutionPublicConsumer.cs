using System;
using System.IO;
using System.Numerics;
using System.Security.Cryptography;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Kernels;
using IOptimizerBoundedByteSource = Kamerton.Contracts.V1.OptimizerArtifacts.IOptimizerBoundedByteSource;
using NativeExecutions = Kamerton.Optimized.Runner.Executions;
using OptimizedCapabilitySnapshot = Kamerton.Optimized.Engine.Capability.OptimizedCapabilitySnapshot;
using OptimizedDTypeCapability = Kamerton.Optimized.Engine.Capability.OptimizedDTypeCapability;
using OptimizerFailure = Kamerton.Contracts.V1.OptimizerArtifacts.OptimizerException;

namespace Kamerton.Optimized.Tests.Executions;

/// <summary>Compilable as a non-friend assembly: this consumer references only the documented native API.</summary>
internal static class OptimizedExecutionPublicConsumer
{
    internal static void PredictInto<TStorage>(
        NativeExecutions.OptimizedExecution<TStorage> execution,
        WorkloadConfiguration workload,
        TensorViewBinding input,
        Span<TStorage> destination
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        using NativeExecutions.OptimizedPreparedPrediction<TStorage> prepared = execution.PreparePrediction(workload);
        prepared.PredictInto(input, BatchIdentity.Parse("ordinary_prepared_consumer"), destination);
    }

    internal static OptimizedCapabilitySnapshot Query(bool bfloat16)
    {
        OptimizedCapabilitySnapshot result = NativeExecutions.OptimizedExecution.QueryCapabilities(
            bfloat16 ? ExecutionConfigurations.BFloat16Route : ExecutionConfigurations.Float32Route
        );
        _ = result.StrictScalarSemanticsSupported;
        _ = result.RuntimeTopologyExposed;
        _ = result.VectorInstructionRoutePresent;
        _ = result.SoftwareManagedSharedMemoryRoutePresent;
        _ = (result.InstructionMechanism, result.VectorLaneCount, result.ExecutedVectorChunkCount);
        foreach (OptimizedDTypeCapability row in result.DtypeCapabilities)
        {
            _ = (row.DType, row.TypePresent, row.LibraryAccelerated, row.NativeMatrixCoreOnThisDevice);
        }

        return result;
    }

    internal static NativeExecutions.OptimizedExecutionSnapshot Restore<TStorage>(
        NativeExecutions.OptimizedExecution<TStorage> execution,
        NativeExecutions.OptimizedExecutionCheckpoint checkpoint
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        using (Stream parameters = checkpoint.OpenParameters())
        {
            if (
                !parameters.CanRead
                || parameters.CanWrite
                || checked((ulong)parameters.Length) != checkpoint.ParameterByteCount
            )
            {
                throw new InvalidOperationException(
                    "Checkpoint parameters must expose exactly their read-only saved extent."
                );
            }
        }

        return execution.LoadState(checkpoint);
    }

    internal static NativeExecutions.OptimizedExecutionStepResult<float> Run()
    {
        ModelConfiguration model = new(2, 2, 3, 1, 2, true, 1.0E-6);
        OptimizerConfiguration optimizer = new(
            OptimizerVariant.AdamW32,
            0.01,
            0.9,
            0.99,
            1.0E-8,
            0.1,
            new OptimizerVariantPayload()
        );
        byte[] bytes = "{\"parameter_seed\":\"0x0000000000000123\"}"u8.ToArray();
        AuthenticatedInitializationInput seed = AuthenticatedInitializationInput.Parse(
            bytes,
            bytes.Length,
            Convert.ToHexStringLower(SHA256.HashData(bytes))
        );
        using MemoryStream parameters = new();
        using MemoryStream state = new();
        NativeExecutions.OptimizedExecution<float> execution =
            NativeExecutions.OptimizedExecution.InitializeTraining<float>(
                model,
                ExecutionConfigurations.Float32Route,
                optimizer,
                seed,
                new OutputDeclaration(
                    "initial_parameters",
                    "kamerton:tensorpack:1.0",
                    "application/vnd.kamerton.tensorpack.v1",
                    "parameters.tensorpack"
                ),
                parameters,
                new OutputDeclaration(
                    "initial_optimizer_state_tensorpack",
                    "kamerton:tensorpack:1.0",
                    "application/vnd.kamerton.tensorpack.v1",
                    "state.tensorpack"
                ),
                state
            );
        TensorViewBinding input = TensorViewBinding.Create(
            new FloatTensor<float>([0.7F, -1.1F], new TensorShape([1, 2]))
        );
        TensorViewBinding target = TensorViewBinding.Create(
            new FloatTensor<float>([0.2F, -0.5F], new TensorShape([1, 2]))
        );
        _ = PredictAndBackward(execution, input, target);
        _ = execution.TrainStep(Workload(input, target), input, target, "native_consumer_training");
        using NativeExecutions.OptimizedExecutionCheckpoint checkpoint = execution.DumpState();
        NativeExecutions.OptimizedExecution<float> resumed = Resume<float>(
            checkpoint,
            model,
            ExecutionConfigurations.Float32Route,
            optimizer
        );
        return resumed.TrainStep(Workload(input, target), input, target, "resumed");
    }

    internal static (
        NativeExecutions.OptimizedExecutionForwardResult<TStorage> Forward,
        FloatTensor<TStorage> Prediction
    ) PredictAndBackward<TStorage>(
        NativeExecutions.OptimizedExecution<TStorage> execution,
        TensorViewBinding input,
        TensorViewBinding target
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        WorkloadConfiguration workload = Workload(input, target);
        NativeExecutions.OptimizedExecutionForwardResult<TStorage> forward = execution.Forward(
            workload,
            input,
            "native_consumer",
            target,
            true
        );
        FloatTensor<TStorage> prediction = execution.Predict(
            new WorkloadConfiguration(workload.BatchSize, null),
            input,
            "native_prediction"
        );
        _ = execution.Backward(workload, forward, target, "native_consumer");
        return (forward, prediction);
    }

    internal static NativeExecutions.OptimizedExecutionSnapshot ApplySeparate<TStorage>(
        NativeExecutions.OptimizedExecution<TStorage> execution,
        TensorViewBinding input,
        TensorViewBinding target
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        WorkloadConfiguration workload = Workload(input, target);
        NativeExecutions.OptimizedExecutionBackwardResult<TStorage> backward = execution.Backward(
            workload,
            execution.Forward(workload, input, "native-optimizer", target, true),
            target,
            "native-optimizer"
        );
        NativeExecutions.OptimizedExecutionSnapshot result = execution.ApplyOptimizer(backward);
        try
        {
            _ = execution.ApplyOptimizer(backward);
            throw new InvalidOperationException("An already applied native gradient unexpectedly remained usable.");
        }
        catch (ArgumentException)
        {
            // A non-friend caller can identify invalid native arguments without parsing message text.
        }

        return result;
    }

    internal static NativeExecutions.OptimizedExecutionSnapshot ResetOne<TStorage>(
        NativeExecutions.OptimizedExecution<TStorage> execution,
        string actionIdentitySha256,
        string? policyIdentitySha256
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        try
        {
            _ = execution.ResetNeurons([], actionIdentitySha256, policyIdentitySha256);
            throw new InvalidOperationException("An empty native reset selection unexpectedly succeeded.");
        }
        catch (OptimizerFailure)
        {
            // The existing optimizer error is publicly catchable without parsing descriptive text.
        }

        return execution.ResetNeurons([new NeuronCoordinate(0, 1)], actionIdentitySha256, policyIdentitySha256);
    }

    internal static NativeExecutions.OptimizedExecution<TStorage> Resume<TStorage>(
        NativeExecutions.OptimizedExecutionCheckpoint checkpoint,
        ModelConfiguration model,
        ExecutionConfiguration execution,
        OptimizerConfiguration optimizer
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        MemorySource parameters = Read(checkpoint.OpenParameters);
        MemorySource descriptor = Read(checkpoint.OpenOptimizerDescriptor);
        MemorySource state = Read(checkpoint.OpenOptimizerState);
        MemorySource ledger = Read(checkpoint.OpenGenerationLedger);
        return NativeExecutions.OptimizedExecution.ResumeTraining<TStorage>(
            model,
            execution,
            optimizer,
            parameters,
            checkpoint.ParameterSha256,
            descriptor,
            checkpoint.OptimizerDescriptorSha256,
            state,
            ledger,
            InitializationRecordCodec.Encode(checkpoint.InitializationRecord),
            checkpoint.LastResetEventPayload,
            checkpoint.LastResetEventSha256
        );
    }

    private static WorkloadConfiguration Workload(TensorViewBinding input, TensorViewBinding target)
    {
        return new WorkloadConfiguration(
            checked((int)input.Descriptor.Shape[0]),
            target.Descriptor.ElementDType == ElementDType.Unsigned32
                ? LossIdentity.SoftmaxCrossEntropy
                : LossIdentity.MeanSquaredError
        );
    }

    private static MemorySource Read(Func<Stream> open)
    {
        using Stream input = open();
        using MemoryStream output = new();
        input.CopyTo(output);
        return new MemorySource(output.ToArray());
    }

    private sealed class MemorySource(byte[] bytes) : IOptimizerBoundedByteSource
    {
        public ulong ByteCount => (ulong)bytes.Length;

        public Stream OpenSource()
        {
            return new MemoryStream(bytes, writable: false);
        }
    }
}
