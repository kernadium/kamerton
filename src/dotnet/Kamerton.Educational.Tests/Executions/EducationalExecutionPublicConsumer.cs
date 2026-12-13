using System;
using System.IO;
using System.Security.Cryptography;
using System.Text;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Kernels;
using AuthenticatedInitializationInput = Kamerton.Contracts.V1.Configuration.AuthenticatedInitializationInput;
using EducationalCapabilitySnapshot = Kamerton.Educational.Engine.Capability.EducationalCapabilitySnapshot;
using EducationalDTypeCapability = Kamerton.Educational.Engine.Capability.EducationalDTypeCapability;
using EducationalExecution = Kamerton.Educational.Runner.Executions.EducationalExecution;
using EducationalExecutionBackwardResult = Kamerton.Educational.Runner.Executions.EducationalExecutionBackwardResult;
using EducationalExecutionCheckpoint = Kamerton.Educational.Runner.Executions.EducationalExecutionCheckpoint;
using EducationalExecutionForwardResult = Kamerton.Educational.Runner.Executions.EducationalExecutionForwardResult;
using EducationalExecutionSnapshot = Kamerton.Educational.Runner.Executions.EducationalExecutionSnapshot;
using EducationalExecutionStepResult = Kamerton.Educational.Runner.Executions.EducationalExecutionStepResult;
using ElementDType = Kamerton.Contracts.Semantics.ElementDType;
using InitializationRecordCodec = Kamerton.Contracts.V1.Configuration.InitializationRecordCodec;
using IOptimizerBoundedByteSource = Kamerton.Contracts.V1.OptimizerArtifacts.IOptimizerBoundedByteSource;
using LossIdentity = Kamerton.Contracts.V1.Configuration.LossIdentity;
using ModelConfiguration = Kamerton.Contracts.V1.Configuration.ModelConfiguration;
using NonFiniteFailure = Kamerton.DataTypes.NonFiniteException;
using OptimizerConfiguration = Kamerton.Contracts.V1.Configuration.OptimizerConfiguration;
using OptimizerFailure = Kamerton.Contracts.V1.OptimizerArtifacts.OptimizerException;
using OptimizerVariant = Kamerton.Contracts.V1.Configuration.OptimizerVariant;
using OptimizerVariantPayload = Kamerton.Contracts.V1.Configuration.OptimizerVariantPayload;
using TensorShape = Kamerton.Contracts.Semantics.TensorShape;
using WorkloadConfiguration = Kamerton.Contracts.V1.Configuration.WorkloadConfiguration;

namespace Kamerton.Educational.Tests.Executions;

/// <summary>
/// The same source compiles under a non-friend assembly identity on every ordinary test-project build.
/// </summary>
internal static class EducationalExecutionPublicConsumer
{
    internal static EducationalCapabilitySnapshot Query(bool bfloat16)
    {
        EducationalCapabilitySnapshot result = EducationalExecution.QueryCapabilities(
            bfloat16 ? EducationalExecution.BFloat16Route : EducationalExecution.Float32Route
        );
        _ = result.StrictScalarSemanticsSupported;
        _ = result.RuntimeTopologyExposed;
        _ = result.VectorInstructionRoutePresent;
        _ = result.SoftwareManagedSharedMemoryRoutePresent;
        foreach (EducationalDTypeCapability row in result.DtypeCapabilities)
        {
            _ = (row.DType, row.TypePresent, row.LibraryAccelerated, row.NativeMatrixCoreOnThisDevice);
        }

        return result;
    }

    internal static EducationalExecutionStepResult Run(bool bfloat16, bool crossEntropy)
    {
        ModelConfiguration model = Model();
        OptimizerConfiguration optimizer = Optimizer();
        EducationalExecution execution = Initialize(model, optimizer, bfloat16);
        WorkloadConfiguration workload = Workload(crossEntropy);
        (TensorView input, TensorView target) = SampleBatch(crossEntropy);
        _ = execution.Predict(new WorkloadConfiguration(1, null), input, "native-consumer-prediction");
        EducationalExecutionForwardResult forward = execution.Forward(workload, input, "native-consumer", target, true);
        _ = execution.Backward(workload, forward, target, "native-consumer");
        VerifyRefusals(execution, workload, forward, input, target);
        _ = execution.Snapshot.Parameters["input_projection.weight"].GetReadOnlyStorage<float>()[0];
        return execution.TrainStep(workload, input, target, "native-consumer-training");
    }

    internal static (
        EducationalExecution Graph,
        EducationalExecution Training,
        EducationalExecutionSnapshot Source
    ) Reload(bool bfloat16, bool crossEntropy)
    {
        ModelConfiguration model = Model();
        EducationalExecution original = Initialize(model, Optimizer(), bfloat16);
        (TensorView input, TensorView target) = SampleBatch(crossEntropy);
        EducationalExecutionSnapshot source = original
            .TrainStep(Workload(crossEntropy), input, target, "source")
            .Snapshot;
        EducationalExecution graph = EducationalExecution.CreateGraph(
            model,
            bfloat16 ? EducationalExecution.BFloat16Route : EducationalExecution.Float32Route,
            source.Parameters
        );
        using EducationalExecutionCheckpoint checkpoint = original.DumpState();
        EducationalExecution training = Resume(checkpoint, model, Optimizer(), bfloat16);
        return (graph, training, source);
    }

    internal static EducationalExecutionSnapshot ApplySeparate(
        EducationalExecution execution,
        TensorView input,
        TensorView target
    )
    {
        WorkloadConfiguration workload = Workload(target.ElementDType == ElementDType.Unsigned32);
        EducationalExecutionBackwardResult backward = execution.Backward(
            workload,
            execution.Forward(workload, input, "native-optimizer", target, true),
            target,
            "native-optimizer"
        );
        EducationalExecutionSnapshot result = execution.ApplyOptimizer(backward);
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

    internal static EducationalExecutionSnapshot ResetOne(
        EducationalExecution execution,
        string actionIdentitySha256,
        string? policyIdentitySha256
    )
    {
        try
        {
            _ = execution.ResetNeurons([], actionIdentitySha256, policyIdentitySha256);
            throw new InvalidOperationException("An empty native reset selection unexpectedly succeeded.");
        }
        catch (OptimizerFailure)
        {
            // Real non-friend callers can catch the existing optimizer refusal without parsing its message.
        }

        return execution.ResetNeurons([new NeuronCoordinate(0, 1)], actionIdentitySha256, policyIdentitySha256);
    }

    internal static EducationalExecutionSnapshot Restore(
        EducationalExecution execution,
        EducationalExecutionCheckpoint checkpoint
    )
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
                    "Native checkpoint parameter access must be bounded and read-only."
                );
            }
        }

        return execution.LoadState(checkpoint);
    }

    internal static EducationalExecutionCheckpoint DumpInMemory(EducationalExecution execution, ulong maximumByteCount)
    {
        return execution.DumpState(maximumInMemoryArtifactByteCount: maximumByteCount);
    }

    private static ModelConfiguration Model()
    {
        return new ModelConfiguration(2, 3, 2, 2, 2, true, 1.0E-6);
    }

    private static OptimizerConfiguration Optimizer()
    {
        return new OptimizerConfiguration(
            OptimizerVariant.AdamW32,
            0.01,
            0.9,
            0.99,
            1.0E-8,
            0.1,
            new OptimizerVariantPayload()
        );
    }

    private static void VerifyRefusals(
        EducationalExecution execution,
        WorkloadConfiguration workload,
        EducationalExecutionForwardResult forward,
        TensorView input,
        TensorView target
    )
    {
        try
        {
            _ = execution.Backward(workload, forward, target, "native-consumer");
            throw new InvalidOperationException("A consumed native cache unexpectedly remained usable.");
        }
        catch (OperatorException error) when (error.Code == "stale_or_missing_cache")
        {
            // Native callers classify the actual refusal without reflection or message parsing.
        }

        TensorView unsupported = TensorView.CopyFrom<uint>([0U, 0U], new TensorShape([1, 2]), ElementDType.Unsigned32);
        try
        {
            _ = execution.Predict(new WorkloadConfiguration(1, null), unsupported, "unsupported-source");
            throw new InvalidOperationException("An unsupported native source dtype unexpectedly succeeded.");
        }
        catch (OperatorException error) when (error.Code == "unsupported_source_dtype")
        {
            // Source-dtype admission remains distinguishable from stale backward authority.
        }

        TensorView nonFinite = TensorView.CopyFrom<float>(
            [float.NaN, 0.0F],
            new TensorShape([1, 2]),
            ElementDType.Binary32
        );
        try
        {
            _ = execution.Predict(new WorkloadConfiguration(1, null), nonFinite, "non-finite-source");
            throw new InvalidOperationException("A non-finite native source unexpectedly succeeded.");
        }
        catch (NonFiniteFailure error) when (error.Code == "non_finite")
        {
            // The same shared finite-validation exception is publicly catchable without a wrapper.
        }

        try
        {
            _ = input.ReadValue<uint>([0, 0]);
            throw new InvalidOperationException("A mismatched native storage read unexpectedly succeeded.");
        }
        catch (DataTypeException)
        {
            // The existing storage error is catchable without exposing mutable storage or constructors.
        }
    }

    internal static EducationalExecution Resume(
        EducationalExecutionCheckpoint checkpoint,
        ModelConfiguration model,
        OptimizerConfiguration optimizer,
        bool bfloat16
    )
    {
        MemorySource parameters = Read(checkpoint.OpenParameters);
        MemorySource descriptor = Read(checkpoint.OpenOptimizerDescriptor);
        MemorySource state = Read(checkpoint.OpenOptimizerState);
        MemorySource ledger = Read(checkpoint.OpenGenerationLedger);
        return EducationalExecution.ResumeTraining(
            model,
            bfloat16 ? EducationalExecution.BFloat16Route : EducationalExecution.Float32Route,
            optimizer,
            parameters,
            checkpoint.ParameterSha256,
            descriptor,
            descriptor.Sha256,
            state,
            ledger,
            InitializationRecordCodec.Encode(checkpoint.InitializationRecord),
            checkpoint.LastResetEventPayload,
            checkpoint.LastResetEventSha256
        );
    }

    private static EducationalExecution Initialize(
        ModelConfiguration model,
        OptimizerConfiguration optimizer,
        bool bfloat16
    )
    {
        byte[] input = Encoding.UTF8.GetBytes("{\"parameter_seed\":\"0x0000000000000123\"}");
        AuthenticatedInitializationInput seed = AuthenticatedInitializationInput.Parse(
            input,
            input.Length,
            Convert.ToHexStringLower(SHA256.HashData(input))
        );
        using MemoryStream parameters = new();
        using MemoryStream state = new();
        return EducationalExecution.InitializeTraining(
            model,
            bfloat16 ? EducationalExecution.BFloat16Route : EducationalExecution.Float32Route,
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
    }

    private static (TensorView Input, TensorView Target) SampleBatch(bool crossEntropy)
    {
        TensorView input = TensorView.CopyFrom<float>([0.25F, -0.5F], new TensorShape([1, 2]), ElementDType.Binary32);
        TensorView target = crossEntropy
            ? TensorView.CopyFrom<uint>([0U], new TensorShape([1]), ElementDType.Unsigned32)
            : TensorView.CopyFrom<float>([0.5F, -0.25F], new TensorShape([1, 2]), ElementDType.Binary32);
        return (input, target);
    }

    private static WorkloadConfiguration Workload(bool crossEntropy)
    {
        return new WorkloadConfiguration(
            1,
            crossEntropy ? LossIdentity.SoftmaxCrossEntropy : LossIdentity.MeanSquaredError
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
        internal string Sha256 => Convert.ToHexStringLower(SHA256.HashData(bytes));

        public Stream OpenSource()
        {
            return new MemoryStream(bytes, writable: false);
        }
    }
}
