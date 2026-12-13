using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Reflection;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Optimizer.State;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.Optimized.Runner.Optimizer;
using Kamerton.Optimized.Runner.Training;
using Kamerton.Optimized.Tests.Graph;
using Kamerton.Optimized.Tests.Optimizer;

namespace Kamerton.Optimized.Tests.Executions;

/// <summary>
/// Native API fixtures reusing independent graph answers, without a numerical adapter implementation.
/// </summary>
internal static class OptimizedExecutionTestContext
{
    internal static ModelConfiguration Model(bool outputBias = true)
    {
        return new ModelConfiguration(2, 2, 2, 2, 2, outputBias, 0.25);
    }

    internal static ExecutionConfiguration Execution<TStorage>()
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        return typeof(TStorage) == typeof(float)
            ? ExecutionConfigurations.Float32Route
            : ExecutionConfigurations.BFloat16Route;
    }

    internal static Dictionary<string, FloatTensor<float>> Parameters(ModelConfiguration model, bool hybrid = false)
    {
        Dictionary<string, FloatTensor<float>> parameters = [with(StringComparer.Ordinal)];
        foreach (ParameterShapeDescriptor descriptor in ParameterShapePlan.Create(model))
        {
            float[] values = hybrid
                ? OptimizedGraphTestContext.ValuesFor(descriptor)
                : OptimizedGraphKnownAnswerData.ParameterValues(descriptor);
            parameters.Add(descriptor.Name.CanonicalName, new FloatTensor<float>(values, descriptor.Shape));
        }

        return parameters;
    }

    internal static TensorViewBinding View<TStorage>(float[] values, params ulong[] dimensions)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        TStorage[] storage = Array.ConvertAll(values, static value => TStorage.CreateChecked(value));
        return TensorViewBinding.Create(new FloatTensor<TStorage>(storage, new TensorShape(dimensions)));
    }

    internal static TensorViewBinding Target<TStorage>(bool crossEntropy)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        if (!crossEntropy)
        {
            return View<TStorage>(OptimizedGraphKnownAnswerData.MeanSquaredErrorTarget, 2, 2);
        }

        OwnedTensorStorage<uint> storage = new(OptimizedGraphKnownAnswerData.ClassIndexTarget);
        return TensorViewBinding.Create(
            storage,
            TensorViewDescriptor.CreateContiguous(
                new TensorShape([2]),
                storage.Extent,
                storage.Identity,
                ElementDType.Unsigned32
            )
        );
    }

    internal static OptimizedExecution<TStorage> Training<TStorage>(bool hybrid = false)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        ModelConfiguration model = hybrid ? OptimizerFacadeTestContext.HybridModel() : Model();
        return ResumedTraining<TStorage>(
            model,
            Execution<TStorage>(),
            hybrid ? OptimizerFacadeTestContext.HybridOptimizer() : OptimizerFacadeTestContext.Optimizer(),
            Parameters(model, hybrid)
        );
    }

    internal static WorkloadConfiguration Workload(TensorViewBinding input, bool crossEntropy = false)
    {
        return new WorkloadConfiguration(
            checked((int)input.Descriptor.Shape[0]),
            crossEntropy ? LossIdentity.SoftmaxCrossEntropy : LossIdentity.MeanSquaredError
        );
    }

    internal static TensorViewBinding ForwardTarget(TensorViewBinding input, bool crossEntropy = false)
    {
        if (input.Descriptor.Shape[0] == 2)
        {
            return input.Descriptor.ElementDType == ElementDType.Binary32
                ? Target<float>(crossEntropy)
                : Target<BFloat16>(crossEntropy);
        }

        if (crossEntropy)
        {
            OwnedTensorStorage<uint> storage = new([0U]);
            return TensorViewBinding.Create(
                storage,
                TensorViewDescriptor.CreateContiguous(
                    new TensorShape([1]),
                    storage.Extent,
                    storage.Identity,
                    ElementDType.Unsigned32
                )
            );
        }

        return input.Descriptor.ElementDType == ElementDType.Binary32
            ? View<float>([0.25F, -0.5F], 1, 2)
            : View<BFloat16>([0.25F, -0.5F], 1, 2);
    }

    internal static AuthenticatedInitializationInput InitializationInput(ulong seed = 0x123UL)
    {
        byte[] bytes = AuthenticatedInitializationInput.EncodeSeed(seed);
        return AuthenticatedInitializationInput.Parse(
            bytes,
            bytes.Length,
            InitializationRecordCodec.ComputeSha256(bytes)
        );
    }

    internal static OptimizedExecution<TStorage> InitializedTraining<TStorage>(
        ModelConfiguration model,
        ExecutionConfiguration execution,
        OptimizerConfiguration optimizer,
        ulong seed = 0x123UL
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        using MemoryStream parameters = new();
        using MemoryStream state = new();
        return OptimizedExecution.InitializeTraining<TStorage>(
            model,
            execution,
            optimizer,
            InitializationInput(seed),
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

    internal static OptimizedExecution<TStorage> InitializedGraph<TStorage>(
        ModelConfiguration model,
        ExecutionConfiguration execution
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        using MemoryStream parameters = new();
        return OptimizedExecution.InitializeGraph<TStorage>(
            model,
            execution,
            InitializationInput(),
            new OutputDeclaration(
                "initial_parameters",
                "kamerton:tensorpack:1.0",
                "application/vnd.kamerton.tensorpack.v1",
                "parameters.tensorpack"
            ),
            parameters
        );
    }

    internal static InitializationRecord Initialization(ModelConfiguration model, OptimizerConfiguration optimizer)
    {
        return InitializedTraining<float>(model, Execution<float>(), optimizer).InitializationRecord!;
    }

    internal static OptimizedTrainingState<TStorage> State<TStorage>(
        ConfigurationRecord configuration,
        OptimizedParameterRegistry parameters,
        OptimizerState optimizer
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        // A retained real initialization record precedes these synthetic current-parameter checkpoint bytes.
        InitializationRecord record = InitializedTraining<TStorage>(
            configuration.ModelConfiguration,
            configuration.ExecutionConfiguration,
            configuration.OptimizerConfiguration!
        ).InitializationRecord!;
        return new OptimizedTrainingState<TStorage>(
            configuration,
            parameters,
            optimizer,
            NeuronResetGenerationLedger.CreateRoot(
                InitializationRecordCodec.ComputeSha256(InitializationRecordCodec.Encode(record))
            ),
            record
        );
    }

    internal static OptimizedExecution<TStorage> ResumedTraining<TStorage>(
        ModelConfiguration model,
        ExecutionConfiguration execution,
        OptimizerConfiguration optimizer,
        IReadOnlyDictionary<string, FloatTensor<float>> parameters
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        ConfigurationRecord configuration = ConfigurationRecord.Create(model, null, optimizer, execution);
        OptimizedParameterRegistry registry = OptimizedParameterRegistry.Create(
            configuration,
            [
                .. parameters.Select(entry => new OptimizedParameterCandidate(
                    new ParameterName(entry.Key),
                    TensorViewBinding.Create(entry.Value)
                )),
            ]
        );
        OptimizerState state = OptimizerStateFactory.Create(
            optimizer,
            ParameterShapePlan.Create(model),
            new OptimizerParameterSourceAdapter(registry)
        );
        OptimizedTrainingState<TStorage> owner = State<TStorage>(configuration, registry, state);
        using OptimizedExecutionCheckpoint checkpoint = owner.DumpCheckpoint();
        return OptimizedExecutionPublicConsumer.Resume<TStorage>(checkpoint, model, execution, optimizer);
    }

    internal static OptimizedTrainingState<TStorage> Owner<TStorage>(OptimizedExecution<TStorage> native)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        return (OptimizedTrainingState<TStorage>)
            typeof(OptimizedExecution<TStorage>)
                .GetField("training", BindingFlags.Instance | BindingFlags.NonPublic)!
                .GetValue(native)!;
    }
}
