using System.IO;
using System.Linq;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Optimizer.State;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Optimizer;
using Kamerton.Educational.Runner.Training;
using Kamerton.Educational.Tests.Neurons.ResetOperations;

namespace Kamerton.Educational.Tests.Executions;

internal static class EducationalExecutionTestContext
{
    internal static ModelConfiguration Model(bool outputBias = true)
    {
        return new ModelConfiguration(2, 3, 2, 2, 2, outputBias, 1.0E-6);
    }

    internal static OptimizerConfiguration Optimizer(bool hybrid = false)
    {
        return new OptimizerConfiguration(
            hybrid ? OptimizerVariant.HybridBlockwiseAdamW8Bit : OptimizerVariant.AdamW32,
            0.01,
            0.9,
            0.99,
            1.0E-8,
            0.1,
            new OptimizerVariantPayload()
        );
    }

    internal static ExecutionConfiguration Execution(bool bfloat16)
    {
        return bfloat16 ? EducationalExecution.BFloat16Route : EducationalExecution.Float32Route;
    }

    internal static ValidatedExecutionConfiguration Profile(bool bfloat16)
    {
        return new ValidatedExecutionConfiguration(
            bfloat16 ? EducationalExecutionProfile.Bfloat16Conformance : EducationalExecutionProfile.Fp32Diagnostic
        );
    }

    internal static TensorView Values(float[] values, params ulong[] dimensions)
    {
        return TensorView.CopyFrom<float>(values, new TensorShape(dimensions), ElementDType.Binary32);
    }

    internal static TensorView Input()
    {
        return Values([0.25F, -0.5F], 1, 2);
    }

    internal static TensorView Target(bool crossEntropy)
    {
        return crossEntropy
            ? TensorView.CopyFrom<uint>([0U], new TensorShape([1]), ElementDType.Unsigned32)
            : Values([0.5F, -0.25F], 1, 2);
    }

    internal static EducationalExecution Training(bool bfloat16 = false, bool hybrid = false)
    {
        return InitializedTraining(Model(), Execution(bfloat16), Optimizer(hybrid));
    }

    internal static (ModelConfiguration Model, EducationalExecution Source) CreateTrainedAndResetCheckpointSource(
        bool bfloat16,
        bool crossEntropy,
        bool hybrid
    )
    {
        // The hybrid route needs a 64-by-64 weight matrix to exercise the q8 block path.
        ModelConfiguration model = new(2, hybrid ? 64 : 3, hybrid ? 64 : 2, 1, 2, true, 1.0E-6);
        EducationalExecution source = InitializedTraining(model, Execution(bfloat16), Optimizer(hybrid));
        _ = source.TrainStep(Workload(crossEntropy), Input(), Target(crossEntropy), "warmup");
        _ = source.ResetNeurons([new NeuronCoordinate(0, 1)], NeuronResetOperationTestData.ActionIdentity);
        return (model, source);
    }

    internal static EducationalExecution ResumedTraining(
        ModelConfiguration model,
        bool bfloat16,
        OptimizerConfiguration optimizer,
        System.Collections.Generic.Dictionary<string, TensorView> parameters
    )
    {
        ParameterRegistry registry = Parameters(
            EducationalExecution.CreateGraph(model, Execution(false), parameters).Snapshot
        );
        EducationalTrainingState state = State(Configuration(model, optimizer, bfloat16), registry);
        using EducationalExecutionCheckpoint checkpoint = state.DumpCheckpoint();
        return EducationalExecutionPublicConsumer.Resume(checkpoint, model, optimizer, bfloat16);
    }

    internal static WorkloadConfiguration Workload(bool crossEntropy = false)
    {
        return new WorkloadConfiguration(
            1,
            crossEntropy ? LossIdentity.SoftmaxCrossEntropy : LossIdentity.MeanSquaredError
        );
    }

    internal static WorkloadConfiguration PredictionWorkload()
    {
        return new WorkloadConfiguration(1, null);
    }

    internal static EducationalExecution InitializedGraph(
        ModelConfiguration model,
        ExecutionConfiguration execution,
        ulong parameterSeed = 0x123UL
    )
    {
        using MemoryStream parameters = new();
        return EducationalExecution.InitializeGraph(
            model,
            execution,
            InitializationInput(parameterSeed),
            ParameterOutput,
            parameters
        );
    }

    internal static EducationalExecution InitializedTraining(
        ModelConfiguration model,
        ExecutionConfiguration execution,
        OptimizerConfiguration optimizer,
        ulong parameterSeed = 0x123UL
    )
    {
        using MemoryStream parameters = new();
        using MemoryStream state = new();
        return EducationalExecution.InitializeTraining(
            model,
            execution,
            optimizer,
            InitializationInput(parameterSeed),
            ParameterOutput,
            parameters,
            StateOutput,
            state
        );
    }

    internal static AuthenticatedInitializationInput InitializationInput(ulong parameterSeed = 0x123UL)
    {
        byte[] bytes = AuthenticatedInitializationInput.EncodeSeed(parameterSeed);
        return AuthenticatedInitializationInput.Parse(
            bytes,
            bytes.Length,
            InitializationRecordCodec.ComputeSha256(bytes)
        );
    }

    internal static OutputDeclaration ParameterOutput =>
        new(
            "initial_parameters",
            "kamerton:tensorpack:1.0",
            "application/vnd.kamerton.tensorpack.v1",
            "parameters.tensorpack"
        );

    internal static OutputDeclaration StateOutput =>
        new(
            "initial_optimizer_state_tensorpack",
            "kamerton:tensorpack:1.0",
            "application/vnd.kamerton.tensorpack.v1",
            "optimizer.tensorpack"
        );

    internal static ParameterRegistry Parameters(EducationalExecutionSnapshot snapshot)
    {
        return ParameterRegistry
            .CreateUpdated([
                .. snapshot.Parameters.Select(entry => new ParameterRegistryEntry(
                    new ParameterName(entry.Key),
                    entry.Value
                )),
            ])
            .RestoreGeneration(snapshot.ParameterGenerationId);
    }

    internal static AdmittedConfiguration Configuration(
        ModelConfiguration model,
        OptimizerConfiguration optimizer,
        bool bfloat16
    )
    {
        ExecutionConfiguration route = Execution(bfloat16);
        NumericDtype dtype = bfloat16 ? NumericDtype.Bfloat16 : NumericDtype.Float32;
        EngineNeutralExecutionConfiguration identity = new(
            route.EngineId,
            route.BackendId,
            route.ProviderId,
            route.ConfigurationId,
            route.TargetId,
            route.DeviceId,
            NumericDtype.Float32,
            dtype,
            NumericDtype.Float32,
            dtype,
            route.MaterializationPermission
        );
        byte[] payload = ConfigurationCodec.Serialize(
            new ConfigurationRecord(AdmittedConfiguration.ContractId, model, null, optimizer, identity)
        );
        return AdmittedConfiguration.Admit(payload, payload.Length, ConfigurationCodec.ComputeSha256(payload));
    }

    internal static EducationalTrainingState State(AdmittedConfiguration configuration, ParameterRegistry parameters)
    {
        ParameterShapePlan plan = ParameterShapePlan.Create(configuration.ModelConfiguration);
        OptimizerState optimizer = OptimizerStateFactory.Create(
            configuration.OptimizerConfiguration!,
            plan,
            new OptimizerParameterSourceAdapter(parameters)
        );
        // A real retained initialization record precedes these synthetic current-parameter checkpoint bytes.
        InitializationRecord record = InitializedTraining(
            configuration.ModelConfiguration,
            Execution(false),
            configuration.OptimizerConfiguration!
        ).InitializationRecord!;
        return new EducationalTrainingState(
            configuration,
            parameters,
            optimizer,
            NeuronResetGenerationLedger.CreateRoot(
                InitializationRecordCodec.ComputeSha256(InitializationRecordCodec.Encode(record))
            ),
            record
        );
    }
}
