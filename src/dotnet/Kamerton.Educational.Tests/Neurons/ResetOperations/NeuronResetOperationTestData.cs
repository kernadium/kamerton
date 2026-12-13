using System;
using System.Collections.Generic;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Optimizer;
using Kamerton.Educational.Optimizer.AdamW;
using Kamerton.Educational.Optimizer.Q8;
using Kamerton.Educational.Optimizer.State;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Optimizer;
using Kamerton.Educational.Tests.Executions;
using Kamerton.Educational.Tests.Parameter.Registry;
using Kamerton.OptimizerSupport;

namespace Kamerton.Educational.Tests.Neurons.ResetOperations;

internal static class NeuronResetOperationTestData
{
    internal const ulong UpdateCount = 73;
    internal const string InitializationIdentity = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    internal const string ActionIdentity = "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc";
    internal const string PolicyIdentity = "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd";

    internal static NeuronResetOperationFixture Create(
        OptimizerVariant variant,
        int modelDim,
        int intermediateDim,
        IReadOnlyList<NeuronCoordinate> coordinates,
        bool seedPriorFirstGeneration = true,
        bool seedOffEncoderImageQ8Block = false
    )
    {
        ModelConfiguration model = new(
            inputWidth: modelDim,
            modelWidth: modelDim,
            intermediateWidth: intermediateDim,
            blockCount: 1,
            outputWidth: 2,
            outputBias: false,
            rmsEpsilon: 1.0E-6
        );
        OptimizerConfiguration optimizer = new(
            variant,
            learningRate: 0.01,
            betaOne: 0.9,
            betaTwo: 0.999,
            optimizerEpsilon: 1.0E-8,
            weightDecay: 0.1,
            new OptimizerVariantPayload()
        );
        AdmittedConfiguration configuration = Admit(model, optimizer);
        ParameterShapePlan plan = ParameterShapePlan.Create(model);
        CandidateFixture candidates = ParameterRegistryTestData.Candidates(model);
        ParameterRegistry parameters = ParameterRegistry.CreateInitial(model, candidates.Candidates);
        OptimizerParameterSourceAdapter source = new(parameters);
        OptimizerState state = SeedNonfreshState(plan, optimizer, source, variant, seedOffEncoderImageQ8Block);
        InitializationRecord initializationRecord = EducationalExecutionTestContext
            .InitializedTraining(model, EducationalExecution.Float32Route, optimizer)
            .InitializationRecord!;
        string initializationIdentity = InitializationRecordCodec.ComputeSha256(
            InitializationRecordCodec.Encode(initializationRecord)
        );
        NeuronResetGenerationLedger ledger = NeuronResetGenerationLedger.CreateRoot(initializationIdentity);
        if (seedPriorFirstGeneration)
        {
            ledger = ledger.Advance(plan, [coordinates[0]]);
        }

        byte[] ledgerPayload = NeuronResetGenerationLedgerCodec.Encode(plan, ledger);
        NeuronResetRequest request = new(
            source,
            state,
            new ResetConfigurationInput(
                NeuronResetMaterialContract.ConfigurationIdentity,
                configuration.ConfigurationSha256,
                ((IOptimizerParameterSource)source).GenerationId,
                "0x0000000000000123"
            ),
            new ResetActionInput(
                coordinates,
                ActionIdentity,
                PolicyIdentity,
                NeuronResetMaterialContract.PrngSemanticsId
            ),
            new ResetLedgerInput(
                ledgerPayload,
                NeuronResetGenerationLedgerCodec.Hash(ledgerPayload),
                initializationIdentity
            )
        );
        return new NeuronResetOperationFixture(
            configuration,
            plan,
            optimizer,
            parameters,
            state,
            request,
            new DeterministicNeuronResetMaterialProvider(plan),
            ledgerPayload,
            initializationRecord
        );
    }

    internal static NeuronResetCandidate Apply(NeuronResetOperationFixture fixture)
    {
        return NeuronResetOperation.Apply(
            fixture.Plan,
            fixture.Optimizer,
            fixture.Configuration.ConfigurationSha256,
            fixture.Request,
            fixture.Provider,
            new OptimizerParameterUpdateTransactionAdapter(fixture.Parameters)
        );
    }

    internal static float[] SliceValues(NeuronResetSelection selection, ResetTestSliceKind kind, int length)
    {
        float[] values = new float[length];
        int kindOffset = kind switch
        {
            ResetTestSliceKind.Up => 100,
            ResetTestSliceKind.Gate => -200,
            ResetTestSliceKind.Down => 300,
            _ => throw new ArgumentOutOfRangeException(nameof(kind)),
        };
        for (int index = 0; index < values.Length; index++)
        {
            values[index] =
                kindOffset + (10 * selection.IntermediateIndex) + selection.ResetGeneration + (index * 0.25F);
        }

        return values;
    }

    private static AdmittedConfiguration Admit(ModelConfiguration model, OptimizerConfiguration optimizer)
    {
        EngineNeutralExecutionConfiguration execution = new(
            "csharp_dotnet",
            "cpu_scalar",
            "managed",
            "neuron_reset_test",
            "x86_64",
            "cpu",
            NumericDtype.Float32,
            NumericDtype.Float32,
            NumericDtype.Float32,
            NumericDtype.Float32,
            "none"
        );
        ConfigurationRecord record = new(
            AdmittedConfiguration.ContractId,
            model,
            new WorkloadConfiguration(1, LossIdentity.MeanSquaredError),
            optimizer,
            execution
        );
        byte[] payload = ConfigurationCodec.Serialize(record);
        return AdmittedConfiguration.Admit(payload, payload.Length, ConfigurationCodec.ComputeSha256(payload));
    }

    private static OptimizerState SeedNonfreshState(
        ParameterShapePlan plan,
        OptimizerConfiguration optimizer,
        IOptimizerParameterSource source,
        OptimizerVariant variant,
        bool seedOffEncoderImageQ8Block
    )
    {
        OptimizerState fresh = OptimizerStateFactory.Create(optimizer, plan, source);
        OptimizerParameterMomentState[] entries = CreateMomentEntries(plan, variant, seedOffEncoderImageQ8Block);
        OptimizerStatePayload payload = variant switch
        {
            OptimizerVariant.AdamW32 => AdamWVariant.From(OptimizerVariant.AdamW32).CreatePayload(plan, entries),
            OptimizerVariant.HybridBlockwiseAdamW8Bit => AdamWVariant
                .From(OptimizerVariant.HybridBlockwiseAdamW8Bit)
                .CreatePayload(plan, entries),
            _ => throw new ArgumentOutOfRangeException(nameof(variant)),
        };
        return OptimizerState.CreateAuthenticated(payload, CreateCohortAges(plan), fresh.ParameterGenerationId);
    }

    private static OptimizerParameterMomentState[] CreateMomentEntries(
        ParameterShapePlan plan,
        OptimizerVariant variant,
        bool seedOffEncoderImageQ8Block
    )
    {
        OptimizerParameterMomentState[] entries = new OptimizerParameterMomentState[plan.Count];
        for (int parameterIndex = 0; parameterIndex < entries.Length; parameterIndex++)
        {
            ParameterShapeDescriptor descriptor = plan[parameterIndex];
            int length = checked((int)descriptor.Shape.ElementCount);
            float[] first = new float[length];
            float[] second = new float[length];
            for (int valueIndex = 0; valueIndex < length; valueIndex++)
            {
                first[valueIndex] = ((valueIndex % 17) - 8) * 0.03125F;
                second[valueIndex] = ((valueIndex % 13) + 1) * 0.0009765625F;
            }

            if (
                descriptor.GraphRole == GraphParameterRole.BlockDownProjectionWeight
                && length >= checked((int)OptimizerParameterSemantics.BlockwiseQ8BlockSize)
            )
            {
                // Mutation-sensitive: two selected columns own the unique block maxima;
                // sequential per-slice q8 re-encoding must differ from one composite pass.
                first[0] = 1.0F;
                first[5] = 0.75F;
                first[1] = 0.3125F;
                second[0] = 1.0F;
                second[5] = 0.75F;
                second[1] = 0.3125F;
            }

            OptimizerMomentStorage firstStorage;
            OptimizerMomentStorage secondStorage;
            if (
                OptimizerParameterSemantics.GetMomentStorageKind(variant, descriptor)
                == OptimizerMomentStorageKind.BlockwiseQ8
            )
            {
                firstStorage = OptimizerQ8MomentCodec.Encode(descriptor, OptimizerMomentKind.First, first);
                secondStorage = OptimizerQ8MomentCodec.Encode(descriptor, OptimizerMomentKind.Second, second);
                if (seedOffEncoderImageQ8Block && descriptor.GraphRole == GraphParameterRole.BlockUpProjectionWeight)
                {
                    secondStorage = CreateOffEncoderImageThirdBlock(
                        descriptor,
                        (BlockwiseQ8MomentStorage)secondStorage
                    );
                }
            }
            else
            {
                firstStorage = Binary32MomentStorage.CreateAuthenticated(
                    descriptor.Shape,
                    OptimizerMomentKind.First,
                    first
                );
                secondStorage = Binary32MomentStorage.CreateAuthenticated(
                    descriptor.Shape,
                    OptimizerMomentKind.Second,
                    second
                );
            }

            entries[parameterIndex] = new OptimizerParameterMomentState(descriptor.Name, firstStorage, secondStorage);
        }

        return entries;
    }

    private static BlockwiseQ8MomentStorage CreateOffEncoderImageThirdBlock(
        ParameterShapeDescriptor descriptor,
        BlockwiseQ8MomentStorage source
    )
    {
        int blockSize = checked((int)OptimizerParameterSemantics.BlockwiseQ8BlockSize);
        int blockStart = checked(2 * blockSize);
        byte[] codes = source.Codes.ToArray();
        float[] scales = source.Scales.ToArray();
        codes.AsSpan(blockStart, blockSize).Fill(1);
        codes[blockStart] = byte.MaxValue;
        scales[2] = BitConverter.UInt32BitsToSingle(1U);
        return BlockwiseQ8MomentStorage.CreateOwnedCandidate(descriptor, OptimizerMomentKind.Second, codes, scales);
    }

    private static UpdateCohortAgeState CreateCohortAges(ParameterShapePlan plan)
    {
        OptimizerCohortLayout layout = OptimizerCohortLayout.Create(plan);
        int cohortCount = checked((int)layout.CohortCount);
        float[] firstProducts = new float[cohortCount];
        float[] secondProducts = new float[cohortCount];
        Array.Fill(firstProducts, 0.5F);
        Array.Fill(secondProducts, 0.25F);
        return UpdateCohortAgeState.CreateAuthenticated(layout.CohortCount, firstProducts, secondProducts, UpdateCount);
    }
}

internal enum ResetTestSliceKind
{
    Up,
    Gate,
    Down,
}

internal sealed record NeuronResetOperationFixture(
    AdmittedConfiguration Configuration,
    ParameterShapePlan Plan,
    OptimizerConfiguration Optimizer,
    ParameterRegistry Parameters,
    OptimizerState State,
    NeuronResetRequest Request,
    DeterministicNeuronResetMaterialProvider Provider,
    byte[] InitialLedgerPayload,
    InitializationRecord InitializationRecord
);
