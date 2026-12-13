using System;
using System.Collections.Generic;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Optimizer.Cohort;
using Kamerton.Optimized.Optimizer.Q8;
using Kamerton.Optimized.Optimizer.Reset;
using Kamerton.Optimized.Optimizer.State;
using Kamerton.Optimized.Tests.Diagnostic;
using Kamerton.Optimized.Tests.Executions;
using Kamerton.Optimized.Tests.Kernels;
using Kamerton.Optimized.Tests.Optimizer;
using Kamerton.OptimizerSupport;

namespace Kamerton.Optimized.Tests.CompletedReset;

internal sealed record CompletedResetValidationScenario(
    CompletedResetValidationRequest Request,
    NeuronResetCandidate Candidate
);

/// <summary>Builds independent diagnostic views over one real completed dotnet_optimized reset.</summary>
internal static class CompletedResetValidationTestContext
{
    internal static CompletedResetValidationScenario Create(bool useHybridQ8 = false)
    {
        ModelConfiguration model = useHybridQ8 ? HybridResetModel() : OptimizerFacadeTestContext.Model();
        OptimizerConfiguration optimizer = useHybridQ8
            ? OptimizerFacadeTestContext.HybridOptimizer()
            : OptimizerFacadeTestContext.Optimizer();
        NeuronResetGenerationLedger ledger = NeuronResetGenerationLedger.CreateRoot(
            OptimizerFacadeTestContext.InitializationSha256
        );
        return Create(model, optimizer, ledger, [new NeuronCoordinate(0, 0)]);
    }

    internal static CompletedResetValidationScenario CreateHybridTwoBlock()
    {
        NeuronResetGenerationLedger ledger = new(
            OptimizerFacadeTestContext.InitializationSha256,
            [
                new NeuronResetGenerationEntry(0, 0, 1),
                new NeuronResetGenerationEntry(0, 1, 2),
                new NeuronResetGenerationEntry(1, 3, 1),
            ]
        );
        return Create(
            HybridResetModel(blockCount: 2),
            OptimizerFacadeTestContext.HybridOptimizer(),
            ledger,
            [new NeuronCoordinate(0, 1), new NeuronCoordinate(1, 2)]
        );
    }

    private static CompletedResetValidationScenario Create(
        ModelConfiguration model,
        OptimizerConfiguration optimizer,
        NeuronResetGenerationLedger ledger,
        IReadOnlyList<NeuronCoordinate> coordinates
    )
    {
        AdmittedConfiguration configuration = Configuration(model, optimizer);
        InitializationRecord initialization = OptimizedExecutionTestContext.Initialization(model, optimizer);
        ledger = new NeuronResetGenerationLedger(
            InitializationRecordCodec.ComputeSha256(InitializationRecordCodec.Encode(initialization)),
            ledger.NeuronResetGenerationEntries
        );
        ParameterShapePlan parameterPlan = ParameterShapePlan.Create(configuration.ModelConfiguration);
        OptimizerTestParameterSource parameters = new(
            parameterPlan,
            OptimizerFacadeTestContext.InitialGeneration,
            initialValue: 1.0F
        );
        OptimizerState state = State(parameterPlan, parameters.GenerationId, optimizer.OptimizerVariant);
        byte[] ledgerPayload = NeuronResetGenerationLedgerCodec.Encode(parameterPlan, ledger);
        NeuronResetRequest resetRequest = ResetRequest(
            configuration,
            parameters,
            state,
            ledgerPayload,
            ledger.InitializationEventIdentitySha256,
            coordinates
        );
        OptimizerTestResetProvider provider = new(parameterPlan);
        NeuronResetCandidate candidate = NeuronResetOperation.Apply(
            parameterPlan,
            optimizer,
            configuration.ConfigurationSha256,
            resetRequest,
            provider,
            new OptimizerTestParameterTransaction(parameterPlan, parameters)
        );
        NeuronResetMaterialResult material = provider.LastResult
            ?? throw new InvalidOperationException("Successful reset did not retain its authenticated test material.");
        DiagnosticResetPlan resetPlan = ResetPlan(configuration, coordinates);
        CompletedResetStateSnapshot before = CompletedResetSnapshotTestAdapter.Create(
            configuration,
            parameterPlan,
            parameters,
            state,
            ledger,
            ledgerPayload,
            initialization,
            candidate: null
        );
        CompletedResetStateSnapshot after = CompletedResetSnapshotTestAdapter.Create(
            configuration,
            parameterPlan,
            candidate.ParameterSource,
            candidate.OptimizerState,
            candidate.GenerationLedger,
            candidate.GenerationLedgerPayload,
            initialization,
            candidate
        );
        CompletedResetValidationRequest validationRequest = new(
            configuration,
            resetPlan,
            OptimizerFacadeTestContext.ActionSha256,
            new FixedCompletedResetSnapshotSource(before),
            new FixedCompletedResetSnapshotSource(after),
            new CapturedCompletedResetMaterialReplay(material),
            new CompletedResetQ8Replay()
        );
        return new CompletedResetValidationScenario(validationRequest, candidate);
    }

    private static DiagnosticResetPlan ResetPlan(
        AdmittedConfiguration configuration,
        IReadOnlyList<NeuronCoordinate> coordinates
    )
    {
        NeuronCoordinate[] selections = new NeuronCoordinate[coordinates.Count];
        for (int index = 0; index < selections.Length; index++)
        {
            selections[index] = new NeuronCoordinate(
                coordinates[index].BlockNumber,
                coordinates[index].IntermediateIndex
            );
        }

        return new DiagnosticResetPlan(
            configuration.ConfigurationSha256,
            new string('6', 64),
            EngineDiagnosticsFacadeTestContext.PolicySha256,
            selections
        );
    }

    private static NeuronResetRequest ResetRequest(
        AdmittedConfiguration configuration,
        OptimizerTestParameterSource parameters,
        OptimizerState state,
        byte[] ledgerPayload,
        string initializationSha256,
        IReadOnlyList<NeuronCoordinate> coordinates
    )
    {
        return new NeuronResetRequest(
            parameters,
            state,
            NeuronResetMaterialContract.ConfigurationIdentity,
            configuration.ConfigurationSha256,
            parameters.GenerationId,
            "0x0000000000000123",
            coordinates,
            ledgerPayload,
            CompletedResetSnapshotTestAdapter.Hash(ledgerPayload),
            initializationSha256,
            OptimizerFacadeTestContext.ActionSha256,
            EngineDiagnosticsFacadeTestContext.PolicySha256,
            NeuronResetMaterialContract.PrngSemanticsId
        );
    }

    private static AdmittedConfiguration Configuration(ModelConfiguration model, OptimizerConfiguration optimizer)
    {
        ConfigurationRecord record = OptimizedKernelTestContext.CreateTrainingConfiguration(model, optimizer);
        byte[] payload = ConfigurationCodec.Serialize(record);
        return AdmittedConfiguration.Admit(payload, payload.Length, ConfigurationCodec.ComputeSha256(payload));
    }

    private static OptimizerState State(
        ParameterShapePlan parameterPlan,
        OptimizerParameterGenerationId generation,
        OptimizerVariant optimizerVariant
    )
    {
        OptimizerParameterMomentState[] entries = new OptimizerParameterMomentState[parameterPlan.Count];
        for (int parameterIndex = 0; parameterIndex < entries.Length; parameterIndex++)
        {
            ParameterShapeDescriptor descriptor = parameterPlan[parameterIndex];
            entries[parameterIndex] = new OptimizerParameterMomentState(
                descriptor.Name,
                Moment(descriptor, OptimizerMomentKind.First, optimizerVariant, 0.5F),
                Moment(descriptor, OptimizerMomentKind.Second, optimizerVariant, 0.25F)
            );
        }

        ulong cohortCount = OptimizerCohortLayout.Create(parameterPlan).CohortCount;
        UpdateCohortAgeState cohorts = UpdateCohortAgeState.CreateAuthenticated(
            cohortCount,
            Constant(cohortCount, 0.9F),
            Constant(cohortCount, 0.99F),
            updateCount: 7
        );
        OptimizerStatePayload payload = optimizerVariant switch
        {
            OptimizerVariant.AdamW32 => new AdamW32StatePayload(parameterPlan, entries),
            OptimizerVariant.HybridBlockwiseAdamW8Bit => new HybridBlockwiseAdamW8BitStatePayload(
                parameterPlan,
                entries
            ),
            _ => throw new InvalidOperationException("Completed-reset test received an unknown optimizer variant."),
        };
        return OptimizerState.CreateAuthenticated(payload, cohorts, generation);
    }

    private static OptimizerMomentStorage Moment(
        ParameterShapeDescriptor descriptor,
        OptimizerMomentKind momentKind,
        OptimizerVariant optimizerVariant,
        float value
    )
    {
        float[] logical = Constant(descriptor, value);
        return
            OptimizerParameterSemantics.GetMomentStorageKind(optimizerVariant, descriptor)
            == OptimizerMomentStorageKind.BlockwiseQ8
            ? OptimizerQ8MomentCodec.Encode(descriptor, momentKind, logical)
            : Binary32MomentStorage.CreateAuthenticated(descriptor.Shape, momentKind, logical);
    }

    private static float[] Constant(ParameterShapeDescriptor descriptor, float value)
    {
        return Constant(descriptor.Shape.ElementCount, value);
    }

    private static float[] Constant(ulong count, float value)
    {
        float[] values = new float[checked((int)count)];
        Array.Fill(values, value);
        return values;
    }

    private static ModelConfiguration HybridResetModel(int blockCount = 1)
    {
        return new ModelConfiguration(
            inputWidth: 2,
            modelWidth: 64,
            intermediateWidth: 64,
            blockCount,
            outputWidth: 2,
            outputBias: false,
            rmsEpsilon: 1.0E-6
        );
    }
}
