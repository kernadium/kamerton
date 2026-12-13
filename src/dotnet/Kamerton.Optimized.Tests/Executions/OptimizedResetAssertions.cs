using System;
using System.Linq;
using System.Numerics;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Optimizer.Reset;
using Kamerton.Optimized.Runner.Optimizer;
using Kamerton.Optimized.Runner.Training;
using Kamerton.Optimized.Tests.Optimizer;
using Xunit;
using static Kamerton.TestSupport.Optimizer.OptimizerMomentAssertions;

namespace Kamerton.Optimized.Tests.Executions;

/// <summary>Reset requests and complete-state comparisons shared by the native reset tests.</summary>
internal static class OptimizedResetAssertions
{
    internal static NeuronResetRequest ResetRequest<TStorage>(
        ConfigurationRecord configuration,
        OptimizedTrainingSnapshot<TStorage> snapshot,
        string? policy
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        byte[] ledger = NeuronResetGenerationLedgerCodec.Encode(
            ParameterShapePlan.Create(configuration.ModelConfiguration),
            snapshot.GenerationLedger
        );
        return new NeuronResetRequest(
            new OptimizerParameterSourceAdapter(snapshot.Parameters),
            snapshot.OptimizerState,
            NeuronResetMaterialContract.ConfigurationIdentity,
            ConfigurationCodec.ComputeSha256(ConfigurationCodec.Serialize(configuration)),
            snapshot.OptimizerState.ParameterGenerationId,
            "0x0000000000000123",
            [new NeuronCoordinate(0, 1)],
            ledger,
            NeuronResetGenerationLedgerCodec.Hash(ledger),
            snapshot.GenerationLedger.InitializationEventIdentitySha256,
            OptimizerFacadeTestContext.ActionSha256,
            policy,
            NeuronResetMaterialContract.PrngSemanticsId
        );
    }

    internal static void AssertSnapshot<TStorage>(
        OptimizedTrainingSnapshot<TStorage> expected,
        OptimizedTrainingSnapshot<TStorage> actual
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        Assert.Equal(expected.Parameters.ParameterGenerationId, actual.Parameters.ParameterGenerationId);
        for (int index = 0; index < expected.Parameters.Count; index++)
        {
            Assert.Equal(
                expected
                    .Parameters[index]
                    .Tensor.BindDirectBinary32("expected reset")
                    .Values.ToArray()
                    .Select(BitConverter.SingleToUInt32Bits),
                actual
                    .Parameters[index]
                    .Tensor.BindDirectBinary32("actual reset")
                    .Values.ToArray()
                    .Select(BitConverter.SingleToUInt32Bits)
            );
        }

        AssertParameterMomentsAndCohorts(
            expectedPayload: expected.OptimizerState.Payload,
            actualPayload: actual.OptimizerState.Payload,
            expectedFirstBetaProduct: expected.OptimizerState.CohortAges.FirstBetaProduct,
            actualFirstBetaProduct: actual.OptimizerState.CohortAges.FirstBetaProduct,
            expectedSecondBetaProduct: expected.OptimizerState.CohortAges.SecondBetaProduct,
            actualSecondBetaProduct: actual.OptimizerState.CohortAges.SecondBetaProduct
        );
        Assert.Equal(expected.GenerationLedger, actual.GenerationLedger);
        Assert.Equal(
            NeuronResetEventCodec.Encode(expected.LastResetEvent),
            NeuronResetEventCodec.Encode(actual.LastResetEvent)
        );
    }
}
