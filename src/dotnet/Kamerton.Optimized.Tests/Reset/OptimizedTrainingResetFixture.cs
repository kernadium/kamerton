using System;
using System.Collections.Generic;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.Optimized.Optimizer.Cohort;
using Kamerton.Optimized.Optimizer.Reset;
using Kamerton.Optimized.Runner.Optimizer;
using Kamerton.Optimized.Tests.Optimizer;
using Kamerton.OptimizerSupport;
using Xunit;
using FloatTensor = Kamerton.Optimized.Kernels.FloatTensor<float>;
using OptimizedTrainingSnapshot = Kamerton.Optimized.Runner.Training.OptimizedTrainingSnapshot<float>;

namespace Kamerton.Optimized.Tests.Reset;

/// <summary>
/// Reset requests, optionally with one foreign authority, zero gradients and the values expected after a reset, for
/// the training-state reset tests.
/// </summary>
internal static class OptimizedTrainingResetFixture
{
    internal static void AssertResetValues(
        ParameterShapePlan plan,
        OptimizedTrainingSnapshot before,
        OptimizedTrainingSnapshot after,
        bool hybrid
    )
    {
        OptimizerCohortLayout layout = OptimizerCohortLayout.Create(plan);
        int selectedCohort = checked((int)layout.GetIntermediateCohortOrdinal(0, 0));
        Assert.Equal(1.0F, after.OptimizerState.CohortAges.FirstBetaProduct[selectedCohort]);
        Assert.Equal(1.0F, after.OptimizerState.CohortAges.SecondBetaProduct[selectedCohort]);
        Assert.Equal(
            before.OptimizerState.CohortAges.FirstBetaProduct[0],
            after.OptimizerState.CohortAges.FirstBetaProduct[0]
        );
        for (int index = 0; index < plan.Count; index++)
        {
            float[] oldValues = before.Parameters[index].Tensor.BindDirectBinary32("before reset").Values.ToArray();
            float[] newValues = after.Parameters[index].Tensor.BindDirectBinary32("after reset").Values.ToArray();
            for (int element = 0; element < newValues.Length; element++)
            {
                float expected = plan[index].GraphRole switch
                {
                    GraphParameterRole.BlockUpProjectionWeight when element < 64 => 100.0F + element,
                    GraphParameterRole.BlockGateProjectionWeight when element < 64 => 200.0F + element,
                    GraphParameterRole.BlockDownProjectionWeight when element % 64 == 0 => 300.0F + (element / 64),
                    _ => oldValues[element],
                };
                Assert.Equal(expected, newValues[element]);
            }

            if (hybrid && plan[index].GraphRole == GraphParameterRole.BlockUpProjectionWeight)
            {
                BlockwiseQ8MomentStorage prior = Assert.IsType<BlockwiseQ8MomentStorage>(
                    before.OptimizerState.Payload[index].FirstMoment
                );
                BlockwiseQ8MomentStorage next = Assert.IsType<BlockwiseQ8MomentStorage>(
                    after.OptimizerState.Payload[index].FirstMoment
                );
                int blockSize = checked((int)OptimizerParameterSemantics.BlockwiseQ8BlockSize);
                Assert.Equal(prior.Codes[blockSize..].ToArray(), next.Codes[blockSize..].ToArray());
                Assert.Equal(prior.Scales[1..].ToArray(), next.Scales[1..].ToArray());
                Assert.All(next.Codes[..64].ToArray(), code => Assert.Equal(OptimizerQ8Codebooks.SignedZeroCode, code));
            }
        }
    }

    internal static NeuronResetRequest Request(
        ConfigurationRecord configuration,
        OptimizedTrainingSnapshot snapshot,
        string mutation = ""
    )
    {
        NeuronResetGenerationLedger ledger =
            mutation == "ledger"
                ? NeuronResetGenerationLedger.CreateRoot(OptimizerFacadeTestContext.ActionSha256)
                : snapshot.GenerationLedger;
        byte[] bytes = NeuronResetGenerationLedgerCodec.Encode(
            ParameterShapePlan.Create(configuration.ModelConfiguration),
            ledger
        );
        return new NeuronResetRequest(
            new OptimizerParameterSourceAdapter(snapshot.Parameters),
            snapshot.OptimizerState,
            NeuronResetMaterialContract.ConfigurationIdentity,
            mutation == "configuration"
                ? OptimizerFacadeTestContext.ConfigurationSha256
                : ConfigurationCodec.ComputeSha256(ConfigurationCodec.Serialize(configuration)),
            snapshot.OptimizerState.ParameterGenerationId,
            mutation == "seed" ? "0x0000000000000124" : "0x0000000000000123",
            [new NeuronCoordinate(0, 0)],
            bytes,
            NeuronResetGenerationLedgerCodec.Hash(bytes),
            ledger.InitializationEventIdentitySha256,
            OptimizerFacadeTestContext.ActionSha256,
            null,
            NeuronResetMaterialContract.PrngSemanticsId
        );
    }

    internal static OptimizedGradientRegistry Gradients(OptimizedParameterRegistry parameters)
    {
        Dictionary<string, FloatTensor> tensors = [with(StringComparer.Ordinal)];
        for (int index = 0; index < parameters.Count; index++)
        {
            tensors.Add(
                parameters[index].Name.CanonicalName,
                FloatTensor.Create(
                    new float[checked((int)parameters[index].Tensor.Descriptor.Shape.ElementCount)],
                    parameters[index].Tensor.Descriptor.Shape
                )
            );
        }

        return OptimizedGradientRegistry.Create(parameters, tensors);
    }
}
