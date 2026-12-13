using System;
using System.Collections.Generic;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Engine.ActivationCaches;
using Kamerton.Educational.Engine.Graph;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Kernels.NumericKernel;
using Kamerton.Educational.Kernels.Silu;
using Xunit;
using static Kamerton.Educational.Tests.Tensor.View.KernelTestInputs;

namespace Kamerton.Educational.Tests.Graph;

/// <summary>Verifies GRAPH-001 declared gradient stores in complete reverse evaluation.</summary>
public sealed class WhenTheEducationalGraphStoresBackwardResults
{
    /// <summary>Pins one final gate-gradient store, without a BF16 upstream-times-up handoff.</summary>
    [Theory]
    [InlineData(0xBFC5, 0x3F74, 0xBF88, 0.359375F, 0xBEFD, 0x3F81, 0x3F82, Label = "retained-positive-gate")]
    [InlineData(0xC07C, 0xC080, 0x3E91, 1.84375F, 0x3E88, 0xBF44, 0xBF43, Label = "rust_cubecl-negative-gate-kat")]
    public void ShouldStoreOnlyFinalGateGradientWhenExecutionIsBfloat16(
        int upBits,
        int gateBits,
        int gatedBits,
        float target,
        int expectedUpBits,
        int expectedBits,
        int twiceRoundedBits
    )
    {
        // Given: Exact retained BF16 branch values; unit weights make the upstream gradient equal to -2 * target.
        ModelConfiguration configuration = EducationalGraphTestFixture.Configuration(
            outputBias: false,
            rmsEpsilon: 1.0
        );
        ParameterRegistry master = UnitMasterParameters(configuration);
        ValidatedExecutionConfiguration execution = EducationalGraphTestFixture.Execution(
            EducationalExecutionProfile.Bfloat16Conformance
        );
        ComputeParameterRegistry compute = ComputeParameterRegistry.Create(
            configuration,
            master,
            execution,
            new Model(configuration, execution.Profile)
        );
        ActivationCache cache = DiscriminatorCache(
            configuration,
            compute.ParameterGenerationId,
            upBits,
            gateBits,
            gatedBits
        );

        // When: Complete graph backward consumes the retained branch values.
        GraphBackwardResult result = GraphBackward.Execute(
            configuration,
            EducationalGraphTestFixture.Workload(),
            master,
            compute,
            cache,
            EducationalGraphTestFixture.Binary32([target], [1, 1]),
            "batch-fused-gate",
            execution
        );

        // Then: FP32 upstream * up * SiLU'(gate) stores once; the rust_cubecl row is exactly -0.765625 (BF44).
        // Its product is 14.51953125, not BF16 14.5: the gate results are about -0.76466554 and -0.76363695,
        // on opposite sides of the BF44/BF43 midpoint -0.763671875. These are explanations, not tolerances.
        // Unit normalized input exposes that stored activation gradient unchanged in the FP32 gate-weight gradient.
        TensorView gateWeightGradient = result.GradientRegistry.GetTensor(
            new ParameterName("blocks.00000000.gate_projection.weight")
        );
        float value = gateWeightGradient.GetReadOnlyStorage<float>()[gateWeightGradient.GetStorageIndex([0UL, 0UL])];
        uint bits = BitConverter.SingleToUInt32Bits(value);
        Assert.Equal(checked((uint)expectedBits) << 16, bits);
        TensorView upWeightGradient = result.GradientRegistry.GetTensor(
            new ParameterName("blocks.00000000.up_projection.weight")
        );
        Assert.Equal(
            checked((uint)expectedUpBits) << 16,
            BitConverter.SingleToUInt32Bits(upWeightGradient.GetReadOnlyStorage<float>()[0])
        );
        BlockActivationRecord block = cache.Blocks[0];
        float upValue = BFloat16KernelStorage.Load(
            block.UpProjection.GetReadOnlyStorage<System.Numerics.BFloat16>()[0],
            "test up"
        );
        TensorView narrowedProduct = BFloat16Tensor([-2.0F * target * upValue], 1, 1);
        TensorView twiceRounded = SiluBackward.Execute(block.GateProjection, narrowedProduct, execution);
        uint twiceBits = checked(
            (uint)BitConverter.BFloat16ToUInt16Bits(twiceRounded.GetReadOnlyStorage<System.Numerics.BFloat16>()[0])
        );
        Assert.Equal(checked((uint)twiceRoundedBits), twiceBits);
        Assert.NotEqual(twiceBits << 16, bits);
    }

    private static ActivationCache DiscriminatorCache(
        ModelConfiguration configuration,
        ParameterGenerationId parameterGenerationId,
        int upBits,
        int gateBits,
        int gatedBits
    )
    {
        BlockActivationRecord block = new(
            0,
            BFloat16Tensor([0.0F], 1, 1),
            BFloat16Tensor([1.0F], 1),
            Binary32([0.0F], 1),
            Binary32([1.0F], 1),
            BFloat16Tensor([1.0F], 1, 1),
            BFloat16Bits([checked((ushort)upBits)], 1, 1),
            BFloat16Bits([checked((ushort)gateBits)], 1, 1),
            BFloat16Bits([checked((ushort)gatedBits)], 1, 1),
            BFloat16Tensor([0.0F], 1, 1)
        );
        FinalNormalizationActivationRecord finalNormalization = new(
            BFloat16Tensor([0.0F], 1, 1),
            BFloat16Tensor([1.0F], 1),
            Binary32([0.0F], 1),
            Binary32([1.0F], 1),
            BFloat16Tensor([0.0F], 1, 1)
        );
        return new ActivationCache(
            configuration,
            EducationalGraphTestFixture.Workload(),
            EducationalExecutionProfile.Bfloat16Conformance,
            parameterGenerationId,
            BatchIdentity.Parse("batch-fused-gate"),
            BFloat16Tensor([0.0F], 1, 1),
            BFloat16Tensor([0.0F], 1, 1),
            [block],
            finalNormalization
        );
    }

    private static ParameterRegistry UnitMasterParameters(ModelConfiguration configuration)
    {
        ParameterShapePlan plan = ParameterShapePlan.Create(configuration);
        List<InitialMatrixCandidate> candidates = [with(plan.MatrixCount)];
        for (int matrixIndex = 0; matrixIndex < plan.MatrixCount; matrixIndex++)
        {
            ParameterShapeDescriptor descriptor = plan.GetMatrixDescriptor(matrixIndex);
            candidates.Add(
                new InitialMatrixCandidate(
                    descriptor.Name,
                    TensorView.AdmitContiguous([1.0F], descriptor.Shape, ElementDType.Binary32)
                )
            );
        }

        return ParameterRegistry.CreateInitial(configuration, candidates);
    }
}
