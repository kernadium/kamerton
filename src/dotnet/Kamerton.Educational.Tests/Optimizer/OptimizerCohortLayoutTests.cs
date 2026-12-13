using System;
using System.Collections.Generic;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Optimizer;
using Kamerton.OptimizerSupport;
using Xunit;

namespace Kamerton.Educational.Tests.Optimizer;

/// <summary>Verifies the complete OPT-AGE-001 cohort partition.</summary>
public sealed class OptimizerCohortLayoutTests
{
    /// <summary>Every specialized ordinal map preserves the original translated checked-overflow refusal.</summary>
    /// <param name="mapping">The closed integer address shape.</param>
    /// <param name="element">An admitted element whose base addition overflows uint64.</param>
    [Theory]
    [InlineData("element", 1UL, Label = "consecutive-overflow")]
    [InlineData("row", 2UL, Label = "row-overflow")]
    [InlineData("column", 1UL, Label = "column-overflow")]
    public void ShouldTranslateOverflowWhenAnOrdinalCannotFitUInt64(string mapping, ulong element)
    {
        // Given: A valid element bound with an intentionally adjacent overflowing cohort base.
        UpdateCohortMap map = mapping switch
        {
            "element" => new UpdateCohortMap.Consecutive(4, ulong.MaxValue),
            "row" => new UpdateCohortMap.Rows(4, ulong.MaxValue, 2),
            "column" => new UpdateCohortMap.Columns(4, ulong.MaxValue, 2),
            _ => throw new InvalidOperationException("Unknown integer map control."),
        };
        // When: The same checked addition runs through each map's public boundary.
        OptimizerException error = Assert.Throws<OptimizerException>(() => map.GetOrdinal(element));
        // Then: Both the exact domain message and the arithmetic cause are retained.
        Assert.Equal("Update-cohort ordinal overflows uint64.", error.Message);
        Assert.IsType<OverflowException>(error.InnerException);
        Assert.Throws<ArgumentOutOfRangeException>(() => map.GetOrdinal(4));
    }

    /// <summary>Compiled integer maps agree with the original element formula for every role and bias choice.</summary>
    /// <param name="outputBias">Whether the optional output-bias cohort members exist.</param>
    [Theory]
    [InlineData(false, Label = "map-bias-free")]
    [InlineData(true, Label = "map-affine")]
    public void ShouldPreserveEveryOrdinalWhenTensorCohortMapsAreCompiled(bool outputBias)
    {
        // Given: Several asymmetric plans, not just unit-width rows or a single block.
        foreach (int width in new[] { 1, 3, 7 })
        {
            ParameterShapePlan plan = ParameterShapePlan.Create(Configuration(2, width, 5, 2, 3, outputBias));
            OptimizerCohortLayout layout = OptimizerCohortLayout.Create(plan);
            // When: Each tensor's mapping is compiled once from the same admitted layout.
            for (int parameterIndex = 0; parameterIndex < plan.Count; parameterIndex++)
            {
                UpdateCohortMap map = layout.Describe(parameterIndex);
                // Then: Every ordinal and the out-of-range refusal match the original formula.
                for (ulong element = 0; element < plan[parameterIndex].Shape.ElementCount; element++)
                {
                    Assert.Equal(layout.GetCohortOrdinal(parameterIndex, element), map.GetOrdinal(element));
                }
                Assert.Throws<ArgumentOutOfRangeException>(() => map.GetOrdinal(map.ElementCount));
            }
        }
    }

    /// <summary>Verifies dimensions and cohort count are derived from parameter truth.</summary>
    [Fact]
    public void ShouldDeriveDimensionsWhenParameterPlanIsValid()
    {
        // Given: A two-block plan with distinct graph dimensions
        ParameterShapePlan plan = ParameterShapePlan.Create(
            Configuration(
                inputWidth: 3,
                modelWidth: 5,
                intermediateWidth: 7,
                blockCount: 2,
                outputWidth: 11,
                outputBias: true
            )
        );

        // When: The optimizer derives its cohort layout from plan descriptors
        OptimizerCohortLayout layout = OptimizerCohortLayout.Create(plan);

        // Then: It retains all five dimensions and C = 2D + L(D+F) + O
        Assert.Equal(3UL, layout.InputWidth);
        Assert.Equal(5UL, layout.ModelWidth);
        Assert.Equal(7UL, layout.IntermediateWidth);
        Assert.Equal(2, layout.BlockCount);
        Assert.Equal(11UL, layout.OutputWidth);
        Assert.Equal(45UL, layout.CohortCount);
    }

    /// <summary>Verifies every parameter element maps to its exact owning cohort.</summary>
    /// <param name="outputBias">Whether the conditional output bias is present.</param>
    [Theory]
    [InlineData(false, Label = "without-output-bias")]
    [InlineData(true, Label = "with-output-bias")]
    public void ShouldMapEveryElementWhenCohortPartitionIsComplete(bool outputBias)
    {
        // Given: The smallest nontrivial plan and its hard-coded OPT-AGE-001 ownership vectors
        ParameterShapePlan plan = ParameterShapePlan.Create(
            Configuration(
                inputWidth: 2,
                modelWidth: 2,
                intermediateWidth: 3,
                blockCount: 1,
                outputWidth: 2,
                outputBias: outputBias
            )
        );
        ulong[][] expected = outputBias
            ?
            [
                [0, 0, 1, 1],
                [2, 3],
                [4, 4, 5, 5, 6, 6],
                [4, 4, 5, 5, 6, 6],
                [4, 5, 6, 4, 5, 6],
                [7, 8],
                [9, 9, 10, 10],
                [9, 10],
            ]
            :
            [
                [0, 0, 1, 1],
                [2, 3],
                [4, 4, 5, 5, 6, 6],
                [4, 4, 5, 5, 6, 6],
                [4, 5, 6, 4, 5, 6],
                [7, 8],
                [9, 9, 10, 10],
            ];

        // When: Every flattened parameter element is assigned to one cohort
        OptimizerCohortLayout layout = OptimizerCohortLayout.Create(plan);
        HashSet<ulong> observedCohorts = [];
        for (int parameterIndex = 0; parameterIndex < plan.Count; parameterIndex++)
        {
            for (ulong elementNumber = 0; elementNumber < plan[parameterIndex].Shape.ElementCount; elementNumber++)
            {
                ulong observed = layout.GetCohortOrdinal(parameterIndex, elementNumber);
                Assert.Equal(expected[parameterIndex][checked((int)elementNumber)], observed);
                Assert.True(observed < layout.CohortCount);
                observedCohorts.Add(observed);
            }
        }

        // Then: The exact closed cohort range is occupied with no gap or out-of-range ordinal
        Assert.Equal(11UL, layout.CohortCount);
        Assert.Equal(11, observedCohorts.Count);
        for (ulong cohortOrdinal = 0; cohortOrdinal < layout.CohortCount; cohortOrdinal++)
        {
            Assert.Contains(cohortOrdinal, observedCohorts);
        }
    }

    /// <summary>Verifies block-intermediate selections use the protected ordinal formula.</summary>
    [Fact]
    public void ShouldReturnExactOrdinalWhenIntermediateCohortIsSelected()
    {
        // Given: A two-block layout with D=2 and F=3
        OptimizerCohortLayout layout = OptimizerCohortLayout.Create(
            ParameterShapePlan.Create(Configuration(modelWidth: 2, intermediateWidth: 3, blockCount: 2))
        );

        // When: Intermediate index one is selected in both blocks
        ulong firstBlock = layout.GetIntermediateCohortOrdinal(0, 1);
        ulong secondBlock = layout.GetIntermediateCohortOrdinal(1, 1);

        // Then: The ordinals respect D + block(D+F) + D + intermediate_index
        Assert.Equal(5UL, firstBlock);
        Assert.Equal(10UL, secondBlock);
    }

    /// <summary>Verifies invalid block-intermediate selections are refused.</summary>
    /// <param name="blockNumber">The requested block number.</param>
    /// <param name="intermediateIndex">The requested intermediate index.</param>
    /// <param name="expectedParameter">The rejected argument name.</param>
    [Theory]
    [InlineData(-1, 0, "blockNumber", Label = "negative-block")]
    [InlineData(1, 0, "blockNumber", Label = "block-at-upper-bound")]
    [InlineData(0, 3, "intermediateIndex", Label = "intermediate-at-upper-bound")]
    public void ShouldRejectSelectionWhenIntermediateCohortIsOutsidePlan(
        int blockNumber,
        ulong intermediateIndex,
        string expectedParameter
    )
    {
        // Given: A one-block layout with three intermediate units
        OptimizerCohortLayout layout = OptimizerCohortLayout.Create(
            ParameterShapePlan.Create(Configuration(modelWidth: 2, intermediateWidth: 3, blockCount: 1))
        );

        // When: A selection outside one protected dimension is resolved
        ArgumentOutOfRangeException error = Assert.Throws<ArgumentOutOfRangeException>(() =>
            layout.GetIntermediateCohortOrdinal(blockNumber, intermediateIndex)
        );

        // Then: The exact offending dimension is identified
        Assert.Equal(expectedParameter, error.ParamName);
    }

    /// <summary>Verifies flattened indices cannot escape their parameter tensor.</summary>
    [Fact]
    public void ShouldRejectElementWhenFlattenedIndexIsOutsideParameter()
    {
        // Given: A plan whose input projection contains four elements
        ParameterShapePlan plan = ParameterShapePlan.Create(Configuration(inputWidth: 2, modelWidth: 2));
        OptimizerCohortLayout layout = OptimizerCohortLayout.Create(plan);

        // When: The first index beyond the input projection is resolved
        ArgumentOutOfRangeException error = Assert.Throws<ArgumentOutOfRangeException>(() =>
            layout.GetCohortOrdinal(parameterIndex: 0, elementNumber: 4)
        );

        // Then: The flattened element index is rejected
        Assert.Equal("elementNumber", error.ParamName);
    }

    private static ModelConfiguration Configuration(
        int inputWidth = 2,
        int modelWidth = 2,
        int intermediateWidth = 3,
        int blockCount = 1,
        int outputWidth = 2,
        bool outputBias = false
    )
    {
        return new ModelConfiguration(
            inputWidth,
            modelWidth,
            intermediateWidth,
            blockCount,
            outputWidth,
            outputBias,
            rmsEpsilon: 1.0E-6
        );
    }
}

/// <summary>Verifies OPT-STATE-001 storage and decay rules.</summary>
public sealed class OptimizerParameterSemanticsTests
{
    /// <summary>Verifies q8 eligibility changes only at the matrix-role threshold.</summary>
    /// <param name="graphRoleValue">The GRAPH-001 role enum value.</param>
    /// <param name="elementCount">The parameter element count.</param>
    /// <param name="expectedHybridKind">The expected hybrid storage enum value.</param>
    [Theory]
    [InlineData(0, 4095, 0, Label = "input-below-threshold")]
    [InlineData(0, 4096, 1, Label = "input-at-threshold")]
    [InlineData(0, 4097, 1, Label = "input-above-threshold")]
    [InlineData(2, 4095, 0, Label = "up-below-threshold")]
    [InlineData(2, 4096, 1, Label = "up-at-threshold")]
    [InlineData(2, 4097, 1, Label = "up-above-threshold")]
    [InlineData(3, 4095, 0, Label = "gate-below-threshold")]
    [InlineData(3, 4096, 1, Label = "gate-at-threshold")]
    [InlineData(3, 4097, 1, Label = "gate-above-threshold")]
    [InlineData(4, 4095, 0, Label = "down-below-threshold")]
    [InlineData(4, 4096, 1, Label = "down-at-threshold")]
    [InlineData(4, 4097, 1, Label = "down-above-threshold")]
    [InlineData(6, 4095, 0, Label = "output-below-threshold")]
    [InlineData(6, 4096, 1, Label = "output-at-threshold")]
    [InlineData(6, 4097, 1, Label = "output-above-threshold")]
    [InlineData(1, 4096, 0, Label = "block-norm-at-threshold")]
    [InlineData(5, 4096, 0, Label = "final-norm-at-threshold")]
    [InlineData(7, 4096, 0, Label = "output-bias-at-threshold")]
    public void ShouldSelectStorageWhenRoleAndExtentAreResolved(
        int graphRoleValue,
        int elementCount,
        int expectedHybridKind
    )
    {
        // Given: A closed GRAPH-001 role with the requested element count
        ParameterShapeDescriptor descriptor = Descriptor(
            (GraphParameterRole)graphRoleValue,
            checked((ulong)elementCount)
        );

        // When: Both mandatory optimizer variants resolve between-step storage
        OptimizerMomentStorageKind adamW = OptimizerParameterSemantics.GetMomentStorageKind(
            OptimizerVariant.AdamW32,
            descriptor
        );
        OptimizerMomentStorageKind hybrid = OptimizerParameterSemantics.GetMomentStorageKind(
            OptimizerVariant.HybridBlockwiseAdamW8Bit,
            descriptor
        );

        // Then: AdamW remains fp32 while hybrid follows the exact 4096 boundary
        Assert.Equal(OptimizerMomentStorageKind.Binary32, adamW);
        Assert.Equal((OptimizerMomentStorageKind)expectedHybridKind, hybrid);
    }

    /// <summary>Verifies one-dimensional tensors remain fp32 regardless of length.</summary>
    [Fact]
    public void ShouldUseBinary32WhenLargeParameterIsNotMatrix()
    {
        // Given: A 4096-element final normalization scale
        ParameterShapePlan plan = ParameterShapePlan.Create(Configuration(modelWidth: 4096));
        ParameterShapeDescriptor finalNormalization = plan[5];

        // When: Hybrid moment storage is resolved from the authenticated role
        OptimizerMomentStorageKind storage = OptimizerParameterSemantics.GetMomentStorageKind(
            OptimizerVariant.HybridBlockwiseAdamW8Bit,
            finalNormalization
        );

        // Then: Rank-one normalization state remains fp32
        Assert.Equal(OptimizerMomentStorageKind.Binary32, storage);
    }

    /// <summary>Verifies partial final q8 blocks contribute one scale record.</summary>
    /// <param name="elementCount">The parameter element count.</param>
    /// <param name="expectedScaleCount">The expected ceil(element_count/256).</param>
    [Theory]
    [InlineData(1, 1, Label = "single-element")]
    [InlineData(256, 1, Label = "complete-block")]
    [InlineData(257, 2, Label = "partial-second-block")]
    [InlineData(4097, 17, Label = "partial-seventeenth-block")]
    public void ShouldCountScaleWhenFinalBlockIsPartial(int elementCount, int expectedScaleCount)
    {
        // Given: A matrix with the requested flattened extent
        ParameterShapeDescriptor descriptor = ParameterShapePlan.Create(
            Configuration(inputWidth: elementCount, modelWidth: 1)
        )[0];

        // When: The blockwise scale-vector extent is derived
        ulong scaleCount = OptimizerMomentShape.GetScaleCount(descriptor.Shape);

        // Then: Ceiling division by the protected 256-element block size is exact
        Assert.Equal((ulong)expectedScaleCount, scaleCount);
    }

    /// <summary>Verifies only the optional output bias is excluded from decay.</summary>
    [Fact]
    public void ShouldSelectDecayWhenParameterRoleRequiresIt()
    {
        // Given: A complete biased GRAPH-001 parameter plan
        ParameterShapePlan plan = ParameterShapePlan.Create(Configuration(outputBias: true));

        // When: Every descriptor is classified by its authenticated graph role
        bool[] decaySelection = new bool[plan.Count];
        for (int index = 0; index < plan.Count; index++)
        {
            decaySelection[index] = OptimizerParameterSemantics.UsesWeightDecay(plan[index]);
        }

        // Then: Every matrix and norm decays while only output bias does not
        Assert.Equal([true, true, true, true, true, true, true, false], decaySelection);
    }

    private static ModelConfiguration Configuration(
        int inputWidth = 1,
        int modelWidth = 1,
        int intermediateWidth = 1,
        int blockCount = 1,
        int outputWidth = 1,
        bool outputBias = false
    )
    {
        return new ModelConfiguration(
            inputWidth,
            modelWidth,
            intermediateWidth,
            blockCount,
            outputWidth,
            outputBias,
            rmsEpsilon: 1.0E-6
        );
    }

    private static ParameterShapeDescriptor Descriptor(GraphParameterRole graphRole, ulong elementCount)
    {
        (string name, ParameterKind kind, int? blockOrdinal) = graphRole switch
        {
            GraphParameterRole.InputProjectionWeight => (
                "input_projection.weight",
                ParameterKind.MatrixWeight,
                (int?)null
            ),
            GraphParameterRole.BlockNormalizationScale => (
                "blocks.00000000.normalization_scale",
                ParameterKind.NormalizationScale,
                0
            ),
            GraphParameterRole.BlockUpProjectionWeight => (
                "blocks.00000000.up_projection.weight",
                ParameterKind.MatrixWeight,
                0
            ),
            GraphParameterRole.BlockGateProjectionWeight => (
                "blocks.00000000.gate_projection.weight",
                ParameterKind.MatrixWeight,
                0
            ),
            GraphParameterRole.BlockDownProjectionWeight => (
                "blocks.00000000.down_projection.weight",
                ParameterKind.MatrixWeight,
                0
            ),
            GraphParameterRole.FinalNormalizationScale => (
                "final_normalization.normalization_scale",
                ParameterKind.NormalizationScale,
                (int?)null
            ),
            GraphParameterRole.OutputProjectionWeight => (
                "output_projection.weight",
                ParameterKind.MatrixWeight,
                (int?)null
            ),
            GraphParameterRole.OutputProjectionBias => ("output_projection.bias", ParameterKind.Bias, (int?)null),
            _ => throw new InvalidOperationException("Unknown test GRAPH-001 role."),
        };
        ulong[] dimensions = kind == ParameterKind.MatrixWeight ? [1UL, elementCount] : [elementCount];
        return new ParameterShapeDescriptor(
            new ParameterName(name),
            new TensorShape(dimensions),
            kind,
            graphRole,
            blockOrdinal
        );
    }
}
