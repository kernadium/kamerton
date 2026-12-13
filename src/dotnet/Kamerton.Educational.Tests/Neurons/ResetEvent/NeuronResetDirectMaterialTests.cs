using System;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.OptimizerSupport.Reset;
using Xunit;

namespace Kamerton.Educational.Tests.Neurons.ResetEvent;

/// <summary>Verifies the check of a direct reset's slices against the produced parameters.</summary>
public sealed class NeuronResetDirectMaterialTests
{
    private const int ModelWidth = 2;
    private const int IntermediateWidth = 3;
    private const int BlockCount = 2;
    private const int ValidIntermediateIndex = 1;
    private const ulong CohortOffset = 10;
    private const ulong ValidCohortOrdinal = CohortOffset + ValidIntermediateIndex;
    private const string CoordinateRefusal = "coordinate/cohort outside the admitted model";
    private const string DigestRefusal = "does not match its produced parameter slices";

    private static readonly ModelConfiguration Model = new(
        inputWidth: 2,
        modelWidth: ModelWidth,
        intermediateWidth: IntermediateWidth,
        blockCount: BlockCount,
        outputWidth: 2,
        outputBias: false,
        rmsEpsilon: 1.0E-6
    );

    private static readonly ParameterShapePlan Plan = ParameterShapePlan.Create(Model);

    private static readonly float[] UpProjection = [1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F];
    private static readonly float[] GateProjection = [-1.0F, -2.0F, -3.0F, -4.0F, -5.0F, -6.0F];
    private static readonly float[] DownProjection = [0.5F, 1.5F, 2.5F, 3.5F, 4.5F, 5.5F];

    /// <summary>Verifies a slice whose coordinate, cohort and three digests match the parameters is accepted.</summary>
    [Theory]
    [InlineData(0, Label = "first-block")]
    [InlineData(1, Label = "second-block")]
    public void ShouldAcceptSliceWhenCoordinateCohortAndDigestsMatch(int blockNumber)
    {
        // Given: An event whose slice names a block, a cohort and the digests of that block's produced rows
        NeuronResetEvent reset = CreateEvent(blockNumber, ValidIntermediateIndex, ValidCohortOrdinal);

        // When: The direct material is checked against the parameters
        Exception? refusal = Record.Exception(() => Require(reset, blockNumber));

        // Then: Nothing is refused
        Assert.Null(refusal);
    }

    /// <summary>
    /// Verifies a slice outside the model or with the wrong cohort is refused before any parameter is read.
    /// </summary>
    [Theory]
    [InlineData(BlockCount, ValidIntermediateIndex, ValidCohortOrdinal, Label = "block-at-block-count")]
    [InlineData(1, IntermediateWidth, CohortOffset + IntermediateWidth, Label = "intermediate-index-at-width")]
    [InlineData(1, ValidIntermediateIndex, ValidCohortOrdinal + 1, Label = "cohort-ordinal-above-expected")]
    [InlineData(0, ValidIntermediateIndex, 0, Label = "cohort-ordinal-below-expected")]
    public void ShouldRefuseSliceWhenCoordinateOrCohortIsOutsideAdmittedModel(
        int blockNumber,
        int intermediateIndex,
        ulong cohortOrdinal
    )
    {
        // Given: An event whose slice has an invalid block, intermediate index or cohort ordinal
        NeuronResetEvent reset = CreateEvent(blockNumber, intermediateIndex, cohortOrdinal);

        // When: The direct material is checked against the parameters
        ArgumentException refusal = Assert.Throws<ArgumentException>(() => Require(reset, 1));

        // Then: The coordinate/cohort refusal names the model, not a digest
        Assert.Contains(CoordinateRefusal, refusal.Message, StringComparison.Ordinal);
    }

    /// <summary>Verifies each of the three digests is checked against its produced slice.</summary>
    [Theory]
    [InlineData("up", Label = "up-projection-digest")]
    [InlineData("gate", Label = "gate-projection-digest")]
    [InlineData("down", Label = "down-projection-digest")]
    public void ShouldRefuseSliceWhenProducedParameterDigestDiffers(string tamperedProjection)
    {
        // Given: An event in the second block whose one digest names another value
        NeuronResetEvent reset = CreateEvent(1, ValidIntermediateIndex, ValidCohortOrdinal, tamperedProjection);

        // When: The direct material is checked against the parameters
        ArgumentException refusal = Assert.Throws<ArgumentException>(() => Require(reset, 1));

        // Then: The digest refusal is reported
        Assert.Contains(DigestRefusal, refusal.Message, StringComparison.Ordinal);
    }

    private static NeuronResetEvent CreateEvent(
        int blockNumber,
        int intermediateIndex,
        ulong cohortOrdinal,
        string? tamperedProjection = null
    )
    {
        // The names of a block outside the plan do not exist; the digests of such a slice are never read.
        (ParameterName upProjection, ParameterName gateProjection, ParameterName downProjection) =
            NeuronResetEventAssembly.ProjectionNames(Plan, Math.Min(blockNumber, BlockCount - 1));
        float[] downColumn =
        [
            DownProjection[ValidIntermediateIndex],
            DownProjection[IntermediateWidth + ValidIntermediateIndex],
        ];
        string upDigest = NeuronResetSliceDigest.Hash(
            upProjection,
            UpProjection.AsSpan(ValidIntermediateIndex * ModelWidth, ModelWidth)
        );
        string gateDigest = NeuronResetSliceDigest.Hash(
            gateProjection,
            GateProjection.AsSpan(ValidIntermediateIndex * ModelWidth, ModelWidth)
        );
        string downDigest = NeuronResetSliceDigest.Hash(downProjection, downColumn);
        string other = new('a', 64);
        return NeuronResetEventTestContext.CreateEvent([
            NeuronResetEventTestContext.CreateSlice(
                blockNumber: blockNumber,
                intermediateIndex: intermediateIndex,
                updateCohortOrdinal: cohortOrdinal,
                upProjectionSha256: tamperedProjection == "up" ? other : upDigest,
                gateProjectionSha256: tamperedProjection == "gate" ? other : gateDigest,
                downProjectionSha256: tamperedProjection == "down" ? other : downDigest
            ),
        ]);
    }

    private static void Require(NeuronResetEvent reset, int readBlockNumber)
    {
        (ParameterName upProjection, ParameterName gateProjection, ParameterName downProjection) =
            NeuronResetEventAssembly.ProjectionNames(Plan, readBlockNumber);
        NeuronResetDirectMaterial.Require(
            Model,
            reset,
            Plan,
            new TestDirectMaterialHost(upProjection, gateProjection, downProjection)
        );
    }

    private sealed class TestDirectMaterialHost(
        ParameterName upProjection,
        ParameterName gateProjection,
        ParameterName downProjection
    ) : INeuronResetDirectMaterialHost
    {
        public ulong GetExpectedCohortOrdinal(int blockNumber, ulong intermediateIndex)
        {
            return intermediateIndex + CohortOffset;
        }

        public ReadOnlySpan<float> ReadParameterValues(ParameterName parameter, string role)
        {
            return parameter == upProjection ? UpProjection
                : parameter == gateProjection ? GateProjection
                : parameter == downProjection ? DownProjection
                : throw new InvalidOperationException($"Unexpected parameter {parameter.CanonicalName} was read.");
        }
    }
}
