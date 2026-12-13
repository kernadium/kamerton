using System;
using System.Globalization;
using System.Linq;
using System.Reflection;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Xunit;
using static Kamerton.Educational.Tests.Parameter.Shape.ParameterShapePlanTestData;

namespace Kamerton.Educational.Tests.Parameter.Shape;

/// <summary>Verifies the lazy five-field GRAPH-001 parameter plan.</summary>
public sealed class WhenParameterShapesArePlanned
{
    /// <summary>Verifies exact names, order, shapes, kinds, roles, and block ordinals.</summary>
    [Fact]
    public void ShouldExposeCompleteInventoryWhenOutputBiasIsEnabled()
    {
        // Given: a two-block configuration with the conditional output bias enabled.
        ModelConfiguration configuration = ParameterShapePlanTestData.Configuration(blockCount: 2, outputBias: true);

        // When: its lazy parameter-shape plan is created.
        ParameterShapePlan plan = ParameterShapePlan.Create(configuration);

        // Then: the plan exposes every descriptor in exact GRAPH-001 order.
        Assert.Equal(12, plan.Count);
        AssertCompleteInventoryNames(plan);
        AssertCompleteInventoryDescriptors(plan);
    }

    /// <summary>Verifies the conditional bias entry is absent without changing shared entries.</summary>
    [Fact]
    public void ShouldOmitOnlyOutputBiasWhenOutputBiasIsDisabled()
    {
        // Given: otherwise identical two-block plans with output bias enabled and disabled.
        ParameterShapePlan withBias = ParameterShapePlan.Create(
            ParameterShapePlanTestData.Configuration(blockCount: 2, outputBias: true)
        );
        ParameterShapePlan withoutBias = ParameterShapePlan.Create(
            ParameterShapePlanTestData.Configuration(blockCount: 2, outputBias: false)
        );

        // When: the biasless plan's canonical names are projected.
        string[] sharedNames = [.. withoutBias.Select(entry => entry.Name.CanonicalName)];

        // Then: only output bias is absent and all shared entries preserve order.
        Assert.Equal(11, withoutBias.Count);
        Assert.Equal([.. withBias.Take(withBias.Count - 1).Select(entry => entry.Name.CanonicalName)], sharedNames);
        Assert.DoesNotContain("output_projection.bias", sharedNames);
    }

    /// <summary>Verifies maximum block count remains indexable without eager descriptor storage.</summary>
    [Fact]
    public void ShouldRetainConstantMemoryWhenMaximumBlockCountIsPlanned()
    {
        // Given: a maximum-block configuration with unit-width matrix dimensions.
        ModelConfiguration configuration = ParameterShapePlanTestData.Configuration(
            blockCount: 100_000_000,
            outputBias: true,
            modelWidth: 1,
            intermediateWidth: 1
        );

        // When: terminal descriptors and the plan's private storage fields are inspected.
        ParameterShapePlan plan = ParameterShapePlan.Create(configuration);
        ParameterShapeDescriptor lastBlock = plan[400_000_000];
        ParameterShapeDescriptor last = plan[^1];
        FieldInfo[] fields = typeof(ParameterShapePlan).GetFields(BindingFlags.Instance | BindingFlags.NonPublic);

        // Then: maximum indices resolve while shape-only admission retains no descriptor allocation.
        Assert.Equal(400_000_004, plan.Count);
        Assert.Equal("blocks.99999999.down_projection.weight", lastBlock.Name.CanonicalName);
        Assert.Equal("output_projection.bias", last.Name.CanonicalName);
        Assert.Equal(2, fields.Length);
        Assert.Same(
            configuration,
            Assert.Single(fields, field => field.FieldType == typeof(ModelConfiguration)).GetValue(plan)
        );
        Assert.Null(
            Assert.Single(fields, field => field.FieldType == typeof(ParameterShapeDescriptor[])).GetValue(plan)
        );
    }

    /// <summary>
    /// Admitted executions reuse each materialized descriptor without changing the lazy forecast plan.
    /// </summary>
    [Fact]
    public void ShouldReuseDescriptorsWhenAnAdmittedInventoryIsCaptured()
    {
        // Given: A small lazy plan whose descriptors already define the canonical inventory.
        ParameterShapePlan forecast = ParameterShapePlan.Create(
            ParameterShapePlanTestData.Configuration(blockCount: 2, outputBias: true)
        );
        // When: An admitted execution explicitly captures that inventory once.
        ParameterShapePlan captured = forecast.CaptureDescriptors();
        // Then: All values agree, cached identities repeat, and recapture does not allocate another plan.
        Assert.Equal(forecast.ToArray(), captured.ToArray());
        Assert.Same(captured, captured.CaptureDescriptors());
        Assert.Same(captured[0], captured[0]);
        Assert.NotSame(forecast[0], forecast[0]);
    }

    /// <summary>Verifies block digits stay ASCII under a non-Latin host culture.</summary>
    [Fact]
    public void ShouldRenderAsciiBlockDigitsWhenCurrentCultureUsesOtherDigits()
    {
        // Given: an Arabic host culture whose native digits are non-ASCII.
        CultureInfo previous = CultureInfo.CurrentCulture;
        CultureInfo.CurrentCulture = CultureInfo.GetCultureInfo("ar-EG");

        try
        {
            // When: the final block's normalization descriptor name is rendered.
            ParameterShapeDescriptor descriptor = ParameterShapePlan.Create(
                ParameterShapePlanTestData.Configuration(blockCount: 13, outputBias: false)
            )[49];

            // Then: the canonical block ordinal uses eight ASCII digits.
            Assert.Equal("blocks.00000012.normalization_scale", descriptor.Name.CanonicalName);
        }
        finally
        {
            CultureInfo.CurrentCulture = previous;
        }
    }

    /// <summary>Verifies repeated indexing is deterministic and bounds are checked.</summary>
    [Fact]
    public void ShouldReturnStableDescriptorWhenSameIndexIsReadRepeatedly()
    {
        // Given: a two-block parameter plan and one interior descriptor index.
        ParameterShapePlan plan = ParameterShapePlan.Create(
            ParameterShapePlanTestData.Configuration(blockCount: 2, outputBias: false)
        );

        // When: the same lazy descriptor index is read twice.
        ParameterShapeDescriptor first = plan[7];
        ParameterShapeDescriptor second = plan[7];

        // Then: both reads expose identical five-field metadata.
        AssertDescriptor(
            second,
            first.Name.CanonicalName,
            first.Shape.Dimensions.ToArray(),
            first.Kind,
            first.GraphRole,
            first.BlockOrdinal
        );
    }

    /// <summary>Verifies indexes outside the complete inventory are rejected.</summary>
    [Fact]
    public void ShouldRejectIndexWhenOutsideCompleteInventory()
    {
        // Given: a complete two-block parameter plan.
        ParameterShapePlan plan = ParameterShapePlan.Create(
            ParameterShapePlanTestData.Configuration(blockCount: 2, outputBias: false)
        );

        // When: indices immediately below and above its inventory are prepared for access.
        void ReadBelowInventory()
        {
            _ = plan[-1];
        }

        void ReadAboveInventory()
        {
            _ = plan[plan.Count];
        }

        // Then: both out-of-range accesses are rejected.
        Assert.Throws<ArgumentOutOfRangeException>(ReadBelowInventory);
        Assert.Throws<ArgumentOutOfRangeException>(ReadAboveInventory);
    }
}

/// <summary>Verifies names and descriptors cannot carry contradictory GRAPH-001 metadata.</summary>
public sealed class WhenGraphParameterMetadataIsValidated
{
    /// <summary>Verifies parameter names have structural value equality.</summary>
    [Fact]
    public void ShouldCompareEqualWhenCanonicalParameterNamesMatch()
    {
        // Given: two independently constructed canonical parameter names with identical text.
        ParameterName first = new("blocks.00000001.gate_projection.weight");
        ParameterName second = new("blocks.00000001.gate_projection.weight");

        // When: the structural name values are compared.
        bool equal = first == second;

        // Then: equality and hash codes agree for the matching names.
        Assert.True(equal);
        Assert.Equal(first.GetHashCode(), second.GetHashCode());
    }

    /// <summary>Verifies malformed names cannot enter the GRAPH-001 inventory.</summary>
    [Theory]
    [InlineData("blocks.0000000.normalization_scale", Label = "seven-digits")]
    [InlineData("blocks.000000000.normalization_scale", Label = "nine-digits")]
    [InlineData(
        "blocks.\u0660\u0660\u0660\u0660\u0660\u0660\u0660\u0660.normalization_scale",
        Label = "non-ascii-digits"
    )]
    [InlineData("blocks.00000000.unknown", Label = "unknown-suffix")]
    [InlineData("output_projection.weight.trailing", Label = "trailing-text")]
    public void ShouldRejectNameWhenCanonicalParameterGrammarIsMalformed(string canonicalName)
    {
        // Given: a malformed canonical-name spelling and the ParameterName constructor.
        static ParameterName Create(string value)
        {
            return new ParameterName(value);
        }

        // When: construction attempts to admit the malformed name.
        ModelConfigurationException error = Assert.Throws<ModelConfigurationException>(() => Create(canonicalName));

        // Then: validation identifies the canonical-name argument.
        Assert.Equal("canonicalName", error.ParamName);
    }

    /// <summary>Verifies no caller-carried descriptor field can contradict another field.</summary>
    [Theory]
    [InlineData("kind", "inconsistent", Label = "kind")]
    [InlineData("role", "inconsistent", Label = "role")]
    [InlineData("rank", "inconsistent", Label = "shape-rank")]
    [InlineData("block-ordinal", "inconsistent", Label = "block-ordinal")]
    [InlineData("fixed-block-ordinal", "must be absent", Label = "fixed-block-ordinal")]
    public void ShouldRejectDescriptorWhenFiveFieldRelationshipIsInconsistent(string mutation, string expectedMessage)
    {
        // Given: valid names and shapes plus one inconsistent descriptor-field mutation.
        ParameterName inputName = new("input_projection.weight");
        ParameterName blockName = new("blocks.00000000.up_projection.weight");
        TensorShape matrixShape = new([2, 3]);
        TensorShape vectorShape = new([2]);

        // When: the contradictory descriptor construction is attempted.
        Action construction = mutation switch
        {
            "kind" => () =>
                GC.KeepAlive(
                    new ParameterShapeDescriptor(
                        inputName,
                        matrixShape,
                        ParameterKind.Bias,
                        GraphParameterRole.InputProjectionWeight,
                        null
                    )
                ),
            "role" => () =>
                GC.KeepAlive(
                    new ParameterShapeDescriptor(
                        inputName,
                        matrixShape,
                        ParameterKind.MatrixWeight,
                        GraphParameterRole.OutputProjectionWeight,
                        null
                    )
                ),
            "rank" => () =>
                GC.KeepAlive(
                    new ParameterShapeDescriptor(
                        inputName,
                        vectorShape,
                        ParameterKind.MatrixWeight,
                        GraphParameterRole.InputProjectionWeight,
                        null
                    )
                ),
            "block-ordinal" => () =>
                GC.KeepAlive(
                    new ParameterShapeDescriptor(
                        blockName,
                        matrixShape,
                        ParameterKind.MatrixWeight,
                        GraphParameterRole.BlockUpProjectionWeight,
                        1
                    )
                ),
            _ => () =>
                GC.KeepAlive(
                    new ParameterShapeDescriptor(
                        inputName,
                        matrixShape,
                        ParameterKind.MatrixWeight,
                        GraphParameterRole.InputProjectionWeight,
                        0
                    )
                ),
        };

        ModelConfigurationException error = Assert.Throws<ModelConfigurationException>(construction);

        // Then: validation reports the expected five-field inconsistency.
        Assert.Contains(expectedMessage, error.Message, StringComparison.OrdinalIgnoreCase);
    }
}

/// <summary>Verifies the random-matrix projection is complete and canonically ordered.</summary>
public sealed class WhenRandomMatrixDescriptorsAreProjected
{
    /// <summary>Verifies the plan projects only matrices in exact GRAPH-001 order.</summary>
    [Fact]
    public void ShouldReturnCanonicalMatrixDescriptorsWhenMatrixProjectionIsRequested()
    {
        // Given: a complete biased plan containing deterministic and random parameters.
        ParameterShapePlan plan = ParameterShapePlan.Create(
            ParameterShapePlanTestData.Configuration(blockCount: 2, outputBias: true)
        );

        // When: every random-matrix descriptor is projected by matrix index.
        string[] matrixNames = new string[plan.MatrixCount];
        for (int matrixIndex = 0; matrixIndex < plan.MatrixCount; matrixIndex++)
        {
            ParameterShapeDescriptor descriptor = plan.GetMatrixDescriptor(matrixIndex);
            Assert.Equal(ParameterKind.MatrixWeight, descriptor.Kind);
            matrixNames[matrixIndex] = descriptor.Name.CanonicalName;
        }

        // Then: only matrices appear in canonical order with bounded projection indices.
        Assert.Equal(
            [
                "input_projection.weight",
                "blocks.00000000.up_projection.weight",
                "blocks.00000000.gate_projection.weight",
                "blocks.00000000.down_projection.weight",
                "blocks.00000001.up_projection.weight",
                "blocks.00000001.gate_projection.weight",
                "blocks.00000001.down_projection.weight",
                "output_projection.weight",
            ],
            matrixNames
        );
        Assert.Throws<ArgumentOutOfRangeException>(() => plan.GetMatrixDescriptor(-1));
        Assert.Throws<ArgumentOutOfRangeException>(() => plan.GetMatrixDescriptor(plan.MatrixCount));
    }
}

internal static class ParameterShapePlanTestData
{
    internal static void AssertCompleteInventoryNames(ParameterShapePlan plan)
    {
        Assert.Equal(
            [
                "input_projection.weight",
                "blocks.00000000.normalization_scale",
                "blocks.00000000.up_projection.weight",
                "blocks.00000000.gate_projection.weight",
                "blocks.00000000.down_projection.weight",
                "blocks.00000001.normalization_scale",
                "blocks.00000001.up_projection.weight",
                "blocks.00000001.gate_projection.weight",
                "blocks.00000001.down_projection.weight",
                "final_normalization.normalization_scale",
                "output_projection.weight",
                "output_projection.bias",
            ],
            [.. plan.Select(entry => entry.Name.CanonicalName)]
        );
    }

    internal static void AssertCompleteInventoryDescriptors(ParameterShapePlan plan)
    {
        AssertDescriptor(
            plan[0],
            "input_projection.weight",
            [5, 3],
            ParameterKind.MatrixWeight,
            GraphParameterRole.InputProjectionWeight,
            null
        );
        AssertDescriptor(
            plan[1],
            "blocks.00000000.normalization_scale",
            [5],
            ParameterKind.NormalizationScale,
            GraphParameterRole.BlockNormalizationScale,
            0
        );
        AssertDescriptor(
            plan[2],
            "blocks.00000000.up_projection.weight",
            [7, 5],
            ParameterKind.MatrixWeight,
            GraphParameterRole.BlockUpProjectionWeight,
            0
        );
        AssertDescriptor(
            plan[3],
            "blocks.00000000.gate_projection.weight",
            [7, 5],
            ParameterKind.MatrixWeight,
            GraphParameterRole.BlockGateProjectionWeight,
            0
        );
        AssertDescriptor(
            plan[4],
            "blocks.00000000.down_projection.weight",
            [5, 7],
            ParameterKind.MatrixWeight,
            GraphParameterRole.BlockDownProjectionWeight,
            0
        );
        AssertDescriptor(
            plan[5],
            "blocks.00000001.normalization_scale",
            [5],
            ParameterKind.NormalizationScale,
            GraphParameterRole.BlockNormalizationScale,
            1
        );
        AssertDescriptor(
            plan[9],
            "final_normalization.normalization_scale",
            [5],
            ParameterKind.NormalizationScale,
            GraphParameterRole.FinalNormalizationScale,
            null
        );
        AssertDescriptor(
            plan[10],
            "output_projection.weight",
            [11, 5],
            ParameterKind.MatrixWeight,
            GraphParameterRole.OutputProjectionWeight,
            null
        );
        AssertDescriptor(
            plan[11],
            "output_projection.bias",
            [11],
            ParameterKind.Bias,
            GraphParameterRole.OutputProjectionBias,
            null
        );
    }

    internal static void AssertDescriptor(
        ParameterShapeDescriptor descriptor,
        string name,
        ulong[] dimensions,
        ParameterKind kind,
        GraphParameterRole graphRole,
        int? blockOrdinal
    )
    {
        Assert.Equal(name, descriptor.Name.CanonicalName);
        Assert.Equal(dimensions, descriptor.Shape.Dimensions.ToArray());
        Assert.Equal(kind, descriptor.Kind);
        Assert.Equal(graphRole, descriptor.GraphRole);
        Assert.Equal(blockOrdinal, descriptor.BlockOrdinal);
    }

    internal static ModelConfiguration Configuration(
        int blockCount,
        bool outputBias,
        int modelWidth = 5,
        int intermediateWidth = 7
    )
    {
        return new ModelConfiguration(
            inputWidth: 3,
            modelWidth: modelWidth,
            intermediateWidth: intermediateWidth,
            blockCount: blockCount,
            outputWidth: 11,
            outputBias: outputBias,
            rmsEpsilon: 1.0E-6
        );
    }
}
