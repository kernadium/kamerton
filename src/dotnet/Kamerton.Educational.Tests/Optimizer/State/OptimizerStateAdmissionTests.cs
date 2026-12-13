using System;
using System.Reflection;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Optimizer.State;
using Kamerton.OptimizerSupport;
using Xunit;
using NonFiniteException = Kamerton.DataTypes.NonFiniteException;

namespace Kamerton.Educational.Tests.Optimizer.State;

/// <summary>Verifies deep optimizer-state authentication and owned record snapshots.</summary>
public sealed class OptimizerStateAdmissionAuthorityTests
{
    /// <summary>Verifies valid owned state is reusable without a second full-state allocation.</summary>
    /// <param name="optimizerVariantValue">The closed optimizer variant value.</param>
    /// <param name="width">The width selecting binary32 or q8 matrix storage.</param>
    [Theory]
    [InlineData((int)OptimizerVariant.AdamW32, 2, Label = "adamw32")]
    [InlineData((int)OptimizerVariant.HybridBlockwiseAdamW8Bit, 64, Label = "hybrid-q8")]
    public void ShouldReturnSameOwnedStateWhenCompleteStateMatchesAuthorities(int optimizerVariantValue, int width)
    {
        // Given: A complete immutable state matching its plan, variant, and parameter generation
        OptimizerVariant variant = (OptimizerVariant)optimizerVariantValue;
        ModelConfiguration model = OptimizerStateRecordTestFixture.Model(
            width,
            width,
            width,
            blockCount: 1,
            width,
            outputBias: true
        );
        ParameterShapePlan plan = ParameterShapePlan.Create(model);
        OptimizerState state = OptimizerStateRecordTestFixture.State(model, variant);

        // When: The reusable boundary deeply authenticates the owned state
        OptimizerState authenticated = OptimizerStateAdmission.Authenticate(
            plan,
            variant,
            state.ParameterGenerationId,
            state
        );

        // Then: The exact immutable object graph is returned without a full-state copy
        Assert.Same(state, authenticated);
        Assert.Same(state.Payload, authenticated.Payload);
        Assert.Same(state.CohortAges, authenticated.CohortAges);
        for (int parameterIndex = 0; parameterIndex < plan.Count; parameterIndex++)
        {
            Assert.Same(state.Payload[parameterIndex], authenticated.Payload[parameterIndex]);
            Assert.Same(state.Payload[parameterIndex].FirstMoment, authenticated.Payload[parameterIndex].FirstMoment);
            Assert.Same(state.Payload[parameterIndex].SecondMoment, authenticated.Payload[parameterIndex].SecondMoment);
        }
    }

    /// <summary>Verifies live optimizer authorities must exactly match the candidate state.</summary>
    /// <param name="authorityMutation">The one expected authority to replace.</param>
    /// <param name="expectedMessage">The exact refusal diagnostic.</param>
    [Theory]
    [InlineData("variant", "Optimizer state variant does not match the expected variant.", Label = "wrong-variant")]
    [InlineData(
        "generation",
        "Optimizer state parameter generation does not match the expected generation.",
        Label = "wrong-generation"
    )]
    public void ShouldRefuseStateWhenExpectedAuthorityDoesNotMatch(string authorityMutation, string expectedMessage)
    {
        // Given: An AdamW32 state and one different live variant or parameter generation authority
        ModelConfiguration model = OptimizerStateRecordTestFixture.SmallModel();
        ParameterShapePlan plan = ParameterShapePlan.Create(model);
        OptimizerState state = OptimizerStateRecordTestFixture.State(model, OptimizerVariant.AdamW32);
        OptimizerVariant expectedVariant =
            authorityMutation == "variant" ? OptimizerVariant.HybridBlockwiseAdamW8Bit : OptimizerVariant.AdamW32;
        OptimizerParameterGenerationId expectedGeneration =
            authorityMutation == "generation"
                ? OptimizerParameterGenerationId.Parse(new string('f', 64))
                : state.ParameterGenerationId;

        // When: The boundary authenticates the state against the different authority
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            OptimizerStateAdmission.Authenticate(plan, expectedVariant, expectedGeneration, state)
        );

        // Then: The complete state is refused at the authority boundary
        Assert.Equal(expectedMessage, error.Message);
    }

    /// <summary>Verifies plan count, name/order, and exact tensor shape remain authenticated.</summary>
    /// <param name="inventoryMutation">The one parameter-inventory mutation to inject.</param>
    /// <param name="expectedMessage">The exact refusal diagnostic.</param>
    [Theory]
    [InlineData(
        "count",
        "Optimizer state does not match the configuration-owned parameter plan.",
        Label = "wrong-count"
    )]
    [InlineData(
        "name-order",
        "Optimizer-state parameter name or order does not match the plan.",
        Label = "wrong-name-order"
    )]
    [InlineData(
        "shape",
        "Optimizer-state moment shape or storage does not match the parameter plan.",
        Label = "wrong-shape"
    )]
    public void ShouldRefuseStateWhenParameterInventoryDoesNotMatchPlan(
        string inventoryMutation,
        string expectedMessage
    )
    {
        // Given: A valid state paired with one wrong plan count, name/order, or tensor shape
        (ParameterShapePlan plan, OptimizerState state) = OptimizerStateAdmissionTestFixture.CreateInventoryMutation(
            inventoryMutation
        );

        // When: The complete payload is authenticated in configuration-owned parameter order
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            OptimizerStateAdmission.Authenticate(plan, OptimizerVariant.AdamW32, state.ParameterGenerationId, state)
        );

        // Then: No state crosses the boundary under an adjacent inventory mutation
        Assert.Equal(expectedMessage, error.Message);
    }
}

/// <summary>Verifies nested payload domains and detached record snapshots.</summary>
public sealed class OptimizerStateAdmissionPayloadTests
{
    /// <summary>Verifies storage eligibility and q8 moment roles cannot be normalized silently.</summary>
    /// <param name="storageMutation">The one representation rule to violate.</param>
    /// <param name="expectedMessage">The exact refusal diagnostic.</param>
    [Theory]
    [InlineData(
        "adamw32-q8",
        "Optimizer-state moment shape or storage does not match the parameter plan.",
        Label = "adamw32-q8-storage"
    )]
    [InlineData(
        "q8-wrong-kind",
        "Optimizer-state moment representation does not match its storage rule.",
        Label = "q8-wrong-moment-kind"
    )]
    public void ShouldRefuseStateWhenMomentStorageViolatesVariantRule(string storageMutation, string expectedMessage)
    {
        // Given: A complete state whose private payload has one invalid storage representation
        (ParameterShapePlan plan, OptimizerState state, OptimizerVariant variant) =
            OptimizerStateAdmissionTestFixture.CreateStorageMutation(storageMutation);

        // When: The boundary derives storage eligibility from the authenticated plan and variant
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            OptimizerStateAdmission.Authenticate(plan, variant, state.ParameterGenerationId, state)
        );

        // Then: The invalid representation is refused instead of being converted
        Assert.Equal(expectedMessage, error.Message);
    }

    /// <summary>Verifies all nested numerical payload classes are inspected directly.</summary>
    /// <param name="payloadMutation">The one owned numerical payload to corrupt.</param>
    /// <param name="expectedMessage">The exact refusal diagnostic.</param>
    [Theory]
    [InlineData("q8-code", "A zero-scale q8 block must use its canonical zero code.", Label = "q8-noncanonical-zero")]
    [InlineData(
        "cohort-age",
        "Cohort products must be finite positive-zero values in [0,1].",
        Label = "cohort-negative-zero"
    )]
    public void ShouldRefuseStateWhenNestedNumericalPayloadIsInvalid(string payloadMutation, string expectedMessage)
    {
        // Given: One otherwise complete owned state with a corrupted moment, q8 block, or age
        (ParameterShapePlan plan, OptimizerState state, OptimizerVariant variant) =
            OptimizerStateAdmissionTestFixture.CreateNumericalMutation(payloadMutation);

        // When: Deep authentication scans every nested owned numerical payload
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            OptimizerStateAdmission.Authenticate(plan, variant, state.ParameterGenerationId, state)
        );

        // Then: The corrupt complete state is refused with its exact domain diagnostic
        Assert.Equal(expectedMessage, error.Message);
    }

    /// <summary>Verifies nonfinite live-state moments retain strict classification.</summary>
    [Fact]
    public void ShouldPreserveStrictFailureClassWhenBinary32MomentIsNonfinite()
    {
        // Given: One otherwise complete state with a nonfinite binary32 moment
        (ParameterShapePlan plan, OptimizerState state, OptimizerVariant variant) =
            OptimizerStateAdmissionTestFixture.CreateNumericalMutation("binary32");

        // When: Deep state admission scans the corrupted numerical payload
        NonFiniteException error = Assert.Throws<NonFiniteException>(() =>
            OptimizerStateAdmission.Authenticate(plan, variant, state.ParameterGenerationId, state)
        );

        // Then: The runner can retain the nonfinite exit classification
        Assert.Contains("Binary32 moment", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Verifies record emission can retain a detached authenticated state snapshot.</summary>
    /// <param name="optimizerVariantValue">The closed optimizer variant value.</param>
    /// <param name="width">The width selecting binary32 or q8 matrix storage.</param>
    [Theory]
    [InlineData((int)OptimizerVariant.AdamW32, 2, Label = "adamw32")]
    [InlineData((int)OptimizerVariant.HybridBlockwiseAdamW8Bit, 64, Label = "hybrid-q8")]
    public void ShouldDetachOwnedCandidateWhenRecordSnapshotIsCreated(int optimizerVariantValue, int width)
    {
        // Given: A complete state whose nested storage remains privately owned
        OptimizerVariant variant = (OptimizerVariant)optimizerVariantValue;
        ModelConfiguration model = OptimizerStateRecordTestFixture.Model(
            width,
            width,
            width,
            blockCount: 1,
            width,
            outputBias: true
        );
        ParameterShapePlan plan = ParameterShapePlan.Create(model);
        OptimizerState source = OptimizerStateRecordTestFixture.State(model, variant);

        // When: Record admission creates its owned snapshot before the source is corrupted
        OptimizerState captured = OptimizerStateAdmission.CaptureForRecordEmission(
            plan,
            variant,
            source.ParameterGenerationId,
            source
        );
        OptimizerStateAdmissionTestFixture.CorruptFirstMoment(source.Payload[0].FirstMoment);
        OptimizerStateAdmissionTestFixture.GetField<float[]>(source.CohortAges, "firstBetaProduct")[0] = 0.5F;

        // Then: Payload, moments, q8 arrays, and cohort ages are deeply detached
        Assert.NotSame(source, captured);
        Assert.NotSame(source.Payload, captured.Payload);
        Assert.NotSame(source.Payload[0].FirstMoment, captured.Payload[0].FirstMoment);
        Assert.NotSame(source.CohortAges, captured.CohortAges);
        Assert.Equal(1.0F, captured.CohortAges.FirstBetaProduct[0]);
        OptimizerStateAdmissionTestFixture.AssertCapturedFirstMomentIsFresh(captured.Payload[0].FirstMoment);
    }
}

internal static class OptimizerStateAdmissionTestFixture
{
    internal static (ParameterShapePlan Plan, OptimizerState State) CreateInventoryMutation(string mutation)
    {
        ModelConfiguration sourceModel = OptimizerStateRecordTestFixture.SmallModel();
        ModelConfiguration targetModel = mutation switch
        {
            "count" => OptimizerStateRecordTestFixture.Model(2, 2, 3, 1, 2, outputBias: false),
            "shape" => OptimizerStateRecordTestFixture.Model(2, 3, 3, 1, 2, outputBias: true),
            _ => sourceModel,
        };
        OptimizerState state = OptimizerStateRecordTestFixture.State(sourceModel, OptimizerVariant.AdamW32);
        if (mutation == "name-order")
        {
            OptimizerParameterMomentState[] entries = GetPayloadEntries(state);
            (entries[0], entries[1]) = (entries[1], entries[0]);
        }

        return (ParameterShapePlan.Create(targetModel), state);
    }

    internal static (ParameterShapePlan Plan, OptimizerState State, OptimizerVariant Variant) CreateStorageMutation(
        string mutation
    )
    {
        OptimizerVariant variant =
            mutation == "adamw32-q8" ? OptimizerVariant.AdamW32 : OptimizerVariant.HybridBlockwiseAdamW8Bit;
        ModelConfiguration model =
            variant == OptimizerVariant.AdamW32
                ? OptimizerStateRecordTestFixture.SmallModel()
                : OptimizerStateRecordTestFixture.HybridModel();
        ParameterShapePlan plan = ParameterShapePlan.Create(model);
        OptimizerState state = OptimizerStateRecordTestFixture.State(model, variant);
        ParameterShapeDescriptor descriptor = plan[0];
        OptimizerMomentKind firstKind =
            mutation == "q8-wrong-kind" ? OptimizerMomentKind.Second : OptimizerMomentKind.First;
        GetPayloadEntries(state)[0] = new OptimizerParameterMomentState(
            descriptor.Name,
            BlockwiseQ8MomentStorage.CreateFresh(descriptor, firstKind),
            BlockwiseQ8MomentStorage.CreateFresh(descriptor, OptimizerMomentKind.Second)
        );
        return (plan, state, variant);
    }

    internal static (ParameterShapePlan Plan, OptimizerState State, OptimizerVariant Variant) CreateNumericalMutation(
        string mutation
    )
    {
        OptimizerVariant variant =
            mutation == "q8-code" ? OptimizerVariant.HybridBlockwiseAdamW8Bit : OptimizerVariant.AdamW32;
        ModelConfiguration model =
            variant == OptimizerVariant.AdamW32
                ? OptimizerStateRecordTestFixture.SmallModel()
                : OptimizerStateRecordTestFixture.HybridModel();
        ParameterShapePlan plan = ParameterShapePlan.Create(model);
        OptimizerState state = OptimizerStateRecordTestFixture.State(model, variant);
        if (mutation == "binary32")
        {
            GetField<float[]>(state.Payload[0].FirstMoment, "values")[0] = float.NaN;
        }
        else if (mutation == "q8-code")
        {
            GetField<byte[]>(state.Payload[0].FirstMoment, "codes")[0] = 0;
        }
        else
        {
            GetField<float[]>(state.CohortAges, "firstBetaProduct")[0] = -0.0F;
        }

        return (plan, state, variant);
    }

    private static OptimizerParameterMomentState[] GetPayloadEntries(OptimizerState state)
    {
        return GetField<OptimizerParameterMomentState[]>(state.Payload, "entries");
    }

    internal static void CorruptFirstMoment(OptimizerMomentStorage moment)
    {
        if (moment is Binary32MomentStorage binary32)
        {
            GetField<float[]>(binary32, "values")[0] = 1.0F;
            return;
        }

        BlockwiseQ8MomentStorage blockwiseQ8 = Assert.IsType<BlockwiseQ8MomentStorage>(moment);
        GetField<byte[]>(blockwiseQ8, "codes")[0] = 0;
        GetField<float[]>(blockwiseQ8, "scales")[0] = 0.5F;
    }

    internal static void AssertCapturedFirstMomentIsFresh(OptimizerMomentStorage moment)
    {
        if (moment is Binary32MomentStorage binary32)
        {
            Assert.Equal(0.0F, binary32.Values[0]);
            return;
        }

        BlockwiseQ8MomentStorage blockwiseQ8 = Assert.IsType<BlockwiseQ8MomentStorage>(moment);
        Assert.Equal(OptimizerQ8Codebooks.SignedZeroCode, blockwiseQ8.Codes[0]);
        Assert.Equal(0.0F, blockwiseQ8.Scales[0]);
    }

    internal static FieldValue GetField<FieldValue>(object owner, string fieldName)
    {
        const BindingFlags PrivateInstance = BindingFlags.Instance | BindingFlags.NonPublic;
        Type? declaringType = owner.GetType();
        while (declaringType is not null)
        {
            FieldInfo? field = declaringType.GetField(fieldName, PrivateInstance);
            if (field is not null)
            {
                return Assert.IsType<FieldValue>(field.GetValue(owner));
            }

            declaringType = declaringType.BaseType;
        }

        throw new InvalidOperationException($"Private test field {fieldName} is absent.");
    }
}
