using System;
using System.Collections.Generic;
using System.Security.Cryptography;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Optimizer;
using Kamerton.OptimizerSupport;
using Kamerton.OptimizerSupport.Reset;
using Xunit;
using NonFiniteException = Kamerton.DataTypes.NonFiniteException;

namespace Kamerton.Educational.Tests.Neurons.ResetMaterial;

/// <summary>Verifies complete authentication of the optimizer-owned reset-material seam.</summary>
public sealed class WhenNeuronResetMaterialIsAuthenticated
{
    /// <summary>Verifies exact immutable provider bytes decode into private fp32 slices.</summary>
    [Fact]
    public void ShouldDecodePrivateSlicesWhenCompleteResultMatchesRequest()
    {
        // Given: one valid optimizer-derived request and a complete provider result
        NeuronResetMaterialTestContext context = NeuronResetMaterialTestContext.Create();
        NeuronResetMaterialResult result = context.CreateResult(context.Request, upValues: [1.25F, -2.0F]);

        // When: every request, identity, slice, byte count, digest, and value authenticates
        IReadOnlyList<AuthenticatedNeuronResetSlice> decoded = ResetSliceAuthentication.AuthenticateAndDecodeResult(
            context.Plan,
            context.Generation,
            context.Request,
            result
        );

        // Then: one exact nonaliasing slice candidate is returned
        AuthenticatedNeuronResetSlice slice = Assert.Single(decoded);
        Assert.Equal(context.Selection, slice.Selection);
        Assert.Equal([1.25F, -2.0F], slice.UpProjectionRow.ToArray());
        Assert.Equal([3.0F, 4.0F], slice.GateProjectionRow.ToArray());
        Assert.Equal([-5.0F, 6.0F], slice.DownProjectionColumn.ToArray());
    }

    /// <summary>Verifies every consumed provider identity remains request-bound.</summary>
    [Theory]
    [InlineData("provider", Label = "provider-identity")]
    [InlineData("seed", Label = "seed-identity")]
    [InlineData("route", Label = "route-identity")]
    [InlineData("lineage", Label = "lineage-identity")]
    public void ShouldRejectResultWhenConsumedIdentityDiffers(string changedIdentity)
    {
        // Given: one result with exactly one consumed identity changed
        NeuronResetMaterialTestContext context = NeuronResetMaterialTestContext.Create();
        NeuronResetMaterialResult result = context.CreateResult(context.Request, changedIdentity: changedIdentity);

        // When: the optimizer authenticates the provider boundary
        void Authenticate()
        {
            _ = ResetSliceAuthentication.AuthenticateAndDecodeResult(
                context.Plan,
                context.Generation,
                context.Request,
                result
            );
        }

        // Then: the changed identity refuses before decoded material is exposed
        Assert.Throws<OptimizerException>(Authenticate);
    }

    /// <summary>Verifies value-equal echoes pass while changed fields refuse.</summary>
    [Fact]
    public void ShouldRejectResultWhenRequestEchoChanges()
    {
        // Given: a separately captured echo with one changed configuration digest
        NeuronResetMaterialTestContext context = NeuronResetMaterialTestContext.Create();
        NeuronResetMaterialRequest changedEcho = context.CreateRequest(configurationSha256: new string('f', 64));
        NeuronResetMaterialResult result = context.CreateResult(changedEcho);

        // When: the optimizer compares the full echo field by field
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            ResetSliceAuthentication.AuthenticateAndDecodeResult(
                context.Plan,
                context.Generation,
                context.Request,
                result
            )
        );

        // Then: no slice is admitted from the mismatched echo
        Assert.Contains("echo", error.Message, StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>Verifies exact payload bytes remain bound to their supplied digest.</summary>
    [Fact]
    public void ShouldRejectTensorWhenPayloadDigestDiffers()
    {
        // Given: complete metadata but a forged digest for one row
        NeuronResetMaterialTestContext context = NeuronResetMaterialTestContext.Create();
        NeuronResetMaterialResult result = context.CreateResult(context.Request, upPayloadSha256: new string('0', 64));

        // When: the optimizer hashes the immutable little-endian bytes
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            ResetSliceAuthentication.AuthenticateAndDecodeResult(
                context.Plan,
                context.Generation,
                context.Request,
                result
            )
        );

        // Then: the forged bytes are refused before a candidate exists
        Assert.Contains("SHA-256", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Verifies nonfinite provider values retain the numerical failure classification.</summary>
    [Fact]
    public void ShouldClassifyNonfiniteWhenPayloadContainsInfinity()
    {
        // Given: correctly hashed binary32 bytes containing positive infinity
        NeuronResetMaterialTestContext context = NeuronResetMaterialTestContext.Create();
        NeuronResetMaterialResult result = context.CreateResult(
            context.Request,
            upValues: [float.PositiveInfinity, 0.0F]
        );

        // When: the optimizer decodes and classifies each binary32 value
        void Authenticate()
        {
            _ = ResetSliceAuthentication.AuthenticateAndDecodeResult(
                context.Plan,
                context.Generation,
                context.Request,
                result
            );
        }

        // Then: nonfinite remains distinguishable from malformed metadata
        Assert.Throws<NonFiniteException>(Authenticate);
    }

    /// <summary>Verifies caller-owned request and payload arrays cannot mutate captured DTOs.</summary>
    [Fact]
    public void ShouldRetainCapturedValuesWhenCallerMutatesSourceArrays()
    {
        // Given: mutable selection and payload arrays passed into immutable boundary values
        NeuronResetMaterialTestContext context = NeuronResetMaterialTestContext.Create();
        NeuronResetSelection[] selections = [context.Selection];
        byte[] payload = NeuronResetMaterialTestContext.Encode([1.25F, -2.0F]);
        NeuronResetMaterialRequest request = context.CreateRequest(selections: selections);
        NeuronResetTensorMaterial tensor = new(
            context.Up.Name.CanonicalName,
            NeuronResetTensorAxis.Row,
            context.Selection.IntermediateIndex,
            2,
            2,
            payload,
            Convert.ToHexStringLower(SHA256.HashData(payload))
        );

        // When: each caller-owned array is changed after construction
        selections[0] = new NeuronResetSelection(0, 2, context.Selection.UpdateCohortOrdinal + 1, 1);
        Array.Fill(payload, (byte)0);

        // Then: both boundary values retain their independently captured inputs
        Assert.Equal(context.Selection, Assert.Single(request.Selections));
        Assert.NotEqual(payload, tensor.LittleEndianBinary32Payload.ToArray());
        Assert.Equal(
            typeof(ReadOnlySpan<byte>),
            typeof(NeuronResetTensorMaterial)
                .GetProperty(
                    nameof(NeuronResetTensorMaterial.LittleEndianBinary32Payload),
                    System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic
                )!
                .PropertyType
        );
        System.Reflection.ConstructorInfo constructor = Assert.Single(
            typeof(AuthenticatedNeuronResetSlice).GetConstructors(
                System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic
            )
        );
        Assert.True(constructor.IsPrivate);
    }

    /// <summary>Verifies every result inventory and tensor coordinate remains request-bound.</summary>
    /// <param name="mutation">The single malformed result field.</param>
    [Theory]
    [InlineData("empty-inventory", Label = "empty-inventory")]
    [InlineData("extra-inventory", Label = "extra-inventory")]
    [InlineData("selection", Label = "selection-binding")]
    [InlineData("parameter-name", Label = "tensor-parameter-name")]
    [InlineData("axis", Label = "tensor-axis")]
    [InlineData("fixed-index", Label = "tensor-fixed-index")]
    [InlineData("extent", Label = "tensor-extent")]
    [InlineData("element-count", Label = "tensor-element-count")]
    [InlineData("payload-length", Label = "tensor-payload-length")]
    public void ShouldRejectResultWhenInventoryOrTensorMetadataDiffers(string mutation)
    {
        // Given: one provider result with exactly one inventory or tensor binding changed
        NeuronResetMaterialTestContext context = NeuronResetMaterialTestContext.Create();
        NeuronResetMaterialResult result = context.CreateMalformedResult(mutation);

        // When: the complete result is authenticated before reset-state construction
        void Authenticate()
        {
            _ = ResetSliceAuthentication.AuthenticateAndDecodeResult(
                context.Plan,
                context.Generation,
                context.Request,
                result
            );
        }

        // Then: no branded decoded slice escapes the malformed boundary
        Assert.Throws<OptimizerException>(Authenticate);
    }
}

internal sealed class NeuronResetMaterialTestContext
{
    private const string ConfigurationSha256 = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    private const string LineageSha256 = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    private const string SeedIdentity = "0x0000000000000123";

    private NeuronResetMaterialTestContext(
        ParameterShapePlan plan,
        OptimizerParameterGenerationId generation,
        NeuronResetSelection selection,
        ParameterShapeDescriptor up,
        ParameterShapeDescriptor gate,
        ParameterShapeDescriptor down
    )
    {
        Plan = plan;
        Generation = generation;
        Selection = selection;
        Up = up;
        Gate = gate;
        Down = down;
        Request = CreateRequest();
    }

    internal ParameterShapeDescriptor Down { get; }

    internal ParameterShapeDescriptor Gate { get; }

    internal OptimizerParameterGenerationId Generation { get; }

    internal ParameterShapePlan Plan { get; }

    internal NeuronResetMaterialRequest Request { get; }

    internal NeuronResetSelection Selection { get; }

    internal ParameterShapeDescriptor Up { get; }

    internal static NeuronResetMaterialTestContext Create()
    {
        ParameterShapePlan plan = ParameterShapePlan.Create(
            new ModelConfiguration(
                inputWidth: 2,
                modelWidth: 2,
                intermediateWidth: 3,
                blockCount: 1,
                outputWidth: 1,
                outputBias: false,
                rmsEpsilon: 1.0E-6
            )
        );
        OptimizerCohortLayout layout = OptimizerCohortLayout.Create(plan);
        NeuronResetSelection selection = new(0, 1, layout.GetIntermediateCohortOrdinal(0, 1), 1);
        return new NeuronResetMaterialTestContext(
            plan,
            OptimizerParameterGenerationId.Parse(new string('c', 64)),
            selection,
            Find(plan, GraphParameterRole.BlockUpProjectionWeight),
            Find(plan, GraphParameterRole.BlockGateProjectionWeight),
            Find(plan, GraphParameterRole.BlockDownProjectionWeight)
        );
    }

    internal NeuronResetMaterialRequest CreateRequest(
        string configurationIdentity = NeuronResetMaterialContract.ConfigurationIdentity,
        string configurationSha256 = ConfigurationSha256,
        OptimizerParameterGenerationId? generation = null,
        string parameterSeedIdentity = SeedIdentity,
        string initializationLineageIdentitySha256 = LineageSha256,
        IReadOnlyList<NeuronResetSelection>? selections = null,
        string? prngSemanticsId = null
    )
    {
        return new NeuronResetMaterialRequest(
            configurationIdentity,
            configurationSha256,
            generation ?? Generation,
            parameterSeedIdentity,
            initializationLineageIdentitySha256,
            selections ?? [Selection],
            prngSemanticsId ?? NeuronResetMaterialContract.PrngSemanticsId
        );
    }

    internal NeuronResetMaterialResult CreateResult(
        NeuronResetMaterialRequest request,
        string? changedIdentity = null,
        float[]? upValues = null,
        string? upPayloadSha256 = null
    )
    {
        NeuronResetTensorMaterial up = Tensor(Up, NeuronResetTensorAxis.Row, upValues ?? [1.0F, 2.0F], upPayloadSha256);
        return new NeuronResetMaterialResult(
            request,
            changedIdentity == "provider" ? "bad-provider" : NeuronResetMaterialContract.ProviderIdentity,
            changedIdentity == "seed" ? "bad-seed" : SeedIdentity,
            changedIdentity == "route" ? "bad-route" : NeuronResetMaterialContract.RouteIdentity,
            changedIdentity == "lineage" ? new string('d', 64) : LineageSha256,
            [
                new NeuronResetSliceMaterial(
                    Selection,
                    up,
                    Tensor(Gate, NeuronResetTensorAxis.Row, [3.0F, 4.0F]),
                    Tensor(Down, NeuronResetTensorAxis.Column, [-5.0F, 6.0F])
                ),
            ]
        );
    }

    internal NeuronResetMaterialResult CreateMalformedResult(string mutation)
    {
        NeuronResetTensorMaterial up = CreateMalformedUpTensor(mutation);
        NeuronResetSelection boundSelection =
            mutation == "selection"
                ? new NeuronResetSelection(
                    Selection.BlockNumber,
                    Selection.IntermediateIndex,
                    Selection.UpdateCohortOrdinal,
                    Selection.ResetGeneration + 1
                )
                : Selection;
        NeuronResetSliceMaterial slice = new(
            boundSelection,
            up,
            Tensor(Gate, NeuronResetTensorAxis.Row, [3.0F, 4.0F]),
            Tensor(Down, NeuronResetTensorAxis.Column, [-5.0F, 6.0F])
        );
        IReadOnlyList<NeuronResetSliceMaterial> slices = mutation switch
        {
            "empty-inventory" => [],
            "extra-inventory" => [slice, slice],
            _ => [slice],
        };
        return new NeuronResetMaterialResult(
            Request,
            NeuronResetMaterialContract.ProviderIdentity,
            SeedIdentity,
            NeuronResetMaterialContract.RouteIdentity,
            LineageSha256,
            slices
        );
    }

    internal NeuronResetSelection SelectionAt(int blockNumber, int intermediateIndex, ulong? cohortOrdinal = null)
    {
        ulong derived = OptimizerCohortLayout
            .Create(Plan)
            .GetIntermediateCohortOrdinal(blockNumber, checked((ulong)intermediateIndex));
        return new NeuronResetSelection(blockNumber, intermediateIndex, cohortOrdinal ?? derived, resetGeneration: 1);
    }

    internal static byte[] Encode(ReadOnlySpan<float> values)
    {
        return OptimizerStateRecordPayload.EncodeBinary32(values);
    }

    private NeuronResetTensorMaterial Tensor(
        ParameterShapeDescriptor descriptor,
        NeuronResetTensorAxis axis,
        float[] values,
        string? digest = null
    )
    {
        byte[] payload = Encode(values);
        return new NeuronResetTensorMaterial(
            descriptor.Name.CanonicalName,
            axis,
            Selection.IntermediateIndex,
            (ulong)values.Length,
            (ulong)values.Length,
            payload,
            digest ?? Convert.ToHexStringLower(SHA256.HashData(payload))
        );
    }

    private NeuronResetTensorMaterial CreateMalformedUpTensor(string mutation)
    {
        byte[] payload = Encode([1.0F, 2.0F]);
        if (mutation == "payload-length")
        {
            payload = payload[..^sizeof(float)];
        }

        return new NeuronResetTensorMaterial(
            mutation == "parameter-name" ? Gate.Name.CanonicalName : Up.Name.CanonicalName,
            mutation == "axis" ? NeuronResetTensorAxis.Column : NeuronResetTensorAxis.Row,
            mutation == "fixed-index" ? Selection.IntermediateIndex + 1 : Selection.IntermediateIndex,
            mutation == "extent" ? 3UL : 2UL,
            mutation == "element-count" ? 3UL : 2UL,
            payload,
            Convert.ToHexStringLower(SHA256.HashData(payload))
        );
    }

    private static ParameterShapeDescriptor Find(ParameterShapePlan plan, GraphParameterRole role)
    {
        for (int index = 0; index < plan.Count; index++)
        {
            if (plan[index].GraphRole == role)
            {
                return plan[index];
            }
        }

        throw new InvalidOperationException($"Test plan lacks {role}.");
    }
}
