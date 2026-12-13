using System;
using System.Collections.Generic;
using Kamerton.Contracts.Semantics;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Runner;
using Xunit;

namespace Kamerton.Educational.Tests.DataType;

/// <summary>Verifies authenticated conversion-route resolution and typed refusal.</summary>
public sealed class WhenConversionBindingIsResolved
{
    /// <summary>Verifies both admitted routes carry the complete authenticated identity.</summary>
    /// <param name="destinationDtype">The authenticated destination dtype token.</param>
    /// <param name="expectedRouteId">The exact direct-RNE route identity.</param>
    [Theory]
    [InlineData("fp32", "fp64_to_fp32_direct_rne_v1", Label = "fp64_to_fp32_direct_rne_v1")]
    [InlineData("bf16", "fp64_to_bf16_direct_rne_v1", Label = "fp64_to_bf16_direct_rne_v1")]
    public void ShouldReturnFullAssetAndRouteIdentityWhenExactRouteIsAdmitted(
        string destinationDtype,
        string expectedRouteId
    )
    {
        // Given: an admitted destination and its expected authenticated route identity
        ElementDType destination = DataTypeBindingTokens.RequireDType(destinationDtype);
        DataTypeBindingCompositionRoot compositionRoot = ConversionBindingTestContext.CreatePort(
            destination,
            conversionCapability: true
        );
        ScalarConversionKatRouteIdentity expectedRoute =
            destinationDtype == "fp32"
                ? ScalarConversionKatFixture.Binary32RouteIdentity
                : ScalarConversionKatFixture.BFloat16RouteIdentity;

        // When: the configured conversion binding is resolved
        DataTypeBindingResolution<ConversionBindingResult> resolution = compositionRoot.ResolveConfiguredConversion();

        // Then: the result carries the exact request, provider, asset, and route identity
        Assert.Null(resolution.Refusal);
        ConversionBindingResult result = Assert.IsType<ConversionBindingResult>(resolution.Value);
        Assert.Equal(ElementDType.Binary64, result.ExactRequestEcho.SourceDType);
        Assert.Equal(destination, result.ExactRequestEcho.DestinationDType);
        Assert.Equal(EducationalExecutionCatalog.ProviderId, result.ProviderIdentity);
        Assert.Equal(ScalarConversionKatFixture.Identity, result.ResolvedRouteIdentity.AssetIdentity);
        Assert.Equal(expectedRoute, result.ResolvedRouteIdentity.RouteIdentity);
        Assert.Equal(
            "spec/assets/conversion-kat/scalar-conversion-kat.v1.json",
            result.ResolvedRouteIdentity.AssetIdentity.SourcePath
        );
        Assert.Equal(
            ScalarConversionKatFixture.Identity.ByteCount,
            result.ResolvedRouteIdentity.AssetIdentity.ByteCount
        );
        Assert.Equal(ScalarConversionKatFixture.Identity.Sha256, result.ResolvedRouteIdentity.AssetIdentity.Sha256);
        Assert.Equal(expectedRouteId, result.ResolvedRouteIdentity.RouteIdentity.RouteId);
        Assert.Equal(result.ResolvedRouteIdentity, result.Binding.CreateExecutedRouteDisclosure());
    }

    /// <summary>Verifies the closed registered dtype product admits no third conversion route.</summary>
    [Fact]
    public void ShouldAdmitExactlyTwoRoutesWhenEveryRegisteredDTypePairIsResolved()
    {
        // Given: every registered dtype and both configured conversion destinations
        List<(ElementDType Source, ElementDType Destination)> admitted = [];
        ElementDType[] registeredDtypes = Enum.GetValues<ElementDType>();
        ElementDType[] configuredDestinations = [ElementDType.BFloat16, ElementDType.Binary32];

        // When: every source-destination pair is resolved through the composition root
        foreach (ElementDType sourceDtype in registeredDtypes)
        {
            TensorView source = ConversionBindingTestContext.CreateScalarView(sourceDtype);
            foreach (ElementDType destinationDtype in configuredDestinations)
            {
                DataTypeBindingCompositionRoot compositionRoot = ConversionBindingTestContext.CreatePort(
                    destinationDtype,
                    conversionCapability: true
                );
                DataTypeBindingResolution<ConversionBindingResult> resolution = compositionRoot.ResolveTensorConversion(
                    source
                );
                if (resolution.Value is not null)
                {
                    admitted.Add((sourceDtype, destinationDtype));
                    Assert.Null(resolution.Refusal);
                }
                else
                {
                    Assert.Equal(
                        DataTypeBindingCompositionRoot.ConversionTupleUnsupported,
                        Assert.IsType<DataTypeCapabilityRefusal>(resolution.Refusal).ReasonCode
                    );
                }
            }
        }

        // Then: only the two binary64 direct-RNE routes are admitted
        Assert.Equal(
            [(ElementDType.Binary64, ElementDType.BFloat16), (ElementDType.Binary64, ElementDType.Binary32)],
            admitted
        );
    }

    /// <summary>Verifies that a known but unadmitted pair is classified as capability refusal.</summary>
    [Fact]
    public void ShouldReturnTypedRefusalWhenRegisteredDTypesFormUnadmittedPair()
    {
        // Given: a registered binary32 source and an unadmitted bfloat16 destination
        TensorView source = ConversionBindingTestContext.CreateScalarView(ElementDType.Binary32);
        DataTypeBindingCompositionRoot compositionRoot = ConversionBindingTestContext.CreatePort(
            ElementDType.BFloat16,
            conversionCapability: false
        );

        // When: tensor conversion resolution is requested
        DataTypeBindingResolution<ConversionBindingResult> resolution = compositionRoot.ResolveTensorConversion(source);

        // Then: resolution returns a typed unsupported-tuple capability refusal
        Assert.Null(resolution.Value);
        DataTypeCapabilityRefusal refusal = Assert.IsType<DataTypeCapabilityRefusal>(resolution.Refusal);
        Assert.Equal(DataTypeBindingCompositionRoot.ConversionTupleUnsupported, refusal.ReasonCode);
    }

    /// <summary>Verifies unknown and noncanonical request tokens fail authentication.</summary>
    /// <param name="sourceDtype">The deliberately invalid source token.</param>
    /// <param name="destinationDtype">The deliberately invalid destination token.</param>
    [Theory]
    [InlineData("fp128", "fp32", Label = "unknown_source_dtype")]
    [InlineData("FP64", "fp32", Label = "noncanonical_source_dtype")]
    [InlineData("fp64", "binary32", Label = "unknown_destination_dtype")]
    [InlineData("fp64", "FP32", Label = "noncanonical_destination_dtype")]
    public void ShouldFailAuthenticationWhenRequestTokenIsUnknownOrNoncanonical(
        string sourceDtype,
        string destinationDtype
    )
    {
        // Given: an unknown or noncanonical authenticated request-token row

        // When: an authenticated conversion request is constructed
        void CreateRequest()
        {
            _ = ConversionBindingRequest.FromAuthenticatedTokens(sourceDtype, destinationDtype);
        }

        // Then: request authentication rejects the token row
        Assert.Throws<DataTypeBindingAuthenticationException>(CreateRequest);
    }

    /// <summary>Verifies stable false capability yields the closed refusal variant.</summary>
    [Fact]
    public void ShouldReturnStableFalseRefusalWhenExactRouteCapabilityIsFalse()
    {
        // Given: a configured route whose stable conversion capability is false
        DataTypeBindingCompositionRoot compositionRoot = ConversionBindingTestContext.CreatePort(
            ElementDType.Binary32,
            conversionCapability: false
        );

        // When: the configured conversion binding is resolved
        DataTypeBindingResolution<ConversionBindingResult> resolution = compositionRoot.ResolveConfiguredConversion();

        // Then: resolution returns the stable-capability-false refusal
        Assert.Null(resolution.Value);
        DataTypeCapabilityRefusal refusal = Assert.IsType<DataTypeCapabilityRefusal>(resolution.Refusal);
        Assert.Equal(DataTypeBindingCompositionRoot.StableCapabilityFalse, refusal.ReasonCode);
    }
}

/// <summary>
/// Verifies admitted conversion results retain their authenticated request, provider and asset binding.
/// </summary>
public sealed class WhenConversionBindingResultIsAdmitted
{
    /// <summary>Verifies every forged result field fails before an opaque binding is returned.</summary>
    /// <param name="mismatchKind">The single authenticated result field to forge.</param>
    [Theory]
    [InlineData("request_echo", Label = "request_echo")]
    [InlineData("provider", Label = "provider")]
    [InlineData("asset", Label = "asset")]
    [InlineData("route", Label = "route")]
    public void ShouldFailAuthenticationBeforeBindingWhenResultEvidenceIsMismatched(string mismatchKind)
    {
        // Given: an empty result slot and one forged authenticated result field
        ConversionBindingResult? result = null;

        // When: admission attempts to construct the mismatched result
        void Admit()
        {
            result = AdmitMismatchedResult(mismatchKind);
        }

        // Then: authentication fails before any result is returned
        Assert.Throws<DataTypeBindingAuthenticationException>(Admit);
        Assert.Null(result);
    }

    /// <summary>Verifies non-printable or malformed provider identities cannot authenticate.</summary>
    /// <param name="nonPrintable">The rejected control or Unicode scalar.</param>
    /// <param name="malformedUtf16">Whether to construct a lone high surrogate in the test.</param>
    [Theory]
    [InlineData("\0", false, Label = "control")]
    [InlineData("\u200B", false, Label = "format")]
    [InlineData("\uE000", false, Label = "private_use")]
    [InlineData("\uFDD0", false, Label = "noncharacter")]
    [InlineData("\U000E0001", false, Label = "supplementary_format")]
    [InlineData("", true, Label = "lone_surrogate")]
    public void ShouldFailAuthenticationWhenProviderIdentityIsNotPrintableOrMalformed(
        string nonPrintable,
        bool malformedUtf16
    )
    {
        // Given: an otherwise valid route with a non-printable scalar or malformed UTF-16 identity
        ConversionBindingRequest request = ConversionBindingRequest.FromAuthenticatedTokens("fp64", "fp32");
        string invalidValue = malformedUtf16 ? new string('\uD800', 1) : nonPrintable;
        string providerIdentity = $"provider:{invalidValue}";
        ResolvedConversionRouteIdentity identity = new(
            ScalarConversionKatFixture.Identity,
            ScalarConversionKatFixture.Binary32RouteIdentity
        );

        // When: admission validates both provider identities before minting a binding
        void Admit()
        {
            _ = ConversionBinding.AdmitResult(request, request, providerIdentity, providerIdentity, identity);
        }

        // Then: the invalid provider token is rejected even though both values are equal
        Assert.Throws<DataTypeBindingAuthenticationException>(Admit);
    }

    private static ConversionBindingResult AdmitMismatchedResult(string mismatchKind)
    {
        ConversionBindingRequest request = ConversionBindingRequest.FromAuthenticatedTokens("fp64", "fp32");
        ConversionBindingRequest echo =
            mismatchKind == "request_echo" ? ConversionBindingRequest.FromAuthenticatedTokens("fp64", "bf16") : request;
        string provider = mismatchKind == "provider" ? "forged_provider" : EducationalExecutionCatalog.ProviderId;
        ResolvedConversionRouteIdentity identity = new(
            ScalarConversionKatFixture.Identity,
            ScalarConversionKatFixture.Binary32RouteIdentity
        );
        identity = mismatchKind switch
        {
            "asset" => identity with { AssetIdentity = identity.AssetIdentity with { Sha256 = new string('0', 64) } },
            "route" => identity with { RouteIdentity = ScalarConversionKatFixture.BFloat16RouteIdentity },
            _ => identity,
        };
        return ConversionBinding.AdmitResult(request, echo, EducationalExecutionCatalog.ProviderId, provider, identity);
    }
}

/// <summary>Verifies route authority remains bound to the authenticated execution row.</summary>
public sealed class WhenConversionRequestConflictsWithAuthenticatedExecution
{
    /// <summary>Verifies an opposite destination cannot be substituted through the port.</summary>
    /// <param name="profileValue">The authenticated execution profile.</param>
    /// <param name="substitutedDestination">The caller-authored conflicting destination.</param>
    [Theory]
    [InlineData((int)EducationalExecutionProfile.Fp32Diagnostic, "bf16", Label = "fp32-root-rejects-bf16-request")]
    [InlineData((int)EducationalExecutionProfile.Bfloat16Conformance, "fp32", Label = "bf16-root-rejects-fp32-request")]
    public void ShouldFailAuthenticationWhenDestinationConflictsWithExecution(
        int profileValue,
        string substitutedDestination
    )
    {
        // Given: an authenticated execution root and a conflicting destination request
        IDataTypeBindingPort port = DataTypeBindingCompositionRoot.FromCapabilitiesForComposition(
            new ValidatedExecutionConfiguration((EducationalExecutionProfile)profileValue),
            conversionCapability: true
        );
        ConversionBindingRequest request = ConversionBindingRequest.FromAuthenticatedTokens(
            "fp64",
            substitutedDestination
        );

        // When: the port resolves the conflicting destination
        void Resolve()
        {
            _ = port.ResolveConversion(request);
        }

        // Then: destination authentication rejects the request
        Assert.Throws<DataTypeBindingAuthenticationException>(Resolve);
    }
}

internal static class ConversionBindingTestContext
{
    internal static TensorView CreateScalarView(ElementDType elementDType)
    {
        TensorShape shape = new([]);
        return elementDType switch
        {
            ElementDType.Binary16 => TensorView.AdmitContiguous(new Half[1], shape, elementDType),
            ElementDType.BFloat16 => TensorView.AdmitContiguous(new System.Numerics.BFloat16[1], shape, elementDType),
            ElementDType.Binary32 => TensorView.AdmitContiguous(new float[1], shape, elementDType),
            ElementDType.Binary64 => TensorView.AdmitContiguous(new double[1], shape, elementDType),
            ElementDType.Unsigned8 => TensorView.AdmitContiguous(new byte[1], shape, elementDType),
            ElementDType.Signed8 => TensorView.AdmitContiguous(new sbyte[1], shape, elementDType),
            ElementDType.Unsigned32 => TensorView.AdmitContiguous(new uint[1], shape, elementDType),
            ElementDType.Unsigned64 => TensorView.AdmitContiguous(new ulong[1], shape, elementDType),
            _ => throw new ArgumentOutOfRangeException(nameof(elementDType)),
        };
    }

    internal static DataTypeBindingCompositionRoot CreatePort(ElementDType destinationDtype, bool conversionCapability)
    {
        EducationalExecutionProfile profile =
            destinationDtype == ElementDType.BFloat16
                ? EducationalExecutionProfile.Bfloat16Conformance
                : EducationalExecutionProfile.Fp32Diagnostic;
        return DataTypeBindingCompositionRoot.FromCapabilitiesForComposition(
            new ValidatedExecutionConfiguration(profile),
            conversionCapability
        );
    }
}
