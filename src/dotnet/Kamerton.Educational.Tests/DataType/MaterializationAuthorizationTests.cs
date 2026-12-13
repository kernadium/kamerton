using System;
using System.Reflection;
using Kamerton.Contracts.Semantics;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Runner;
using Xunit;

namespace Kamerton.Educational.Tests.DataType;

/// <summary>Verifies the runner owns materialization authorization and production denies.</summary>
public sealed class WhenMaterializationAuthorizationIsResolved
{
    internal const string OpaquePermissionBinding = "opaque:binding:0001";

    /// <summary>Verifies production truthfully denies while no PROTOCOL grant vocabulary exists.</summary>
    [Fact]
    public void ShouldReturnTypedLayoutDenialWhenProductionRequestCannotPermitCopy()
    {
        // Given: A production composition with no materialization grant vocabulary.
        DataTypeBindingCompositionRoot root = DataTypeBindingCompositionRoot.CreateProduction(
            new ValidatedExecutionConfiguration(EducationalExecutionProfile.Fp32Diagnostic)
        );

        // When: The runner resolves authorization for a materialization request.
        DataTypeBindingResolution<MaterializationAuthorizationCapability> resolution =
            root.ResolveMaterializationAuthorization(CreateRequest("materialization:0001"));

        // Then: Resolution returns the typed layout denial and no capability.
        Assert.Null(resolution.Value);
        DataTypeCapabilityRefusal refusal = Assert.IsType<DataTypeCapabilityRefusal>(resolution.Refusal);
        Assert.Equal(DataTypeBindingCompositionRoot.MaterializationNotPermitted, refusal.ReasonCode);
        Assert.Equal(TensorMaterializationContract.PermissionRuleReference, refusal.AuthorityReference);
    }

    /// <summary>Verifies the test-only runner seam mints an opaque request-bound grant.</summary>
    [Fact]
    public void ShouldMintOpaqueGrantWhenRunnerCompositionSeamIsExplicitlyEnabled()
    {
        // Given: A request and test-only composition carrying its authenticated grant.
        TensorMaterializationRequest request = CreateRequest("materialization:0001");
        DataTypeBindingCompositionRoot root = CreateCompositionRootWithGrant(request);

        // When: The runner resolves authorization for the matching request.
        DataTypeBindingResolution<MaterializationAuthorizationCapability> resolution =
            root.ResolveMaterializationAuthorization(request);

        // Then: The opaque capability returns its distinct runner-supplied binding unchanged.
        Assert.Null(resolution.Refusal);
        MaterializationAuthorizationCapability capability = Assert.IsType<MaterializationAuthorizationCapability>(
            resolution.Value
        );
        Assert.NotEqual(OpaquePermissionBinding, request.RequestIdentity);
        Assert.Equal(OpaquePermissionBinding, capability.Authenticate(request));
    }

    /// <summary>Verifies one grant cannot authorize a semantically different request.</summary>
    [Fact]
    public void ShouldRejectWhenOpaqueGrantIsPresentedWithAnotherRequest()
    {
        // Given: A capability bound to one request and a substituted request.
        TensorMaterializationRequest admitted = CreateRequest("materialization:0001");
        MaterializationAuthorizationCapability capability = ResolveGrant(admitted);
        TensorMaterializationRequest substituted = CreateRequest(
            "materialization:0001",
            requestIdentity: "request:substituted"
        );

        // When: The substituted request is authenticated with the bound capability.
        void Authenticate()
        {
            _ = capability.Authenticate(substituted);
        }

        // Then: Authentication rejects the request substitution.
        Assert.Throws<DataTypeBindingAuthenticationException>(Authenticate);
    }

    /// <summary>Verifies minting authenticates the presented request against the runner snapshot.</summary>
    [Fact]
    public void ShouldRejectBeforeMintingWhenPresentedRequestDiffersFromAuthenticatedRequest()
    {
        // Given: A composition authenticated for a request other than the presented request.
        TensorMaterializationRequest authenticated = CreateRequest("materialization:0001");
        TensorMaterializationRequest substituted = CreateRequest("materialization:0002");
        DataTypeBindingCompositionRoot root = CreateCompositionRootWithGrant(authenticated);

        // When: The runner attempts to resolve authorization for the presented request.
        void Resolve()
        {
            _ = root.ResolveMaterializationAuthorization(substituted);
        }

        // Then: Resolution rejects the mismatch before minting a capability.
        Assert.Throws<DataTypeBindingAuthenticationException>(Resolve);
    }

    /// <summary>Verifies a grant composition cannot omit its authenticated request.</summary>
    [Fact]
    public void ShouldRejectCompositionWhenAuthenticatedRequestIsMissing()
    {
        // Given: A composition call with a neutral binding but no authenticated request.
        ValidatedExecutionConfiguration execution = new(EducationalExecutionProfile.Fp32Diagnostic);

        // When: The runner attempts to compose the incomplete authorization pair.
        void Compose()
        {
            _ = DataTypeBindingCompositionRoot.FromCapabilitiesWithMaterializationGrantForComposition(
                execution,
                conversionCapability: true,
                authenticatedMaterializationRequest: null!,
                authenticatedMaterializationPermissionBinding: OpaquePermissionBinding
            );
        }

        // Then: Composition rejects the missing request before a root can exist.
        Assert.Throws<ArgumentNullException>(Compose);
    }

    /// <summary>Verifies a grant composition cannot omit or forge its opaque binding token.</summary>
    /// <param name="invalidBinding">The rejected binding representation.</param>
    [Theory]
    [InlineData(null, Label = "missing")]
    [InlineData("", Label = "empty")]
    [InlineData("\u200B", Label = "non_printable")]
    public void ShouldRejectCompositionWhenPermissionBindingIsMissingOrMalformed(string? invalidBinding)
    {
        // Given: An authenticated request paired with an invalid opaque binding.
        TensorMaterializationRequest request = CreateRequest("materialization:0001");
        ValidatedExecutionConfiguration execution = new(EducationalExecutionProfile.Fp32Diagnostic);

        // When: The runner attempts to compose the incomplete authorization pair.
        void Compose()
        {
            _ = DataTypeBindingCompositionRoot.FromCapabilitiesWithMaterializationGrantForComposition(
                execution,
                conversionCapability: true,
                authenticatedMaterializationRequest: request,
                authenticatedMaterializationPermissionBinding: invalidBinding!
            );
        }

        // Then: Token admission rejects the binding before a root can exist.
        Assert.Throws<DataTypeException>(Compose);
    }

    /// <summary>Verifies the capability exposes no constructor or permission enumeration.</summary>
    [Fact]
    public void ShouldRemainOpaqueWhenCapabilityShapeIsInspected()
    {
        // Given: The capability type and its complete declared-member binding flags.
        Type capabilityType = typeof(MaterializationAuthorizationCapability);
        const BindingFlags Members =
            BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly;

        // When: Its constructor and nested-type surfaces are inspected.
        ConstructorInfo constructor = Assert.Single(capabilityType.GetConstructors(Members));
        Type[] nestedTypes = capabilityType.GetNestedTypes(Members);

        // Then: The capability is sealed, privately constructible, and exposes no permission enum.
        Assert.True(capabilityType.IsSealed);
        Assert.True(constructor.IsPrivate);
        Assert.DoesNotContain(nestedTypes, static nested => nested.IsEnum);
    }

    /// <summary>Verifies identifier admission matches Python's Unicode printability rule.</summary>
    /// <param name="nonPrintable">The single rejected Unicode scalar.</param>
    /// <param name="malformedUtf16">Whether to construct a lone high surrogate in the test.</param>
    [Theory]
    [InlineData("\u200B", false, Label = "format")]
    [InlineData("\uE000", false, Label = "private_use")]
    [InlineData("\uFDD0", false, Label = "noncharacter")]
    [InlineData("\U000E0001", false, Label = "supplementary_format")]
    [InlineData("", true, Label = "lone_surrogate")]
    public void ShouldRejectIdentifierWhenUnicodeValueIsNotPrintableOrMalformed(
        string nonPrintable,
        bool malformedUtf16
    )
    {
        // Given: A materialization identifier containing a non-printable scalar or malformed UTF-16.
        string invalidValue = malformedUtf16 ? new string('\uD800', 1) : nonPrintable;
        string materializationId = $"materialization:{invalidValue}";

        // When: Request construction validates the complete identifier token.
        void Construct()
        {
            _ = CreateRequest(materializationId);
        }

        // Then: The invalid identifier is refused before request admission.
        Assert.Throws<DataTypeException>(Construct);
    }

    /// <summary>Verifies a printable supplementary scalar is admitted as one Unicode value.</summary>
    [Fact]
    public void ShouldPreserveIdentifierWhenSupplementaryUnicodeValueIsPrintable()
    {
        // Given: A materialization identifier containing a printable supplementary scalar.
        const string MaterializationId = "materialization:\U0001F600";

        // When: Request construction decodes the valid UTF-16 surrogate pair.
        TensorMaterializationRequest request = CreateRequest(MaterializationId);

        // Then: The complete printable identifier is preserved exactly.
        Assert.Equal(MaterializationId, request.MaterializationId);
    }

    internal static TensorMaterializationRequest CreateRequest(
        string materializationId,
        string requestIdentity = "request:layout-test"
    )
    {
        return new TensorMaterializationRequest(
            materializationId,
            sequence: 7,
            requestIdentity,
            operatorId: "matrix_multiplication",
            inputRole: "left",
            TensorMaterializationReason.DirectKernelRequiresContiguousRowMajor,
            TensorViewClass.ContiguousZeroOffsetRowMajor,
            phaseIdentity: "phase:forward"
        );
    }

    internal static MaterializationAuthorizationCapability ResolveGrant(TensorMaterializationRequest request)
    {
        DataTypeBindingResolution<MaterializationAuthorizationCapability> resolution = CreateCompositionRootWithGrant(
                request
            )
            .ResolveMaterializationAuthorization(request);
        Assert.Null(resolution.Refusal);
        return Assert.IsType<MaterializationAuthorizationCapability>(resolution.Value);
    }

    private static DataTypeBindingCompositionRoot CreateCompositionRootWithGrant(
        TensorMaterializationRequest authenticatedRequest
    )
    {
        return DataTypeBindingCompositionRoot.FromCapabilitiesWithMaterializationGrantForComposition(
            new ValidatedExecutionConfiguration(EducationalExecutionProfile.Fp32Diagnostic),
            conversionCapability: true,
            authenticatedMaterializationRequest: authenticatedRequest,
            authenticatedMaterializationPermissionBinding: OpaquePermissionBinding
        );
    }
}
