using System;
using System.Reflection;
using Kamerton.Contracts.Semantics;
using Kamerton.Educational.DataType;
using Xunit;

namespace Kamerton.Educational.Tests.DataType;

/// <summary>Verifies materialization fails closed at every authority boundary.</summary>
public sealed class WhenTensorMaterializationAuthorityIsInvalid
{
    private const string ValidDigest = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

    /// <summary>Verifies absent and request-substituted grants fail before digest publication.</summary>
    /// <param name="missingAuthorization">Whether no capability is supplied.</param>
    [Theory]
    [InlineData(true, Label = "authorization_missing")]
    [InlineData(false, Label = "authorization_bound_to_another_request")]
    public void ShouldRejectBeforeDigestWhenAuthorizationIsMissingOrSubstituted(bool missingAuthorization)
    {
        // Given: A source, request, missing or substituted grant, and observable digest authority.
        TensorView source = CreateSource();
        TensorMaterializationRequest admitted = WhenMaterializationAuthorizationIsResolved.CreateRequest(
            "materialization:0001"
        );
        TensorMaterializationRequest presented = missingAuthorization
            ? admitted
            : WhenMaterializationAuthorizationIsResolved.CreateRequest("materialization:0002");
        MaterializationAuthorizationCapability? authorization = missingAuthorization
            ? null
            : WhenMaterializationAuthorizationIsResolved.ResolveGrant(admitted);
        CountingDigestAuthority digestAuthority = new(ValidDigest);
        StorageIdentity sourceIdentity = source.StorageIdentity;

        // When: Materialization is attempted with the invalid authorization.
        void Materialize()
        {
            _ = TensorViewMaterialization.MaterializeTensorView(source, presented, authorization!, digestAuthority);
        }

        // Then: Authentication fails before digesting or mutating the source.
        Assert.Throws<DataTypeBindingAuthenticationException>(Materialize);
        Assert.Equal(0, digestAuthority.CallCount);
        Assert.Equal(sourceIdentity, source.StorageIdentity);
        Assert.Equal([1.0D, 2.0D, 3.0D], source.GetReadOnlyStorage<double>().ToArray());
    }

    /// <summary>Verifies missing digest authority is refused before any copy is attempted.</summary>
    [Fact]
    public void ShouldRejectBeforeCopyWhenRecordDigestAuthorityIsMissing()
    {
        // Given: A source and authorized request but no record-digest authority.
        TensorView source = CreateSource();
        TensorMaterializationRequest request = WhenMaterializationAuthorizationIsResolved.CreateRequest(
            "materialization:0001"
        );
        MaterializationAuthorizationCapability authorization = WhenMaterializationAuthorizationIsResolved.ResolveGrant(
            request
        );

        // When: Materialization is attempted without the digest authority.
        void Materialize()
        {
            _ = TensorViewMaterialization.MaterializeTensorView(source, request, authorization, null!);
        }

        // Then: Validation fails before the source can be copied.
        Assert.Throws<DataTypeException>(Materialize);
        Assert.Equal([1.0D, 2.0D, 3.0D], source.GetReadOnlyStorage<double>().ToArray());
    }

    /// <summary>Verifies malformed digest-authority output cannot become a complete record.</summary>
    /// <param name="invalidKind">The exact digest defect.</param>
    [Theory]
    [InlineData("uppercase", Label = "uppercase")]
    [InlineData("short", Label = "short")]
    [InlineData("non_hex", Label = "non_hex")]
    public void ShouldRejectWhenRecordDigestAuthorityReturnsMalformedIdentity(string invalidKind)
    {
        // Given: Authorized materialization inputs and a malformed digest-authority result.
        string invalidDigest = invalidKind switch
        {
            "uppercase" => new string('A', 64),
            "short" => new string('a', 63),
            "non_hex" => new string('g', 64),
            _ => throw new ArgumentOutOfRangeException(nameof(invalidKind)),
        };
        TensorView source = CreateSource();
        TensorMaterializationRequest request = WhenMaterializationAuthorizationIsResolved.CreateRequest(
            "materialization:0001"
        );
        MaterializationAuthorizationCapability authorization = WhenMaterializationAuthorizationIsResolved.ResolveGrant(
            request
        );

        // When: Materialization attempts to publish the resulting record.
        void Materialize()
        {
            _ = TensorViewMaterialization.MaterializeTensorView(
                source,
                request,
                authorization,
                new CountingDigestAuthority(invalidDigest)
            );
        }

        // Then: The malformed record identity is rejected.
        Assert.Throws<DataTypeException>(Materialize);
    }

    /// <summary>Verifies a late digest failure cannot expose the fresh destination view.</summary>
    /// <param name="authorityThrows">Whether the authority throws instead of returning a bad digest.</param>
    [Theory]
    [InlineData(true, Label = "authority_throws")]
    [InlineData(false, Label = "authority_returns_malformed_digest")]
    public void ShouldExposeNoMaterializedDestinationWhenDigestAuthorityFailsLate(bool authorityThrows)
    {
        // Given: Authorized inputs and an authority that captures its input before failing
        TensorView source = CreateSource();
        TensorMaterializationRequest request = WhenMaterializationAuthorizationIsResolved.CreateRequest(
            "materialization:0001"
        );
        MaterializationAuthorizationCapability authorization = WhenMaterializationAuthorizationIsResolved.ResolveGrant(
            request
        );
        CapturingFailingDigestAuthority authority = new(authorityThrows);
        MaterializedTensorView? exposedResult = null;

        // When: The authority fails after the destination has been privately copied
        void Materialize()
        {
            exposedResult = TensorViewMaterialization.MaterializeTensorView(source, request, authorization, authority);
        }

        // Then: No result or live view crosses either failure boundary
        if (authorityThrows)
        {
            Assert.Throws<InvalidOperationException>(Materialize);
        }
        else
        {
            Assert.Throws<DataTypeException>(Materialize);
        }

        Assert.Null(exposedResult);
        TensorMaterializationRecordFields observed = Assert.IsType<TensorMaterializationRecordFields>(
            authority.ObservedFields
        );
        Assert.IsType<TensorViewDescriptor>(observed.SourceDescriptor);
        Assert.IsType<TensorViewDescriptor>(observed.DestinationDescriptor);
        const BindingFlags InstanceFields =
            BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly;
        Assert.DoesNotContain(typeof(TensorMaterializationRecordFields).GetFields(InstanceFields), field =>
            typeof(TensorView).IsAssignableFrom(field.FieldType)
        );
        Assert.DoesNotContain(typeof(TensorViewDescriptor).GetFields(InstanceFields), field =>
            typeof(TensorView).IsAssignableFrom(field.FieldType)
        );
    }

    private static TensorView CreateSource()
    {
        return TensorView.AdmitContiguous([1.0D, 2.0D, 3.0D], new TensorShape([3]), ElementDType.Binary64);
    }

    private sealed class CountingDigestAuthority : IMaterializationRecordDigestAuthority
    {
        private readonly string digest;

        internal CountingDigestAuthority(string digest)
        {
            this.digest = digest;
        }

        internal int CallCount { get; private set; }

        public string DigestMaterializationRecord(TensorMaterializationRecordFields recordFields)
        {
            ArgumentNullException.ThrowIfNull(recordFields);
            CallCount++;
            return digest;
        }
    }

    private sealed class CapturingFailingDigestAuthority : IMaterializationRecordDigestAuthority
    {
        private readonly bool throws;

        internal CapturingFailingDigestAuthority(bool throws)
        {
            this.throws = throws;
        }

        internal TensorMaterializationRecordFields? ObservedFields { get; private set; }

        public string DigestMaterializationRecord(TensorMaterializationRecordFields recordFields)
        {
            ObservedFields = recordFields;
            return throws ? throw new InvalidOperationException("Injected late digest failure.") : new string('A', 64);
        }
    }
}

/// <summary>Verifies materialization request and record invariants reject forged evidence.</summary>
public sealed class WhenTensorMaterializationRecordsAreConstructed
{
    /// <summary>Verifies unsupported destination classes cannot enter a materialization request.</summary>
    /// <param name="viewClassValue">The invalid requested layout class.</param>
    [Theory]
    [InlineData((int)TensorViewClass.OffsetContiguous, Label = "valid_but_noncanonical")]
    [InlineData(999, Label = "unknown")]
    public void ShouldRejectWhenRequestedDestinationClassIsNotCanonical(int viewClassValue)
    {
        // Given: A parameterized noncanonical or unknown destination view class.

        // When: A materialization request is constructed for that destination class.
        void Create()
        {
            _ = new TensorMaterializationRequest(
                "materialization:0001",
                sequence: 0,
                requestIdentity: "request:test",
                operatorId: "matrix_multiplication",
                inputRole: "left",
                TensorMaterializationReason.DirectKernelRequiresContiguousRowMajor,
                (TensorViewClass)viewClassValue,
                phaseIdentity: "phase:forward"
            );
        }

        // Then: Request construction rejects the unsupported destination class.
        Assert.Throws<DataTypeException>(Create);
    }

    /// <summary>Verifies exact lowercase SHA-256 grammar for optional persisted identities.</summary>
    [Fact]
    public void ShouldRejectWhenOptionalPersistedDigestIsMalformed()
    {
        // Given: Valid scalar source and destination views with an uppercase persisted digest.
        TensorView source = TensorView.AdmitContiguous([1.0F], new TensorShape([]), ElementDType.Binary32);
        TensorView destination = TensorView.AdmitContiguous([1.0F], source.Shape, ElementDType.Binary32);

        // When: Materialization record fields are constructed with that digest.
        void Create()
        {
            _ = new TensorMaterializationRecordFields(
                "materialization:0001",
                sequence: 0,
                operatorId: "matrix_multiplication",
                inputRole: "left",
                TensorMaterializationReason.DirectKernelRequiresContiguousRowMajor,
                permissionBinding: "request:test",
                source.Descriptor,
                source.StorageIdentity,
                destination.Descriptor,
                destination.StorageIdentity,
                TensorViewClass.ContiguousZeroOffsetRowMajor,
                TensorViewClass.ContiguousZeroOffsetRowMajor,
                bytesCopied: 4,
                sourceDigest: new string('A', 64),
                destinationDigest: null,
                phaseIdentity: "phase:forward"
            );
        }

        // Then: Record construction rejects the malformed persisted identity.
        Assert.Throws<DataTypeException>(Create);
    }
}
