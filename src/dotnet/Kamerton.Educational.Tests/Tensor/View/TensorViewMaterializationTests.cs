using System;
using System.Linq;
using System.Numerics;
using System.Reflection;
using Kamerton.Contracts.Semantics;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Tests.DataType;
using Kamerton.Educational.Tests.Tensor.Conversion;
using Xunit;

namespace Kamerton.Educational.Tests.Tensor.View;

/// <summary>Verifies explicit copies preserve values and produce complete LAYOUT evidence.</summary>
public sealed class WhenTensorViewMaterializationExecutes
{
    private const string RecordDigest = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

    /// <summary>Verifies every valid source class becomes fresh canonical storage.</summary>
    /// <param name="viewClassValue">The exact admitted source view class.</param>
    /// <param name="rank">The boundary rank used by the fixture.</param>
    [Theory]
    [InlineData((int)TensorViewClass.ContiguousZeroOffsetRowMajor, 0, Label = "rank0_contiguous")]
    [InlineData((int)TensorViewClass.OffsetContiguous, 1, Label = "rank1_offset")]
    [InlineData((int)TensorViewClass.TransposedOrPermutedZeroOffset, 2, Label = "rank2_permuted")]
    [InlineData((int)TensorViewClass.StridedNoncontiguous, 8, Label = "rank8_strided")]
    public void ShouldReturnFreshCanonicalCopyAndCompleteRecordWhenEveryViewClassIsCopied(int viewClassValue, int rank)
    {
        // Given: An admitted source view, matching grant, digest authority, and source-bit snapshot.
        TensorViewClass viewClass = (TensorViewClass)viewClassValue;
        BorrowedTensorConversionFixture fixture = TensorConversionTestContext.CreateBorrowedView(viewClass, rank);
        TensorMaterializationRequest request = WhenMaterializationAuthorizationIsResolved.CreateRequest(
            "materialization:0001"
        );
        MaterializationAuthorizationCapability authorization = WhenMaterializationAuthorizationIsResolved.ResolveGrant(
            request
        );
        TrackingDigestAuthority digestAuthority = new(RecordDigest);
        ulong[] sourceBits = Array.ConvertAll(fixture.Storage, BitConverter.DoubleToUInt64Bits);

        // When: The source view is explicitly materialized.
        MaterializedTensorView result = TensorViewMaterialization.MaterializeTensorView(
            fixture.View,
            request,
            authorization,
            digestAuthority
        );

        // Then: A fresh canonical copy and complete immutable record are returned.
        Assert.Equal(TensorViewClass.ContiguousZeroOffsetRowMajor, result.Destination.ViewClass);
        Assert.Equal(viewClass, result.Record.SourceDescriptor.ViewClass);
        Assert.NotEqual(fixture.View.StorageIdentity, result.Destination.StorageIdentity);
        Assert.Equal(fixture.LogicalValues, result.Destination.GetReadOnlyStorage<double>().ToArray());
        Assert.Equal(sourceBits, Array.ConvertAll(fixture.Storage, BitConverter.DoubleToUInt64Bits));
        AssertCompleteRecord(result, fixture.View, request, digestAuthority);
    }

    /// <summary>Verifies the copy switch covers every dtype admitted by TensorView.</summary>
    /// <param name="dtypeValue">The closed storage dtype.</param>
    [Theory]
    [InlineData((int)ElementDType.Binary16, Label = "fp16")]
    [InlineData((int)ElementDType.BFloat16, Label = "bf16")]
    [InlineData((int)ElementDType.Binary32, Label = "fp32")]
    [InlineData((int)ElementDType.Binary64, Label = "fp64")]
    [InlineData((int)ElementDType.Unsigned8, Label = "uint8")]
    [InlineData((int)ElementDType.Signed8, Label = "int8")]
    [InlineData((int)ElementDType.Unsigned32, Label = "uint32")]
    [InlineData((int)ElementDType.Unsigned64, Label = "uint64")]
    public void ShouldPreserveExactLogicalValuesWhenEveryDTypeIsCopied(int dtypeValue)
    {
        // Given: A strided source of the selected dtype and a matching authorization grant.
        ElementDType elementDType = (ElementDType)dtypeValue;
        TensorView source = CreateTypedStridedSource(elementDType);
        TensorMaterializationRequest request = WhenMaterializationAuthorizationIsResolved.CreateRequest(
            "materialization:0001"
        );
        MaterializationAuthorizationCapability authorization = WhenMaterializationAuthorizationIsResolved.ResolveGrant(
            request
        );

        // When: The typed source is materialized into canonical storage.
        MaterializedTensorView result = TensorViewMaterialization.MaterializeTensorView(
            source,
            request,
            authorization,
            new TrackingDigestAuthority(RecordDigest)
        );

        // Then: Dtype, logical values, and copied-byte count are preserved exactly.
        Assert.Equal(elementDType, result.Destination.ElementDType);
        AssertCopiedValues(result.Destination, elementDType);
        Assert.Equal(checked(3UL * (ulong)ElementDTypeContract.GetByteCount(elementDType)), result.Record.BytesCopied);
    }

    /// <summary>Verifies the complete record exposes exactly the seventeen normative fields.</summary>
    [Fact]
    public void ShouldExposeExactlySeventeenFieldsInNormativeOrderWhenRecordIsInspected()
    {
        // Given: The normative materialization-record type.
        Type recordType = typeof(TensorMaterializationRecord);

        // When: Its declared properties are reflected in metadata order.
        string[] properties =
        [
            .. recordType
                .GetProperties(BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public)
                .OrderBy(static property => property.MetadataToken)
                .Select(static property => property.Name),
        ];

        // Then: Exactly the seventeen normative fields appear in their required order.
        Assert.Equal(
            [
                "MaterializationId",
                "Sequence",
                "OperatorId",
                "InputRole",
                "ReasonId",
                "PermissionBinding",
                "SourceDescriptor",
                "SourceStorageIdentity",
                "DestinationDescriptor",
                "DestinationStorageIdentity",
                "RequestedLayoutClass",
                "ResolvedLayoutClass",
                "BytesCopied",
                "SourceDigest",
                "DestinationDigest",
                "PhaseIdentity",
                "RecordDigest",
            ],
            properties
        );
    }

    private static void AssertCompleteRecord(
        MaterializedTensorView result,
        TensorView source,
        TensorMaterializationRequest request,
        TrackingDigestAuthority authority
    )
    {
        TensorMaterializationRecord record = result.Record;
        Assert.Equal(request.MaterializationId, record.MaterializationId);
        Assert.Equal(request.Sequence, record.Sequence);
        Assert.Equal(request.OperatorId, record.OperatorId);
        Assert.Equal(request.InputRole, record.InputRole);
        Assert.Equal(request.ReasonId, record.ReasonId);
        Assert.Equal(WhenMaterializationAuthorizationIsResolved.OpaquePermissionBinding, record.PermissionBinding);
        TensorDescriptorAssertions.Matches(source, record.SourceDescriptor);
        Assert.Equal(source.StorageIdentity, record.SourceStorageIdentity);
        TensorDescriptorAssertions.Matches(result.Destination, record.DestinationDescriptor);
        Assert.Equal(result.Destination.StorageIdentity, record.DestinationStorageIdentity);
        Assert.Equal(request.RequestedLayoutClass, record.RequestedLayoutClass);
        Assert.Equal(result.Destination.ViewClass, record.ResolvedLayoutClass);
        Assert.Equal(checked(source.Shape.ElementCount * 8UL), record.BytesCopied);
        Assert.Null(record.SourceDigest);
        Assert.Null(record.DestinationDigest);
        Assert.Equal(request.PhaseIdentity, record.PhaseIdentity);
        Assert.Equal(RecordDigest, record.RecordDigest);
        Assert.Same(record.DestinationDescriptor, authority.ObservedFields!.DestinationDescriptor);
    }

    private static void AssertCopiedValues(TensorView destination, ElementDType elementDType)
    {
        switch (elementDType)
        {
            case ElementDType.Binary16:
                Assert.Equal([(Half)1, (Half)2, (Half)3], destination.GetReadOnlyStorage<Half>().ToArray());
                return;
            case ElementDType.BFloat16:
                Assert.Equal(
                    [0x3F80, 0x4000, 0x4040],
                    Array.ConvertAll(
                        destination.GetReadOnlyStorage<BFloat16>().ToArray(),
                        BitConverter.BFloat16ToUInt16Bits
                    )
                );
                return;
            case ElementDType.Binary32:
                Assert.Equal([1.0F, 2.0F, 3.0F], destination.GetReadOnlyStorage<float>().ToArray());
                return;
            case ElementDType.Binary64:
                Assert.Equal([1.0D, 2.0D, 3.0D], destination.GetReadOnlyStorage<double>().ToArray());
                return;
            case ElementDType.Unsigned8:
                Assert.Equal([1, 2, 3], destination.GetReadOnlyStorage<byte>().ToArray());
                return;
            case ElementDType.Signed8:
                Assert.Equal([1, 2, 3], destination.GetReadOnlyStorage<sbyte>().ToArray());
                return;
            case ElementDType.Unsigned32:
                Assert.Equal([1U, 2U, 3U], destination.GetReadOnlyStorage<uint>().ToArray());
                return;
            case ElementDType.Unsigned64:
                Assert.Equal([1UL, 2UL, 3UL], destination.GetReadOnlyStorage<ulong>().ToArray());
                return;
            default:
                throw new ArgumentOutOfRangeException(nameof(elementDType));
        }
    }

    private static TensorView CreateTypedStridedSource(ElementDType elementDType)
    {
        return elementDType switch
        {
            ElementDType.Binary16 => Admit(
                [(Half)0, (Half)1, (Half)0, (Half)2, (Half)0, (Half)3, (Half)0],
                elementDType
            ),
            ElementDType.BFloat16 => Admit(
                Array.ConvertAll(
                    new ushort[] { 0, 0x3F80, 0, 0x4000, 0, 0x4040, 0 },
                    BitConverter.UInt16BitsToBFloat16
                ),
                elementDType
            ),
            ElementDType.Binary32 => Admit([0.0F, 1.0F, 0.0F, 2.0F, 0.0F, 3.0F, 0.0F], elementDType),
            ElementDType.Binary64 => Admit([0.0D, 1.0D, 0.0D, 2.0D, 0.0D, 3.0D, 0.0D], elementDType),
            ElementDType.Unsigned8 => Admit<byte>([0, 1, 0, 2, 0, 3, 0], elementDType),
            ElementDType.Signed8 => Admit<sbyte>([0, 1, 0, 2, 0, 3, 0], elementDType),
            ElementDType.Unsigned32 => Admit<uint>([0, 1, 0, 2, 0, 3, 0], elementDType),
            ElementDType.Unsigned64 => Admit<ulong>([0, 1, 0, 2, 0, 3, 0], elementDType),
            _ => throw new ArgumentOutOfRangeException(nameof(elementDType)),
        };
    }

    private static TensorView Admit<TElement>(TElement[] storage, ElementDType elementDType)
        where TElement : unmanaged
    {
        return TensorView.Admit(
            storage,
            new TensorShape([3]),
            [2],
            storageOffsetElements: 1,
            storageExtentElements: checked((ulong)storage.LongLength),
            [0],
            new NormalizedLayoutTransform([0], [1]),
            elementDType
        );
    }

    internal sealed class TrackingDigestAuthority : IMaterializationRecordDigestAuthority
    {
        private readonly string digest;

        internal TrackingDigestAuthority(string digest)
        {
            this.digest = digest;
        }

        internal TensorMaterializationRecordFields? ObservedFields { get; private set; }

        public string DigestMaterializationRecord(TensorMaterializationRecordFields recordFields)
        {
            ObservedFields = recordFields;
            return digest;
        }
    }
}
