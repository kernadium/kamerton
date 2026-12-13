using System;
using System.Linq;
using System.Reflection;
using System.Runtime.CompilerServices;
using Kamerton.Contracts.Semantics;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Tests.DataType;
using Xunit;

namespace Kamerton.Educational.Tests.Tensor.View;

/// <summary>Verifies materialization evidence is complete without retaining tensor storage.</summary>
public sealed class WhenTensorViewMaterializationEvidenceIsRetained
{
    private const string RecordDigest = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

    /// <summary>Verifies records and digest input contain complete detached descriptors.</summary>
    [Fact]
    public void ShouldExposeCompleteDetachedDescriptorsWhenRecordAndDigestAuthorityReceiveEvidence()
    {
        // Given: A strided source and a digest authority that retains its complete input
        TensorView source = CreateStridedSource();
        TensorMaterializationRequest request = WhenMaterializationAuthorizationIsResolved.CreateRequest(
            "materialization:0001"
        );
        MaterializationAuthorizationCapability authorization = WhenMaterializationAuthorizationIsResolved.ResolveGrant(
            request
        );
        TrackingDigestAuthority authority = new();

        // When: Materialization builds the evidence record and invokes the digest authority
        MaterializedTensorView result = TensorViewMaterialization.MaterializeTensorView(
            source,
            request,
            authorization,
            authority
        );

        // Then: Both evidence paths expose all nine fields without retaining either live view
        TensorMaterializationRecordFields observed = Assert.IsType<TensorMaterializationRecordFields>(
            authority.ObservedFields
        );
        TensorDescriptorAssertions.Matches(source, result.Record.SourceDescriptor);
        TensorDescriptorAssertions.Matches(result.Destination, result.Record.DestinationDescriptor);
        Assert.Same(result.Record.SourceDescriptor, observed.SourceDescriptor);
        Assert.Same(result.Record.DestinationDescriptor, observed.DestinationDescriptor);
        TensorViewDescriptor recapturedSource = source.Descriptor;
        Assert.Equal(result.Record.SourceDescriptor, recapturedSource);
        Assert.Equal(result.Record.SourceDescriptor.GetHashCode(), recapturedSource.GetHashCode());
        Assert.NotEqual(result.Record.SourceDescriptor, result.Record.DestinationDescriptor);
        AssertDetachedDescriptorSurface();
    }

    /// <summary>Verifies evidence alone retains identities but neither backing allocation.</summary>
    [Fact]
    public void ShouldReleaseBothAllocationsWhenOnlyMaterializationRecordSurvives()
    {
        // Given: A completed record retained after both source and destination views leave scope
        (TensorMaterializationRecord record, WeakReference<Array> sourceOwner, WeakReference<Array> destinationOwner) =
            CreateUnrootedMaterializationRecord();

        // When: Full collection runs while the detached evidence record remains rooted
        ForceFullCollection();

        // Then: Neither allocation is retained by its descriptor or storage identity
        Assert.False(sourceOwner.TryGetTarget(out _));
        Assert.False(destinationOwner.TryGetTarget(out _));
        Assert.NotNull(record.SourceDescriptor);
        Assert.NotNull(record.DestinationDescriptor);
        GC.KeepAlive(record);
    }

    private static void AssertDetachedDescriptorSurface()
    {
        const BindingFlags DeclaredMembers =
            BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly;
        string[] properties =
        [
            .. typeof(TensorViewDescriptor)
                .GetProperties(DeclaredMembers)
                .OrderBy(static property => property.MetadataToken)
                .Select(static property => property.Name),
        ];
        Assert.Equal(
            [
                "Rank",
                "Shape",
                "StridesElements",
                "StorageOffsetElements",
                "StorageExtentElements",
                "StorageIdentity",
                "AxisOrder",
                "Transform",
                "ElementDType",
                "ViewClass",
            ],
            properties
        );
        Assert.DoesNotContain(typeof(TensorViewDescriptor).GetFields(DeclaredMembers), field =>
            typeof(TensorView).IsAssignableFrom(field.FieldType)
        );
        Assert.DoesNotContain(typeof(TensorMaterializationRecordFields).GetFields(DeclaredMembers), field =>
            typeof(TensorView).IsAssignableFrom(field.FieldType)
        );
    }

    private static TensorView CreateStridedSource()
    {
        return TensorView.Admit(
            [0.0D, 1.0D, 0.0D, 2.0D, 0.0D, 3.0D, 0.0D],
            new TensorShape([3]),
            [2],
            storageOffsetElements: 1,
            storageExtentElements: 7,
            [0],
            new NormalizedLayoutTransform([0], [1]),
            ElementDType.Binary64
        );
    }

    private static void ForceFullCollection()
    {
        GC.Collect(GC.MaxGeneration, GCCollectionMode.Forced, blocking: true, compacting: true);
        GC.WaitForPendingFinalizers();
        GC.Collect(GC.MaxGeneration, GCCollectionMode.Forced, blocking: true, compacting: true);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static (
        TensorMaterializationRecord Record,
        WeakReference<Array> SourceOwner,
        WeakReference<Array> DestinationOwner
    ) CreateUnrootedMaterializationRecord()
    {
        double[] sourceStorage = [1.0D, 2.0D, 3.0D];
        TensorView source = TensorView.AdmitContiguous(sourceStorage, new TensorShape([3]), ElementDType.Binary64);
        TensorMaterializationRequest request = WhenMaterializationAuthorizationIsResolved.CreateRequest(
            "materialization:0001"
        );
        MaterializedTensorView result = TensorViewMaterialization.MaterializeTensorView(
            source,
            request,
            WhenMaterializationAuthorizationIsResolved.ResolveGrant(request),
            new TrackingDigestAuthority()
        );
        FieldInfo storageField = Assert.Single(
            typeof(TensorView).GetFields(BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic),
            field => field.FieldType == typeof(Array)
        );
        Array destinationStorage = Assert.IsAssignableFrom<Array>(storageField.GetValue(result.Destination));
        return (result.Record, new WeakReference<Array>(sourceStorage), new WeakReference<Array>(destinationStorage));
    }

    private sealed class TrackingDigestAuthority : IMaterializationRecordDigestAuthority
    {
        internal TensorMaterializationRecordFields? ObservedFields { get; private set; }

        public string DigestMaterializationRecord(TensorMaterializationRecordFields recordFields)
        {
            ObservedFields = recordFields;
            return RecordDigest;
        }
    }
}
