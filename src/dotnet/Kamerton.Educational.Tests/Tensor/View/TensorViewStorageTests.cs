using System;
using System.Numerics;
using System.Reflection;
using System.Runtime.CompilerServices;
using Kamerton.Contracts.Semantics;
using Kamerton.Educational.DataType;
using Xunit;

namespace Kamerton.Educational.Tests.Tensor.View;

/// <summary>Verifies exact typed storage admission and opaque allocation ownership.</summary>
public sealed class WhenTensorViewStorageIsAdmitted
{
    /// <summary>Verifies every closed dtype has one exact CLR storage representation.</summary>
    [Fact]
    public void ShouldAdmitEveryClosedDTypeWhenStorageHasItsExactClrType()
    {
        // Given: A scalar shape and exact CLR values for every closed dtype
        TensorShape scalarShape = new([]);
        BFloat16 bfloat16One = BitConverter.UInt16BitsToBFloat16(0x3F80);

        // When: Each value is admitted through its matching dtype route
        TensorView binary16 = TensorView.AdmitContiguous([(Half)1], scalarShape, ElementDType.Binary16);
        TensorView bfloat16 = TensorView.AdmitContiguous([bfloat16One], scalarShape, ElementDType.BFloat16);
        TensorView binary32 = TensorView.AdmitContiguous([1.0F], scalarShape, ElementDType.Binary32);
        TensorView binary64 = TensorView.AdmitContiguous([1.0D], scalarShape, ElementDType.Binary64);
        TensorView unsigned32 = TensorView.AdmitContiguous([1U], scalarShape, ElementDType.Unsigned32);

        // Then: Typed reads return every admitted value exactly
        Assert.Equal((Half)1, binary16.ReadValue<Half>([]));
        Assert.Equal((ushort)0x3F80, BitConverter.BFloat16ToUInt16Bits(bfloat16.ReadValue<BFloat16>([])));
        Assert.Equal(1.0F, binary32.ReadValue<float>([]));
        Assert.Equal(1.0D, binary64.ReadValue<double>([]));
        Assert.Equal(1U, unsigned32.ReadValue<uint>([]));
    }

    /// <summary>Verifies bf16 storage preserves discriminating raw bit patterns exactly.</summary>
    [Theory]
    [InlineData((ushort)0x0000, Label = "positive-zero")]
    [InlineData((ushort)0x8000, Label = "negative-zero")]
    [InlineData((ushort)0x7FA5, Label = "positive-noncanonical-nan-payload")]
    [InlineData((ushort)0xFFA5, Label = "negative-noncanonical-nan-payload")]
    public void ShouldPreserveExactBitsWhenBFloat16StorageIsAdmitted(ushort expectedBits)
    {
        // Given: A BFloat16 value constructed from a discriminating bit pattern
        BFloat16 storedValue = BitConverter.UInt16BitsToBFloat16(expectedBits);
        TensorView view = TensorView.AdmitContiguous([storedValue], new TensorShape([]), ElementDType.BFloat16);

        // When: The admitted value is read back through BFloat16 storage
        BFloat16 observedValue = view.ReadValue<BFloat16>([]);
        ushort observedBits = BitConverter.BFloat16ToUInt16Bits(observedValue);

        // Then: Its sign, payload, and value bits are preserved exactly
        Assert.Equal(expectedBits, observedBits);
    }

    /// <summary>Verifies that a caller cannot pair a dtype with a foreign CLR storage type.</summary>
    [Fact]
    public void ShouldRejectEveryStorageTypeWhenItMismatchesTheDType()
    {
        // Given: Scalar values paired with foreign dtype identities
        TensorShape scalarShape = new([]);
        BFloat16 bfloat16One = BitConverter.UInt16BitsToBFloat16(0x3F80);

        // When: Every mismatched storage admission is prepared
        Action[] mismatches =
        [
            () => TensorView.AdmitContiguous([(Half)1], scalarShape, ElementDType.BFloat16),
            () => TensorView.AdmitContiguous([(ushort)0x3F80], scalarShape, ElementDType.BFloat16),
            () => TensorView.AdmitContiguous([bfloat16One], scalarShape, ElementDType.Binary16),
            () => TensorView.AdmitContiguous([bfloat16One], scalarShape, ElementDType.Unsigned32),
            () => TensorView.AdmitContiguous([(ushort)1], scalarShape, ElementDType.Binary16),
            () => TensorView.AdmitContiguous([1.0F], scalarShape, ElementDType.Binary64),
            () => TensorView.AdmitContiguous([1.0D], scalarShape, ElementDType.Binary32),
            () => TensorView.AdmitContiguous([1U], scalarShape, ElementDType.Binary64),
            () => TensorView.AdmitContiguous([1], scalarShape, ElementDType.Binary32),
        ];

        // Then: All CLR storage and dtype mismatches are rejected
        Assert.All(mismatches, mismatch => Assert.Throws<DataTypeException>(mismatch));
    }

    /// <summary>Verifies that the typed read seam cannot reinterpret admitted storage.</summary>
    [Fact]
    public void ShouldRejectAReadWhenClrElementTypeDiffersFromStorage()
    {
        // Given: A binary32 view backed by float storage
        TensorView view = TensorView.AdmitContiguous([1.0F], new TensorShape([]), ElementDType.Binary32);

        // When: A uint storage read attempts to reinterpret the allocation
        DataTypeException error = Assert.Throws<DataTypeException>(() => view.GetReadOnlyStorage<uint>());

        // Then: The typed read seam rejects the storage-type mismatch
        Assert.Contains("exactly match", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Verifies shared-allocation identity, zero-copy reads, and retained owner lifetime.</summary>
    [Fact]
    public void ShouldBindAliasIdentityAndLifetimeWhenViewsShareAnOwningArray()
    {
        // Given: Aliasing views, a distinct allocation, and a retained owner view
        double[] sharedStorage = [1.0D, 2.0D];
        TensorShape shape = new([2]);
        TensorView first = TensorView.AdmitContiguous(sharedStorage, shape, ElementDType.Binary64);
        TensorView second = TensorView.AdmitContiguous(sharedStorage, shape, ElementDType.Binary64);
        TensorView different = TensorView.AdmitContiguous([1.0D, 2.0D], shape, ElementDType.Binary64);
        (TensorView retainedView, WeakReference ownerReference) = CreateRetainedOwnerView();

        // When: Shared storage mutates and garbage collection tests owner lifetime
        sharedStorage[1] = 7.0D;
        GC.Collect(GC.MaxGeneration, GCCollectionMode.Forced, blocking: true, compacting: true);
        GC.WaitForPendingFinalizers();

        // Then: Identity, zero-copy aliasing, and owner retention remain correct
        Assert.Equal(first.StorageIdentity, second.StorageIdentity);
        Assert.Equal(first.StorageIdentity.GetHashCode(), second.StorageIdentity.GetHashCode());
        Assert.NotEqual(first.StorageIdentity, different.StorageIdentity);
        Assert.Equal(7.0D, first.ReadValue<double>([1]));
        Assert.True(ownerReference.IsAlive);
        Assert.Equal([3.0D, 4.0D], retainedView.GetReadOnlyStorage<double>().ToArray());
        GC.KeepAlive(retainedView);
    }

    /// <summary>Verifies an opaque identity does not extend its allocation's lifetime.</summary>
    [Fact]
    public void ShouldReleaseOwnerWhenOnlyStorageIdentitySurvives()
    {
        // Given: An identity retained after its sole owning view leaves scope
        (StorageIdentity firstIdentity, StorageIdentity secondIdentity, WeakReference<Array> ownerReference) =
            CreateRetainedIdentitiesOnly();
        int identityHash = firstIdentity.GetHashCode();

        // When: Full collection runs while only the opaque identity remains rooted
        ForceFullCollection();

        // Then: The allocation is released while identity semantics remain stable
        Assert.False(ownerReference.TryGetTarget(out _));
        Assert.Equal(firstIdentity, secondIdentity);
        Assert.Equal(identityHash, firstIdentity.GetHashCode());
        Assert.Equal(identityHash, secondIdentity.GetHashCode());
        GC.KeepAlive(firstIdentity);
        GC.KeepAlive(secondIdentity);
    }

    /// <summary>Verifies that only a read-only typed span crosses the storage seam.</summary>
    [Fact]
    public void ShouldExposeOnlyANonWritableReadSeamWhenStorageIsInspected()
    {
        // Given: Reflection access to all TensorView instance members
        BindingFlags instanceMembers = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic;

        // When: The storage field and typed storage method are inspected
        FieldInfo storageField = Assert.Single(typeof(TensorView).GetFields(instanceMembers), field =>
            field.FieldType == typeof(Array)
        );
        MethodInfo storageMethod = Assert.Single(typeof(TensorView).GetMethods(instanceMembers), method =>
            method.Name == nameof(TensorView.GetReadOnlyStorage)
        );

        // Then: Native reads are public, but mutable array access remains internal and storage stays private
        Assert.True(storageField.IsPrivate);
        Assert.True(storageField.IsInitOnly);
        Assert.True(storageMethod.IsPublic);
        Assert.True(storageMethod.IsGenericMethodDefinition);
        Assert.Equal(typeof(ReadOnlySpan<>), storageMethod.ReturnType.GetGenericTypeDefinition());
        MethodInfo arrayMethod = Assert.Single(typeof(TensorView).GetMethods(instanceMembers), method =>
            method.Name == nameof(TensorView.GetStorageArray)
        );
        Assert.True(arrayMethod.IsAssembly);
        Assert.DoesNotContain(typeof(TensorView).GetMethods(BindingFlags.Public | BindingFlags.Instance), method =>
            method.ReturnType.IsArray
            || method.ReturnType == typeof(Array)
            || method.ReturnType.IsGenericType && method.ReturnType.GetGenericTypeDefinition() == typeof(Span<>)
        );
        Assert.DoesNotContain(typeof(TensorView).GetProperties(instanceMembers), property =>
            property.PropertyType == typeof(Array)
            || property.PropertyType == typeof(object)
            || property.PropertyType.IsArray
        );
        Assert.Empty(typeof(StorageIdentity).GetProperties(instanceMembers));
        Assert.DoesNotContain(typeof(StorageIdentity).GetFields(instanceMembers), field =>
            typeof(Array).IsAssignableFrom(field.FieldType)
        );
        Assert.All(typeof(StorageIdentity).GetFields(instanceMembers), field => Assert.True(field.IsPrivate));
    }

    private static void ForceFullCollection()
    {
        GC.Collect(GC.MaxGeneration, GCCollectionMode.Forced, blocking: true, compacting: true);
        GC.WaitForPendingFinalizers();
        GC.Collect(GC.MaxGeneration, GCCollectionMode.Forced, blocking: true, compacting: true);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static (
        StorageIdentity FirstIdentity,
        StorageIdentity SecondIdentity,
        WeakReference<Array> OwnerReference
    ) CreateRetainedIdentitiesOnly()
    {
        double[] owner = [3.0D, 4.0D];
        TensorShape shape = new([2]);
        TensorView first = TensorView.AdmitContiguous(owner, shape, ElementDType.Binary64);
        TensorView second = TensorView.AdmitContiguous(owner, shape, ElementDType.Binary64);
        return (first.StorageIdentity, second.StorageIdentity, new WeakReference<Array>(owner));
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static (TensorView View, WeakReference OwnerReference) CreateRetainedOwnerView()
    {
        double[] owner = [3.0D, 4.0D];
        return (
            TensorView.AdmitContiguous(owner, new TensorShape([2]), ElementDType.Binary64),
            new WeakReference(owner)
        );
    }
}
