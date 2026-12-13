using System;
using Kamerton.Contracts.Semantics;

namespace Kamerton.Optimized.Kernels;

/// <summary>Engine-owned typed allocation whose views borrow without copying.</summary>
public sealed class OwnedTensorStorage<TStorage>
    where TStorage : unmanaged
{
    private readonly TStorage[] storage;

    private OwnedTensorStorage(TStorage[] storage)
    {
        this.storage = storage;
        Identity = StorageIdentity.ForOwner(storage);
    }

    /// <summary>Gets the number of storage elements available to a bounded view.</summary>
    public ulong Extent => checked((ulong)storage.LongLength);

    /// <summary>Gets the allocation identity required by a matching view descriptor.</summary>
    public StorageIdentity Identity { get; }

    /// <summary>Gets read-only storage; callers cannot mutate a retained graph input.</summary>
    public ReadOnlySpan<TStorage> Values => storage;

    /// <summary>Captures caller storage without exposing the internal ownership-transfer path.</summary>
    /// <param name="values">Values to copy into a new immutable allocation.</param>
    public OwnedTensorStorage(ReadOnlySpan<TStorage> values)
        : this(values.ToArray()) { }

    internal static OwnedTensorStorage<TStorage> TakeOwnership(TStorage[] storage)
    {
        ArgumentNullException.ThrowIfNull(storage);
        return new OwnedTensorStorage<TStorage>(storage);
    }

    internal TStorage[] BorrowArray()
    {
        return storage;
    }
}
