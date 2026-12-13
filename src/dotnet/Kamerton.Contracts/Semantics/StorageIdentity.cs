using System;
using System.Runtime.CompilerServices;

namespace Kamerton.Contracts.Semantics;

/// <summary>Opaque process-local identity of one engine-owned storage allocation.</summary>
public sealed class StorageIdentity : IEquatable<StorageIdentity>
{
    private static readonly ConditionalWeakTable<object, IdentityToken> Tokens = [];
    private readonly IdentityToken token;

    private StorageIdentity(IdentityToken token)
    {
        this.token = token;
    }

    /// <summary>Returns the stable process-local identity associated with an allocation owner.</summary>
    public static StorageIdentity ForOwner(object owner)
    {
        ArgumentNullException.ThrowIfNull(owner);
        return new StorageIdentity(Tokens.GetValue(owner, static _ => new IdentityToken()));
    }

    /// <inheritdoc />
    public bool Equals(StorageIdentity? other)
    {
        return other is not null && ReferenceEquals(token, other.token);
    }

    /// <inheritdoc />
    public override bool Equals(object? obj)
    {
        return Equals(obj as StorageIdentity);
    }

    /// <inheritdoc />
    public override int GetHashCode()
    {
        return RuntimeHelpers.GetHashCode(token);
    }

    /// <summary>Returns whether two values identify the same storage allocation.</summary>
    public static bool operator ==(StorageIdentity? left, StorageIdentity? right)
    {
        return left is null ? right is null : left.Equals(right);
    }

    /// <summary>Returns whether two values identify different storage allocations.</summary>
    public static bool operator !=(StorageIdentity? left, StorageIdentity? right)
    {
        return !(left == right);
    }

    private sealed class IdentityToken { }
}
