using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using System.Reflection;
using System.Security.Cryptography;

namespace Kamerton.SnapshotArtifacts.Selftest;

/// <summary>
/// Caches immutable authenticated embedded selftest inventories per assembly when no custom reader is used.
/// </summary>
internal static class EmbeddedSelftestResources
{
    private static readonly ConcurrentDictionary<Assembly, Lazy<SelftestFixtureInventory>> Inventories = new();

    internal static SelftestFixtureInventory ReadInventory(Assembly owner, Func<string, byte[]>? readResource = null)
    {
        if (readResource is not null)
        {
            return AuthenticateInventory(owner, readResource);
        }

        Lazy<SelftestFixtureInventory> entry = Inventories.GetOrAdd(owner, static target =>
            new(() => AuthenticateInventory(target, null))
        );
        try
        {
            return entry.Value;
        }
        catch
        {
            _ = Inventories.TryRemove(KeyValuePair.Create(owner, entry));
            throw;
        }
    }

    internal static byte[] ReadResource(Assembly owner, string name)
    {
        using Stream fixture = owner.GetManifestResourceStream(name)
            ?? throw new IOException("A declared selftest fixture is not retained in the build.");
        if (fixture.CanSeek && fixture.Length <= Array.MaxLength)
        {
            byte[] bytes = new byte[fixture.Length];
            fixture.ReadExactly(bytes);
            return bytes;
        }

        using MemoryStream retained = new();
        fixture.CopyTo(retained);
        return retained.ToArray();
    }

    private static SelftestFixtureInventory AuthenticateInventory(Assembly owner, Func<string, byte[]>? readResource)
    {
        byte[] Resource(string name)
        {
            return readResource is null ? ReadResource(owner, name) : readResource(name);
        }
        Assembly objects = typeof(DeclaredSelftestRoster).Assembly;
        byte[] inventory = Resource(owner.GetName().Name + ".Selftest.Inventory");
        byte[] Read(string name)
        {
            string resourceName = objects.GetName().Name + ".Selftest." + name;
            return readResource is null ? ReadResource(objects, resourceName) : Resource(resourceName);
        }
        return SelftestFixtureInventory.Authenticate(
            inventory,
            checked((ulong)inventory.LongLength),
            Convert.ToHexStringLower(SHA256.HashData(inventory)),
            Read
        );
    }
}
