using System;
using System.Collections;
using System.Collections.Generic;
using Kamerton.Contracts.V1.Configuration;

namespace Kamerton.Contracts.Configuration;

/// <summary>One parameter registry entry addressable by its canonical GRAPH-001 name.</summary>
internal interface INamedParameterEntry
{
    ParameterName Name { get; }
}

/// <summary>Base ordered parameter registry with ordinal lookup by canonical name.</summary>
internal abstract class IndexedParameterRegistry<TEntry> : IReadOnlyList<TEntry>
    where TEntry : INamedParameterEntry
{
    private readonly TEntry[] entries;
    private readonly Dictionary<string, int> indicesByName;

    protected IndexedParameterRegistry(TEntry[] entries)
    {
        ArgumentNullException.ThrowIfNull(entries);
        this.entries = entries;
        indicesByName = new Dictionary<string, int>(entries.Length, StringComparer.Ordinal);
        for (int index = 0; index < entries.Length; index++)
        {
            indicesByName.Add(entries[index].Name.CanonicalName, index);
        }
    }

    protected IndexedParameterRegistry(IndexedParameterRegistry<TEntry> source)
    {
        ArgumentNullException.ThrowIfNull(source);
        entries = source.entries;
        indicesByName = source.indicesByName;
    }

    public int Count => entries.Length;

    public TEntry this[int index] => entries[index];

    protected TEntry GetByCanonicalName(string canonicalName)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(canonicalName);
        return indicesByName.TryGetValue(canonicalName, out int index)
            ? entries[index]
            : throw new KeyNotFoundException($"Parameter registry does not contain {canonicalName}.");
    }

    public IEnumerator<TEntry> GetEnumerator()
    {
        return ((IEnumerable<TEntry>)entries).GetEnumerator();
    }

    IEnumerator IEnumerable.GetEnumerator()
    {
        return entries.GetEnumerator();
    }
}
