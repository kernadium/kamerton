using System;
using System.Text.Json.Serialization;
using Kamerton.Contracts.V1.Capability;

namespace Kamerton.Contracts.V1;

/// <summary>Exact nine-slot topology denominator for one device route.</summary>
public sealed class CapabilityTopology
{
    /// <summary>Creates the complete protocol-1.0 topology structure.</summary>
    public CapabilityTopology(
        CapabilityFactSlot<string> computeUnitCount,
        CapabilityFactSlot<string> waveWidth,
        CacheHierarchy cacheHierarchy,
        CapabilityFactSlot<string> sharedMemorySize
    )
    {
        ArgumentNullException.ThrowIfNull(computeUnitCount);
        ArgumentNullException.ThrowIfNull(waveWidth);
        ArgumentNullException.ThrowIfNull(cacheHierarchy);
        ArgumentNullException.ThrowIfNull(sharedMemorySize);
        CapabilityContractValidation.RequirePositiveUInt64WhenReported(computeUnitCount, nameof(computeUnitCount));
        CapabilityContractValidation.RequirePositiveUInt64WhenReported(waveWidth, nameof(waveWidth));
        CapabilityContractValidation.RequirePositiveUInt64WhenReported(sharedMemorySize, nameof(sharedMemorySize));
        ComputeUnitCount = computeUnitCount;
        WaveWidth = waveWidth;
        CacheHierarchy = cacheHierarchy;
        SharedMemorySize = sharedMemorySize;
    }

    /// <summary>Gets the reported, unavailable, or inapplicable compute-unit count.</summary>
    [JsonPropertyName("compute_unit_count"), JsonPropertyOrder(0)]
    public CapabilityFactSlot<string> ComputeUnitCount { get; }

    /// <summary>Gets the reported, unavailable, or inapplicable vector wave width.</summary>
    [JsonPropertyName("wave_width"), JsonPropertyOrder(1)]
    public CapabilityFactSlot<string> WaveWidth { get; }

    /// <summary>Gets the exact L1, L2, and LLC cache hierarchy.</summary>
    [JsonPropertyName("cache_hierarchy"), JsonPropertyOrder(2)]
    public CacheHierarchy CacheHierarchy { get; }

    /// <summary>Gets the reported, unavailable, or inapplicable shared-memory size.</summary>
    [JsonPropertyName("shared_memory_size"), JsonPropertyOrder(3)]
    public CapabilityFactSlot<string> SharedMemorySize { get; }
}

/// <summary>Closed L1, L2, and last-level cache hierarchy.</summary>
public sealed class CacheHierarchy(CacheLevel l1, CacheLevel l2, CacheLevel llc)
{
    /// <summary>Gets the L1 cache facts.</summary>
    [JsonPropertyName("l1"), JsonPropertyOrder(0)]
    public CacheLevel L1 { get; } = l1 ?? throw new ArgumentNullException(nameof(l1));

    /// <summary>Gets the L2 cache facts.</summary>
    [JsonPropertyName("l2"), JsonPropertyOrder(1)]
    public CacheLevel L2 { get; } = l2 ?? throw new ArgumentNullException(nameof(l2));

    /// <summary>Gets the last-level cache facts.</summary>
    [JsonPropertyName("llc"), JsonPropertyOrder(2)]
    public CacheLevel Llc { get; } = llc ?? throw new ArgumentNullException(nameof(llc));
}

/// <summary>Independent capacity and line-size facts for one cache level.</summary>
public sealed class CacheLevel(CapabilityFactSlot<CacheCapacity> capacity, CapabilityFactSlot<string> lineSize)
{
    /// <summary>Gets the cache capacity fact.</summary>
    [JsonPropertyName("capacity"), JsonPropertyOrder(0)]
    public CapabilityFactSlot<CacheCapacity> Capacity { get; } =
        capacity ?? throw new ArgumentNullException(nameof(capacity));

    /// <summary>Gets the cache line-size fact.</summary>
    [JsonPropertyName("line_size"), JsonPropertyOrder(1)]
    public CapabilityFactSlot<string> LineSize { get; } = RequireLineSize(lineSize);

    private static CapabilityFactSlot<string> RequireLineSize(CapabilityFactSlot<string> candidate)
    {
        ArgumentNullException.ThrowIfNull(candidate, nameof(lineSize));
        CapabilityContractValidation.RequirePositiveUInt64WhenReported(candidate, nameof(lineSize));
        return candidate;
    }
}

/// <summary>Closed reported cache-capacity value.</summary>
public sealed record CacheCapacity
{
    /// <summary>Creates one canonical cache-capacity value.</summary>
    public CacheCapacity(string bytesPerInstance, string instanceCount, string sharingScopeId)
    {
        BytesPerInstance = CapabilityContractValidation.RequirePositiveUInt64(
            bytesPerInstance,
            nameof(bytesPerInstance)
        );
        InstanceCount = CapabilityContractValidation.RequirePositiveUInt64(instanceCount, nameof(instanceCount));
        SharingScopeId = CapabilityContractValidation.RequireIdentity(sharingScopeId, nameof(sharingScopeId));
    }

    /// <summary>Gets the canonical bytes per cache instance.</summary>
    [JsonPropertyName("bytes_per_instance"), JsonPropertyOrder(0)]
    public string BytesPerInstance { get; }

    /// <summary>Gets the canonical cache instance count.</summary>
    [JsonPropertyName("instance_count"), JsonPropertyOrder(1)]
    public string InstanceCount { get; }

    /// <summary>Gets the registered stable sharing-scope identity.</summary>
    [JsonPropertyName("sharing_scope_id"), JsonPropertyOrder(2)]
    public string SharingScopeId { get; }
}
