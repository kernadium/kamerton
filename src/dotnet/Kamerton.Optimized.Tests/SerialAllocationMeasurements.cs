using Xunit;

namespace Kamerton.Optimized.Tests;

/// <summary>Allocation measurements run alone, so no concurrent test fills the thread-pool queue they use.</summary>
[CollectionDefinition(nameof(SerialAllocationMeasurements), DisableParallelization = true)]
public sealed class SerialAllocationMeasurements
{
    // Derived: 1,000 measured calls require at least 24,000 bytes for even a single minimum 24-byte object
    // allocation per call on 64-bit .NET, which strictly exceeds ThreadPoolGrowthAllowanceBytes (20,480 bytes).
    internal const int MeasuredIterations = 1000;

    // Derived: the thread pool work queue's growth step for 1,024 slots is 16,640 bytes (16 bytes per slot plus
    // 256 bytes), so 20,480 bytes covers one growth step while one 24-byte allocation per call over 1,000 calls
    // (24,000 bytes) still fails.
    internal const long ThreadPoolGrowthAllowanceBytes = 20480;
}
