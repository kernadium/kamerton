using System.Linq;
using System.Threading.Tasks;
using Kamerton.Optimized.Kernels;
using Xunit;
using static Kamerton.Optimized.Tests.Kernels.OptimizedKernelTestContext;
using OptimizedKernelSet = Kamerton.Optimized.Kernels.KernelSet.OptimizedKernelSet<float>;

namespace Kamerton.Optimized.Tests.Kernels;

/// <summary>Verifies off-hot-path dotnet_optimized invocation identities under concurrent callers.</summary>
public sealed class KernelConcurrencyTests
{
    /// <summary>Verifies one kernel set never issues duplicate cache sequences concurrently.</summary>
    [Fact]
    public void ShouldAllocateUniqueCacheSequenceWhenForwardsRunConcurrently()
    {
        // Given: One kernel-set instance and a shared immutable direct input view.
        OptimizedKernelSet kernels = CreateKernelSet();
        TensorViewBinding input = ContiguousView([1], [1]);
        ulong[] sequences = new ulong[64];

        // When: Independent forward invocations allocate cache identities concurrently.
        Parallel.For(0, sequences.Length, index =>
            sequences[index] = kernels.SiluForward(input, Scope()).Cache.Sequence
        );

        // Then: Every invocation receives exactly one member of the monotonic sequence range.
        Assert.Equal(sequences.Length, sequences.Distinct().Count());
        Assert.Equal(Enumerable.Range(1, sequences.Length).Select(value => checked((ulong)value)), sequences.Order());
    }
}
