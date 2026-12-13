using System;
using System.IO;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.Optimized.Tests.Executions;
using Kamerton.TestSupport.Parameter;
using Xunit;

namespace Kamerton.Optimized.Tests.Parameter;

/// <summary>
/// The host memory limit the engine reads before materializing parameters: the process's own cgroup2 mount, the
/// tighter of a finite ancestor and physical memory, and a finite zero that refuses before any work.
/// </summary>
public sealed class MaterializationHostLimitTests
{
    /// <summary>Child max does not erase a finite visible cgroup ancestor or physical bound.</summary>
    [Fact]
    public void ShouldSelectTighterVisibleAncestorWhenChildLimitIsMax()
    {
        // Given: A synthetic proc/mount tree owned only by this test.
        string root = OptimizedRunnerTestContext.CreateDirectory();
        try
        {
            string proc = Path.Combine(root, "proc");
            string group = Path.Combine(root, "group");
            Directory.CreateDirectory(Path.Combine(proc, "self"));
            Directory.CreateDirectory(Path.Combine(group, "parent/child"));
            File.WriteAllText(Path.Combine(proc, "meminfo"), "MemTotal: 8192 kB\n");
            File.WriteAllText(Path.Combine(proc, "self/cgroup"), "0::/parent/child\n");
            File.WriteAllText(Path.Combine(proc, "self/mountinfo"), "1 0 0:1 / " + group + " rw - cgroup2 cgroup rw\n");
            File.WriteAllText(Path.Combine(group, "memory.max"), "max\n");
            File.WriteAllText(Path.Combine(group, "parent/memory.max"), "1048576\n");
            File.WriteAllText(Path.Combine(group, "parent/child/memory.max"), "max\n");
            // When: The same production query walks the actual process hierarchy.
            MaterializationLimit? limit = MaterializationCapacity.HostLimit(proc);
            // Then: Finite ancestor wins; replacing physical capacity with a tighter limit also wins.
            Assert.NotNull(limit);
            Assert.Equal(1UL << 20, limit.ByteCount);
            Assert.EndsWith("parent/memory.max", limit.Source, StringComparison.Ordinal);
            File.WriteAllText(Path.Combine(proc, "meminfo"), "MemTotal: 4 kB\n");
            Assert.Equal(4096UL, MaterializationCapacity.HostLimit(proc)!.ByteCount);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    /// <summary>Zero memory.max is finite and must refuse before any normal generation.</summary>
    [Fact]
    public void ShouldRefuseBeforeMaterializationWhenProcessCgroupLimitIsZero()
    {
        // Given: A production-query fixture with a finite zero, not max or unknown.
        string root = OptimizedRunnerTestContext.CreateDirectory();
        try
        {
            string proc = CreateProc(root, "/", "/scope", "0");
            MaterializationLimit? limit = MaterializationCapacity.HostLimit(proc);
            Assert.NotNull(limit);
            Assert.Equal(0UL, limit.ByteCount);
            ConfigurationRecord configuration = ConfigurationValidator.Validate(
                new ConfigurationCandidate(
                    ConfigurationRecord.ContractId,
                    new(1, 1, 1, 1, 1, false, 1.0E-6),
                    null,
                    null,
                    OptimizedExecutionTestContext.Execution<float>()
                )
            );
            UnitMultiplierNormalMath normal = new();
            // When: The actual initializer receives the observed zero.
            MaterializationCapacityException error = Assert.Throws<MaterializationCapacityException>(() =>
                ParameterInitializer.Initialize(
                    configuration,
                    OptimizedExecutionTestContext.InitializationInput(0),
                    normal,
                    () => limit
                )
            );
            // Then: Typed refusal preserves zero and precedes all normal work.
            Assert.Contains("exceeds limit 0 from runtime_query:", error.Message, StringComparison.Ordinal);
            Assert.Equal(0, normal.OperationCount);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    /// <summary>Exact-root membership is valid; unrelated bind mounts cannot constrain the process.</summary>
    [Theory]
    [InlineData("/scope", "/scope", "1048576", 1UL << 20, Label = "exact-root")]
    [InlineData("/unrelated", "/scope/child", "0", 8UL << 20, Label = "unrelated-mount")]
    public void ShouldUseOnlyProcessMountWhenItsRootIsExactOrUnrelated(
        string mountRoot,
        string process,
        string maximum,
        ulong expected
    )
    {
        // Given: A synthetic mounted subtree and an exact or unrelated process path.
        string root = OptimizedRunnerTestContext.CreateDirectory();
        try
        {
            string proc = CreateProc(root, mountRoot, process, maximum);
            // When: Production query maps process membership before reading memory.max.
            MaterializationLimit? limit = MaterializationCapacity.HostLimit(proc);
            // Then: Only the process's own mount can supply a finite limit.
            Assert.NotNull(limit);
            Assert.Equal(expected, limit.ByteCount);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    private static string CreateProc(string root, string mountRoot, string process, string maximum)
    {
        string proc = Path.Combine(root, "proc");
        string group = Path.Combine(root, "group");
        Directory.CreateDirectory(Path.Combine(proc, "self"));
        Directory.CreateDirectory(group);
        File.WriteAllText(Path.Combine(proc, "meminfo"), "MemTotal: 8192 kB\n");
        File.WriteAllText(Path.Combine(proc, "self/cgroup"), "0::" + process + "\n");
        File.WriteAllText(
            Path.Combine(proc, "self/mountinfo"),
            "1 0 0:1 " + mountRoot + " " + group + " rw - cgroup2 cgroup rw\n"
        );
        File.WriteAllText(Path.Combine(group, "memory.max"), maximum);
        return proc;
    }
}
