using System;
using System.Globalization;
using System.IO;
using Kamerton.Optimized.Configuration;
using Xunit;

namespace Kamerton.Optimized.Tests.Configuration;

/// <summary>The default row-worker count: one per physical core of the allowed CPUs, at most the runtime's.</summary>
public sealed class ProcessorTopologyTests
{
    /// <summary>Logical CPUs of one core give one worker, however many of them the process may use.</summary>
    /// <param name="allowed">The process's allowed CPU list.</param>
    /// <param name="expected">The number of distinct cores in that list.</param>
    [Theory]
    [InlineData("0-3", 2, Label = "both-siblings-of-two-cores")]
    [InlineData("0,2", 2, Label = "one-sibling-of-each-core")]
    [InlineData("1", 1, Label = "one-sibling-of-one-core")]
    public void ShouldCountEachCoreOnceWhenItsSiblingsAreAllowed(string allowed, int expected)
    {
        // Given: four logical CPUs, where CPUs 0 and 1 share one core and CPUs 2 and 3 share another.
        string root = OptimizedRunnerTestContext.CreateDirectory();
        try
        {
            string status = WriteStatus(root, allowed);
            string cpuRoot = WriteSiblings(root, "core_cpus_list", "0-1", "0-1", "2-3", "2-3");

            // When: the default worker count is read for that allowed set.
            int workers = ProcessorTopology.PhysicalCoreCount(status, cpuRoot, processorCount: 4);

            // Then: each core of the allowed set gives exactly one worker.
            Assert.Equal(expected, workers);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    /// <summary>A runtime count below the core count, from a quota or DOTNET_PROCESSOR_COUNT, wins.</summary>
    [Fact]
    public void ShouldNotExceedProcessorCountWhenTheRuntimeAllowsFewerCpus()
    {
        // Given: four allowed CPUs on four cores, under an older kernel that names only thread_siblings_list.
        string root = OptimizedRunnerTestContext.CreateDirectory();
        try
        {
            string status = WriteStatus(root, "0-3");
            string cpuRoot = WriteSiblings(root, "thread_siblings_list", "0", "1", "2", "3");

            // When: the runtime reports two logical CPUs, and then eight.
            int capped = ProcessorTopology.PhysicalCoreCount(status, cpuRoot, processorCount: 2);
            int uncapped = ProcessorTopology.PhysicalCoreCount(status, cpuRoot, processorCount: 8);

            // Then: two caps the four cores, and eight leaves one worker per core.
            Assert.Equal(2, capped);
            Assert.Equal(4, uncapped);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    /// <summary>Unknown topology falls back to the runtime's logical count instead of guessing a core count.</summary>
    [Fact]
    public void ShouldUseProcessorCountWhenTopologyCannotBeRead()
    {
        // Given: one status file with an allowed list but no topology, and one tree with no status file at all.
        string root = OptimizedRunnerTestContext.CreateDirectory();
        try
        {
            string status = WriteStatus(root, "0-3");
            string missingTopology = Path.Combine(root, "no-cpu-folders");
            string missingStatus = Path.Combine(root, "no-status");

            // When: the default worker count is read from either.
            int withoutTopology = ProcessorTopology.PhysicalCoreCount(status, missingTopology, processorCount: 6);
            int withoutStatus = ProcessorTopology.PhysicalCoreCount(missingStatus, missingTopology, processorCount: 6);

            // Then: both use every logical CPU the runtime allows.
            Assert.Equal(6, withoutTopology);
            Assert.Equal(6, withoutStatus);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    /// <summary>The kernel's CPU list grammar: single CPUs and inclusive ranges, separated by commas.</summary>
    [Fact]
    public void ShouldReadEveryCpuWhenTheListHasRangesAndGaps()
    {
        // Given: one list with ranges and gaps, and malformed lists.
        string list = "0-1,4,6-7\n";
        int[] expected = [0, 1, 4, 6, 7];

        // When: they are parsed.
        int[]? cpus = ProcessorTopology.ParseCpuList(list);

        // Then: the valid list gives each CPU once, in order, and a malformed list gives nothing.
        Assert.Equal(expected, cpus);
        Assert.Null(ProcessorTopology.ParseCpuList("3-1"));
        Assert.Null(ProcessorTopology.ParseCpuList("0-1-2"));
        Assert.Null(ProcessorTopology.ParseCpuList("cpu0"));
        Assert.Null(ProcessorTopology.ParseCpuList(""));
    }

    /// <summary>The value the engine uses, read once at load, stays within the runtime's logical count.</summary>
    [Fact]
    public void ShouldStayWithinProcessorCountWhenReadFromThisMachine()
    {
        // Given: this machine's real status and topology files.
        int processorCount = Environment.ProcessorCount;

        // When: the engine's default is read.
        int workers = ProcessorTopology.DefaultWorkerCount;

        // Then: it is at least one worker and never more than the runtime's logical CPUs.
        Assert.InRange(workers, 1, processorCount);
    }

    private static string WriteStatus(string root, string allowed)
    {
        string status = Path.Combine(root, "status");
        File.WriteAllText(status, "Name:\tdotnet\nCpus_allowed:\tff\nCpus_allowed_list:\t" + allowed + "\n");
        return status;
    }

    private static string WriteSiblings(string root, string fileName, params string[] siblingsByCpu)
    {
        string cpuRoot = Path.Combine(root, "cpu");
        for (int cpu = 0; cpu < siblingsByCpu.Length; cpu++)
        {
            string topology = Path.Combine(cpuRoot, "cpu" + cpu.ToString(CultureInfo.InvariantCulture), "topology");
            Directory.CreateDirectory(topology);
            File.WriteAllText(Path.Combine(topology, fileName), siblingsByCpu[cpu] + "\n");
        }
        return cpuRoot;
    }
}
