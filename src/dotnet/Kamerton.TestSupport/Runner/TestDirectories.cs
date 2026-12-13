using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using Xunit;
using Xunit.v3;

[assembly: Parallelization(MaxThreads = 8)]
[assembly: Kamerton.TestSupport.Runner.DeleteTestDirectories]

namespace Kamerton.TestSupport.Runner;

/// <summary>
/// Temporary folders of one test: each folder made through <see cref="Create"/> is deleted when the test that made it
/// ends. Folders made outside a running test, and any left behind by a test whose end was never reported, are deleted
/// when the test process exits.
/// </summary>
internal static class TestDirectories
{
    private static readonly ConcurrentDictionary<string, ConcurrentBag<string>> ByTest = new(StringComparer.Ordinal);
    private static readonly ConcurrentBag<string> OutsideTests = [];

    static TestDirectories()
    {
        AppDomain.CurrentDomain.ProcessExit += (_, _) =>
            DeleteAll(OutsideTests.Concat(ByTest.Values.SelectMany(paths => paths)));
    }

    /// <summary>Creates a new empty folder under the system temporary folder and schedules its deletion.</summary>
    internal static string Create(string prefix)
    {
        string path = Path.Combine(Path.GetTempPath(), $"{prefix}-{Guid.NewGuid():N}");
        Directory.CreateDirectory(path);
        string? testId = TestContext.Current.Test?.UniqueID;
        ConcurrentBag<string> owner = testId is null ? OutsideTests : ByTest.GetOrAdd(testId, _ => []);
        owner.Add(path);
        return path;
    }

    internal static void DeleteForTest(string testId)
    {
        if (ByTest.TryRemove(testId, out ConcurrentBag<string>? paths))
        {
            DeleteAll(paths);
        }
    }

    private static void DeleteAll(IEnumerable<string> paths)
    {
        foreach (string path in paths)
        {
            try
            {
                Directory.Delete(path, recursive: true);
            }
            catch (IOException)
            {
                // A process still holding a file in the folder leaves it for the operating system's temporary cleanup.
            }
            catch (UnauthorizedAccessException)
            {
                // Same as above: cleanup of a test folder must never fail a test.
            }
        }
    }
}

/// <summary>Deletes the temporary folders a test made once the test has ended, whether it passed or failed.</summary>
[AttributeUsage(AttributeTargets.Assembly)]
public sealed class DeleteTestDirectoriesAttribute : BeforeAfterTestAttribute
{
    /// <inheritdoc/>
    public override void After(MethodInfo methodUnderTest, IXunitTest test)
    {
        TestDirectories.DeleteForTest(test.UniqueID);
    }
}
