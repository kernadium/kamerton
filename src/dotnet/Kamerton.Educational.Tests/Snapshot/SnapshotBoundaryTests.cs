using System;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Tests.ActivationCaches;
using Kamerton.Educational.Tests.Forward;
using Kamerton.RunnerSupport;
using Kamerton.SnapshotArtifacts;
using Kamerton.TensorPack;
using Xunit;

namespace Kamerton.Educational.Tests.Snapshot;

/// <summary>
/// Checks shared authentication package boundaries and retained-input lifetime without widening publication authority.
/// </summary>
public sealed class SnapshotBoundaryTests
{
    /// <summary>The family helper has only codec dependencies and precisely named internal consumers.</summary>
    [Fact]
    public void ShouldKeepSnapshotPackageInternalWhenItsDependenciesAreInspected()
    {
        // Given: The assembly containing shared immutable snapshot authentication.
        Assembly assembly = typeof(SnapshotArtifactSource).Assembly;

        // When: Actual emitted project references, exports and friend assemblies are inspected.
        string[] references =
        [
            .. assembly
                .GetReferencedAssemblies()
                .Select(value => value.Name!)
                .Where(value => value.StartsWith("Kamerton.", StringComparison.Ordinal))
                .Order(StringComparer.Ordinal),
        ];
        string[] friends =
        [
            .. assembly
                .GetCustomAttributes<InternalsVisibleToAttribute>()
                .Select(value => value.AssemblyName)
                .Order(StringComparer.Ordinal),
        ];

        // Then: No engine, RunnerSupport, dispatch or public API dependency has entered the package.
        string[] expectedReferences = ["Kamerton.Contracts", "Kamerton.TensorPack"];
        Assert.Equal(expectedReferences, references);
        Assert.Empty(assembly.GetExportedTypes());
        // The closed RunnerSupport row driver may consume internal roster/row records; sorting normalizes friend order.
        string[] expectedFriends =
        [
            "Kamerton.Diagnostics",
            "Kamerton.Educational",
            "Kamerton.Educational.Tests",
            "Kamerton.Optimized",
            "Kamerton.Optimized.Tests",
            "Kamerton.RunnerSupport",
        ];
        Assert.Equal(expectedFriends, friends);
        Assert.Equal(expectedFriends, friends.Reverse().Order(StringComparer.Ordinal));
        Assert.Throws<Xunit.Sdk.EqualException>(() =>
            Assert.Equal(expectedFriends, friends.Append("Kamerton.UnauthorizedConsumer").Order(StringComparer.Ordinal))
        );
        Assert.Throws<Xunit.Sdk.EqualException>(() =>
            Assert.Equal(expectedFriends, friends.Where(name => name != "Kamerton.Diagnostics"))
        );
        Assert.Throws<Xunit.Sdk.EqualException>(() =>
            Assert.Equal(expectedFriends, friends.Where(name => name != "Kamerton.RunnerSupport"))
        );
        Assert.DoesNotContain(
            typeof(SnapshotArtifactSource).GetConstructors(
                BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic
            ),
            constructor => !constructor.IsPrivate
        );
    }

    /// <summary>
    /// A failed authentication consumes and closes the passed handle instead of leaking an unvalidated owner.
    /// </summary>
    [Fact]
    public void ShouldCloseOwnedInputWhenTensorPackAuthenticationFails()
    {
        // Given: A valid staged native payload but an incorrect caller-declared digest.
        using SnapshotArtifactSource original = SnapshotTensorArtifacts.Prepare([
            ForwardOperationTestContext.Floating("output", [], [1F]),
        ]);
        MemoryStream bytes = new();
        original.Source.CopyTo(bytes);
        bytes.Position = 0;
        TensorPackResourceBudget budget = new(original.ByteCount, 1, original.ByteCount);

        // When: The factory authenticates every byte before returning an owner.
        Assert.Throws<TensorPackFormatException>(() =>
            SnapshotArtifactSource.Authenticate(bytes, original.ByteCount, new string('0', 64), budget)
        );

        // Then: No usable handle escapes the failed admission, while the original authenticated owner is unchanged.
        Assert.False(bytes.CanRead);
        Assert.True(original.Source.CanRead);
    }

    /// <summary>
    /// Retained reopening repeats the existing path policy after an initially lawful regular file changes.
    /// </summary>
    [Fact]
    public void ShouldRejectRetainedInputWhenAdmittedPathBecomesSymbolicLink()
    {
        // Given: An ordinary regular input opened through the shared retained-input seam.
        using ForwardOperationTestContext context = ActivationCacheOperationTests.Create();
        ArtifactReference input = context.Request["inputs"]!
            .AsArray()
            .Single(node => node!["name"]!.GetValue<string>() == "input")!
            .Deserialize<ArtifactReference>()!;
        string requestPath = Path.Combine(context.DirectoryPath, "request.json");
        using (FileStream initial = ArtifactPath.OpenRetainedInput(requestPath, input))
        {
            Assert.True(initial.CanRead);
        }
        string path = Path.Combine(context.DirectoryPath, input.Path);
        string moved = path + ".retained-original";
        File.Move(path, moved);
        File.CreateSymbolicLink(path, moved);

        // When: Cache restoration or republication reopens the replaced path.
        IOException error = Assert.Throws<IOException>(() => ArtifactPath.OpenRetainedInput(requestPath, input));

        // Then: The symlink policy is not bypassed by the later retained read.
        Assert.Contains("symbolic link", error.Message, StringComparison.Ordinal);
        Assert.True(File.Exists(moved));
    }
}
