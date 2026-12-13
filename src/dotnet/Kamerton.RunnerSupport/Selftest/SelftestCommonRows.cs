using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Diagnostics.Selftest;
using Kamerton.SnapshotArtifacts.Selftest;

namespace Kamerton.RunnerSupport.Selftest;

/// <summary>
/// Engine-owned executions of the four common selftest rows; the row reading and comparison are shared.
/// </summary>
internal sealed class SelftestCommonCalls(
    Func<IReadOnlyList<ScalarSelftestVector>, byte[]> executeScalar,
    Func<IReadOnlyList<PermutationSelftestVector>, byte[]> executePermutation,
    Func<IReadOnlyList<NormalSelftestVector>, Action?, byte[]> executeNormal,
    Func<InitializationSelftestInputs, ExecutionConfiguration, Action?, byte[]> executeInitialization
)
{
    internal Func<IReadOnlyList<ScalarSelftestVector>, byte[]> ExecuteScalar { get; } = executeScalar;
    internal Func<IReadOnlyList<PermutationSelftestVector>, byte[]> ExecutePermutation { get; } = executePermutation;
    internal Func<IReadOnlyList<NormalSelftestVector>, Action?, byte[]> ExecuteNormal { get; } = executeNormal;
    internal Func<
        InitializationSelftestInputs,
        ExecutionConfiguration,
        Action?,
        byte[]
    > ExecuteInitialization { get; } = executeInitialization;
}

/// <summary>
/// Reads one common selftest row, runs the engine's execution and compares it with the expected bytes.
/// </summary>
internal static class SelftestCommonRows
{
    internal static SelftestExecutionRowResult Execute(
        DeclaredSelftestRow row,
        ExecutionConfiguration route,
        Func<string, byte[]> read,
        Action? numericalStarted,
        SelftestCommonCalls calls
    )
    {
        string fixtureId = row.FixtureId;
        string digest = row.InputSha256;
        byte[] input = read(digest);
        byte[] Run<TInputs>(TInputs inputs, Func<TInputs, byte[]> execute)
        {
            numericalStarted?.Invoke();
            return execute(inputs);
        }
        byte[] observed = fixtureId switch
        {
            "dtype_scalar_conversion_kat" => Run(ScalarSelftestInputs.Read(input, digest), calls.ExecuteScalar),
            "random_permutation_kat" => Run(
                PrngSelftestInputs.ReadPermutation(input, digest),
                calls.ExecutePermutation
            ),
            "normal_random_numbers_kat" => calls.ExecuteNormal(
                PrngSelftestInputs.ReadNormal(input, digest, read),
                numericalStarted
            ),
            "initialization_kat" => calls.ExecuteInitialization(
                InitializationSelftestInputs.Authenticate(input, (ulong)input.LongLength, digest, read),
                route,
                numericalStarted
            ),
            _ => throw new JsonException("Unsupported common selftest row."),
        };
        byte[] expected = read(row.ExpectedSha256);
        return new(fixtureId, observed.AsSpan().SequenceEqual(expected), new([]))
        {
            ExpectedIdentities = new([SelftestContentIdentity.Exact(fixtureId, expected)]),
            ObservedIdentities = new([SelftestContentIdentity.Exact(fixtureId, observed)]),
        };
    }
}
