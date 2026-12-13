using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using Kamerton.SnapshotArtifacts;

namespace Kamerton.TestSupport.StoredAnswerComparison;

/// <summary>One authenticated calibrated inventory row returned by kamerton_canonical.</summary>
internal sealed record CalibratedInventoryEntry(
    string CaseId,
    string RosterId,
    string NumericMode,
    string PhaseId,
    string Family,
    string Role,
    string ComparisonId,
    bool ControlScreenMet
)
{
    internal string RoleKey => string.Join('\0', CaseId, RosterId, NumericMode, PhaseId, Family, Role);
}

/// <summary>Four binary checkpoint members passed to the canonical optimizer judge.</summary>
internal sealed record CanonicalOptimizerMembers(byte[] Parameters, byte[] Descriptor, byte[] State, byte[] Ledger);

/// <summary>One role verdict parsed from the canonical Python judge output.</summary>
internal sealed record CanonicalRoleVerdict(
    string RoleIdentifier,
    bool Passed,
    bool IsNoEvidence,
    string? NoEvidenceReasonId,
    IReadOnlyList<string> FailureReasonIds,
    string RawJson
);

/// <summary>Graph forward and backward verdicts returned by the canonical Python judge.</summary>
internal sealed record CanonicalGraphPhaseVerdict(
    string RosterId,
    string PhaseId,
    IReadOnlyList<CanonicalRoleVerdict> ForwardRoles,
    IReadOnlyList<CanonicalRoleVerdict> BackwardRoles
);

/// <summary>Optimizer per-role and exact verdicts returned by the canonical Python judge.</summary>
internal sealed record CanonicalOptimizerPhaseVerdict(
    string RosterId,
    string PhaseId,
    string WholeAssetStatus,
    IReadOnlyList<string> ExactFailureReasonIds,
    IReadOnlyList<CanonicalRoleVerdict> Roles
);

/// <summary>
/// Single shared test-only transport to the canonical Python judge (kamerton_canonical) used across
/// .NET test projects. Contains no numerical tolerance or calibration logic.
/// </summary>
internal sealed class CanonicalStoredAnswerTransport
{
    private const int MaximumOutputByteCount = 2_097_152;
    private const int JudgeTimeoutMilliseconds = 60_000;

    private static readonly Lazy<CanonicalStoredAnswerTransport> SharedInstance = new(() =>
        new CanonicalStoredAnswerTransport(StoredAnswerCaseCatalog.LoadDefault())
    );

    private readonly StoredAnswerCaseCatalog catalog;
    private readonly Lazy<List<CalibratedInventoryEntry>> calibratedInventory;

    private CanonicalStoredAnswerTransport(StoredAnswerCaseCatalog catalog)
    {
        this.catalog = catalog;
        calibratedInventory = new Lazy<List<CalibratedInventoryEntry>>(FetchCalibratedInventory);
    }

    internal static CanonicalStoredAnswerTransport Current => SharedInstance.Value;

    internal IReadOnlyList<CalibratedInventoryEntry> CalibratedInventory => calibratedInventory.Value;

    internal StoredAnswerCase GetCase(string rosterId, string numericMode)
    {
        return catalog.GetCase(rosterId, numericMode);
    }

    internal byte[] ReadRetainedGoldenObject(string digest)
    {
        return catalog.ReadRetainedGoldenObject(digest);
    }

    internal Task<JsonDocument> ComparePhase01GraphCaptureAsync(
        byte[] manifest,
        SnapshotArtifactSource forward,
        SnapshotArtifactSource backward
    )
    {
        object payload = new
        {
            manifest = BytePacket(manifest),
            forward = BytePacket(StoredAnswerCaseCatalog.ReadVerifiedSnapshotBytes(forward)),
            backward = BytePacket(StoredAnswerCaseCatalog.ReadVerifiedSnapshotBytes(backward)),
        };
        return RunCanonicalJsonScriptAsync(CanonicalJudgeScripts.Phase01Capture, payload);
    }

    internal CanonicalGraphPhaseVerdict CompareGraphPhase(
        StoredAnswerCase scenario,
        string phaseId,
        byte[] forwardPack,
        byte[] backwardPack
    )
    {
        object payload = new
        {
            manifest_reference = ManifestReference(scenario),
            numeric_mode = scenario.NumericMode,
            phase_id = phaseId,
            forward = BytePacket(forwardPack),
            backward = BytePacket(backwardPack),
        };
        using JsonDocument response = RunCanonicalJsonScript(CanonicalJudgeScripts.Graph, payload);
        JsonElement[] phases = [.. response.RootElement.EnumerateArray()];
        if (phases.Length != 2)
        {
            throw new InvalidDataException("Canonical graph judge must return forward and backward verdicts.");
        }

        VerifyGraphPhaseIdentity(phases[0], "forward", scenario.ManifestSha256, forwardPack);
        VerifyGraphPhaseIdentity(phases[1], "backward", scenario.ManifestSha256, backwardPack);
        return new CanonicalGraphPhaseVerdict(
            scenario.RosterId,
            phaseId,
            ParseRoles(phases[0], "stored_name"),
            ParseRoles(phases[1], "stored_name")
        );
    }

    internal CanonicalOptimizerPhaseVerdict CompareOptimizerPhase(
        StoredAnswerCase scenario,
        uint applyIndex,
        CanonicalOptimizerMembers members
    )
    {
        string phaseId = "apply" + applyIndex.ToString("D2", CultureInfo.InvariantCulture);
        object payload = new
        {
            manifest_reference = ManifestReference(scenario),
            numeric_mode = scenario.NumericMode,
            phase = phaseId,
            members = new[]
            {
                BytePacket(members.Parameters),
                BytePacket(members.Descriptor),
                BytePacket(members.State),
                BytePacket(members.Ledger),
            },
        };
        using JsonDocument response = RunCanonicalJsonScript(CanonicalJudgeScripts.Optimizer, payload);
        JsonElement root = response.RootElement;
        if (
            !string.Equals(
                root.GetProperty("manifest_sha256").GetString(),
                scenario.ManifestSha256,
                StringComparison.Ordinal
            )
        )
        {
            throw new InvalidDataException("Canonical optimizer judge manifest digest differs.");
        }

        string wholeStatus = root.GetProperty("result").GetProperty("status").GetString() ?? string.Empty;
        string[] exactFailures =
        [
            .. root.GetProperty("exact_failure_reason_ids").EnumerateArray().Select(item => item.GetString()!),
        ];
        return new CanonicalOptimizerPhaseVerdict(
            scenario.RosterId,
            phaseId,
            wholeStatus,
            exactFailures,
            ParseRoles(root, "comparison_id")
        );
    }

    internal ProcessStartInfo CreatePythonStartInfo(string script)
    {
        string pythonPath = Path.Combine(catalog.RepositoryRoot, ".venv", "bin", "python");
        if (!File.Exists(pythonPath))
        {
            throw new FileNotFoundException("Locked repository Python interpreter is absent.", pythonPath);
        }

        ProcessStartInfo startInfo = new(pythonPath)
        {
            UseShellExecute = false,
            RedirectStandardInput = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            WorkingDirectory = catalog.RepositoryRoot,
        };
        startInfo.ArgumentList.Add("-c");
        startInfo.ArgumentList.Add(script);
        startInfo.ArgumentList.Add(catalog.SourceRoot);
        startInfo.ArgumentList.Add(catalog.RepositoryRoot);
        startInfo.Environment["PYTHONPATH"] = Path.Combine(catalog.SourceRoot, "canonical-reference", "src");
        startInfo.Environment["PYTHONDONTWRITEBYTECODE"] = "1";
        startInfo.Environment["PYTHONNOUSERSITE"] = "1";
        startInfo.Environment["OPENBLAS_NUM_THREADS"] = "1";
        startInfo.Environment["OPENBLAS_CORETYPE"] = "Haswell";
        startInfo.Environment["OPENBLAS_L2_SIZE"] = "2048";
        startInfo.Environment["NPY_DISABLE_CPU_FEATURES"] = "X86_V4";
        return startInfo;
    }

    private List<CalibratedInventoryEntry> FetchCalibratedInventory()
    {
        using JsonDocument response = RunCanonicalJsonScript(CanonicalJudgeScripts.Inventory, new { });
        List<CalibratedInventoryEntry> entries = [];
        foreach (JsonElement item in response.RootElement.EnumerateArray())
        {
            entries.Add(
                new CalibratedInventoryEntry(
                    item.GetProperty("case_id").GetString()!,
                    item.GetProperty("roster_id").GetString()!,
                    item.GetProperty("numeric_mode").GetString()!,
                    item.GetProperty("phase_id").GetString()!,
                    item.GetProperty("family").GetString()!,
                    item.GetProperty("role").GetString()!,
                    item.GetProperty("comparison_id").GetString()!,
                    item.GetProperty("control_screen_met").GetBoolean()
                )
            );
        }

        return entries;
    }

    private JsonDocument RunCanonicalJsonScript(string script, object inputPayload)
    {
        return RunCanonicalJsonScriptAsync(script, inputPayload).GetAwaiter().GetResult();
    }

    private async Task<JsonDocument> RunCanonicalJsonScriptAsync(string script, object inputPayload)
    {
        ProcessStartInfo startInfo = CreatePythonStartInfo(script);
        byte[] outputBytes = await CanonicalJudgeProcess
            .ExecuteAsync(
                startInfo,
                JsonSerializer.SerializeToUtf8Bytes(inputPayload),
                JudgeTimeoutMilliseconds,
                MaximumOutputByteCount
            )
            .ConfigureAwait(false);
        return JsonDocument.Parse(outputBytes);
    }

    private static void VerifyGraphPhaseIdentity(
        JsonElement phaseElement,
        string expectedDirection,
        string expectedManifestSha256,
        byte[] observedPack
    )
    {
        string expectedObservedSha256 = Convert.ToHexStringLower(SHA256.HashData(observedPack));
        if (
            !string.Equals(phaseElement.GetProperty("phase").GetString(), expectedDirection, StringComparison.Ordinal)
            || !string.Equals(
                phaseElement.GetProperty("manifest_sha256").GetString(),
                expectedManifestSha256,
                StringComparison.Ordinal
            )
            || !string.Equals(
                phaseElement.GetProperty("observed_sha256").GetString(),
                expectedObservedSha256,
                StringComparison.Ordinal
            )
        )
        {
            throw new InvalidDataException($"Canonical graph judge identity mismatch for {expectedDirection}.");
        }
    }

    private static List<CanonicalRoleVerdict> ParseRoles(JsonElement container, string identifierProperty)
    {
        List<CanonicalRoleVerdict> roles = [];
        foreach (JsonElement entry in container.GetProperty("roles").EnumerateArray())
        {
            string identifier = entry.GetProperty(identifierProperty).GetString()!;
            JsonElement result = entry.GetProperty("result");
            if (result.TryGetProperty("status", out JsonElement statusElement))
            {
                bool isNoEvidence = string.Equals(statusElement.GetString(), "no_evidence", StringComparison.Ordinal);
                string? reasonId = result.TryGetProperty("reason_id", out JsonElement reasonElement)
                    ? reasonElement.GetString()
                    : null;
                roles.Add(new CanonicalRoleVerdict(identifier, false, isNoEvidence, reasonId, [], entry.GetRawText()));
                continue;
            }

            bool passed = result.GetProperty("passed").GetBoolean();
            List<string> failureReasons = [];
            if (result.TryGetProperty("failure_reason_ids", out JsonElement reasonsElement))
            {
                foreach (JsonElement reason in reasonsElement.EnumerateArray())
                {
                    failureReasons.Add(reason.GetString()!);
                }
            }

            roles.Add(new CanonicalRoleVerdict(identifier, passed, false, null, failureReasons, entry.GetRawText()));
        }

        return roles;
    }

    private static object ManifestReference(StoredAnswerCase scenario)
    {
        return new
        {
            path = scenario.ManifestRelativePath,
            byte_count = scenario.ManifestByteCount.ToString(CultureInfo.InvariantCulture),
            sha256 = scenario.ManifestSha256,
        };
    }

    private static object BytePacket(byte[] bytes)
    {
        return new
        {
            payload_hex = Convert.ToHexStringLower(bytes),
            byte_count = bytes.LongLength.ToString(CultureInfo.InvariantCulture),
            sha256 = Convert.ToHexStringLower(SHA256.HashData(bytes)),
        };
    }
}

/// <summary>
/// Timed, streaming, deadlock-free process runner for the canonical Python judge. Creates the timeout
/// before starting I/O, runs stdin write and bounded UTF-8 stdout/stderr drains concurrently under one
/// cancellation-triggered tree kill, and includes captured stderr in every failure.
/// </summary>
internal static class CanonicalJudgeProcess
{
    private const int MaximumErrorByteCount = 65_536;
    private const int StderrDrainGraceMilliseconds = 2_000;

    internal static async Task<byte[]> ExecuteAsync(
        ProcessStartInfo startInfo,
        byte[] inputUtf8Bytes,
        int timeoutMilliseconds,
        int maximumOutputByteCount
    )
    {
        using CancellationTokenSource timeout = new(timeoutMilliseconds);
        using CancellationTokenSource work = CancellationTokenSource.CreateLinkedTokenSource(timeout.Token);
        using Process process = Process.Start(startInfo)
            ?? throw new InvalidOperationException("Failed to start canonical Python judge process.");
        using CancellationTokenRegistration killOnCancel = work.Token.Register(() => TryKillProcessTree(process));

        Task<byte[]> stdoutTask = ReadBoundedStdoutAsync(
            process.StandardOutput.BaseStream,
            maximumOutputByteCount,
            work
        );
        Task<string> stderrTask = ReadStderrBestEffortAsync(process.StandardError.BaseStream);
        Task stdinTask = WriteInputAsync(process.StandardInput.BaseStream, inputUtf8Bytes, work.Token);
        Task exitTask = process.WaitForExitAsync(work.Token);

        try
        {
            await Task.WhenAll(stdinTask, stdoutTask, stderrTask, exitTask).ConfigureAwait(false);
        }
        catch (Exception error)
        {
            bool timedOut = timeout.IsCancellationRequested;
            work.Cancel();
            string stderr = await CollectStderrAsync(stderrTask).ConfigureAwait(false);
            if (timedOut)
            {
                throw new TimeoutException(FormatFailure("Canonical Python judge exceeded its timeout.", stderr));
            }

            if (stdoutTask.IsFaulted && stdoutTask.Exception?.InnerException is InvalidDataException boundError)
            {
                throw new InvalidDataException(FormatFailure(boundError.Message, stderr), boundError);
            }

            throw new InvalidOperationException(
                FormatFailure($"Canonical judge failed ({error.GetType().Name}: {error.Message}).", stderr),
                error
            );
        }

        string standardError = await stderrTask.ConfigureAwait(false);
        if (process.ExitCode != 0 || standardError.Length != 0)
        {
            throw new InvalidOperationException(
                FormatFailure($"Canonical judge refused candidate (exit {process.ExitCode}).", standardError)
            );
        }

        return await stdoutTask.ConfigureAwait(false);
    }

    private static async Task WriteInputAsync(Stream stdin, byte[] inputUtf8Bytes, CancellationToken token)
    {
        try
        {
            await stdin.WriteAsync(inputUtf8Bytes, token).ConfigureAwait(false);
            await stdin.FlushAsync(token).ConfigureAwait(false);
        }
        finally
        {
            stdin.Close();
        }
    }

    private static async Task<byte[]> ReadBoundedStdoutAsync(
        Stream stdout,
        int maximumOutputByteCount,
        CancellationTokenSource work
    )
    {
        using MemoryStream buffer = new();
        byte[] chunk = new byte[8192];
        int totalBytes = 0;
        while (true)
        {
            int read = await stdout.ReadAsync(chunk, work.Token).ConfigureAwait(false);
            if (read == 0)
            {
                return buffer.ToArray();
            }

            totalBytes += read;
            if (totalBytes > maximumOutputByteCount)
            {
                work.Cancel();
                throw new InvalidDataException(
                    $"Canonical judge output exceeded diagnostic byte bound ({maximumOutputByteCount} bytes)."
                );
            }

            buffer.Write(chunk, 0, read);
        }
    }

    private static async Task<string> ReadStderrBestEffortAsync(Stream stderr)
    {
        using MemoryStream buffer = new();
        byte[] chunk = new byte[4096];
        bool truncated = false;
        while (true)
        {
            int read;
            try
            {
                read = await stderr.ReadAsync(chunk).ConfigureAwait(false);
            }
            catch (IOException)
            {
                break;
            }

            if (read == 0)
            {
                break;
            }

            int remaining = MaximumErrorByteCount - (int)buffer.Length;
            if (remaining > 0)
            {
                buffer.Write(chunk, 0, Math.Min(read, remaining));
            }
            if (read > remaining)
            {
                truncated = true;
            }
        }

        string text = Encoding.UTF8.GetString(buffer.GetBuffer(), 0, (int)buffer.Length);
        return truncated ? text + "\n[stderr truncated]" : text;
    }

    private static async Task<string> CollectStderrAsync(Task<string> stderrTask)
    {
        try
        {
            return await stderrTask
                .WaitAsync(TimeSpan.FromMilliseconds(StderrDrainGraceMilliseconds))
                .ConfigureAwait(false);
        }
        catch (TimeoutException)
        {
            return string.Empty;
        }
    }

    private static void TryKillProcessTree(Process process)
    {
        try
        {
            if (!process.HasExited)
            {
                process.Kill(entireProcessTree: true);
            }
        }
        catch (InvalidOperationException) { }
        catch (System.ComponentModel.Win32Exception) { }
    }

    private static string FormatFailure(string summary, string stderr)
    {
        return string.IsNullOrEmpty(stderr) ? summary : summary + " stderr: " + stderr;
    }
}
