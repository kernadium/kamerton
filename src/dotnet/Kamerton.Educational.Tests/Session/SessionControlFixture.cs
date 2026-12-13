using System;
using System.IO;
using System.Security.Cryptography;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.Session;
using Kamerton.TestSupport.Runner;

namespace Kamerton.Educational.Tests.Session;

/// <summary>Control-only fixture; it makes no claim about native numerical completion.</summary>
internal sealed class SessionControlFixture(int workLimit = 2, OrdinarySessionCompletionPolicy? completionPolicy = null)
    : IOrdinarySessionOperation
{
    private OrdinarySessionCompletionPolicy activePolicy = completionPolicy
        ?? OrdinarySessionCompletionPolicy.ExactDeclaredWork;

    internal int Completed { get; private set; }
    internal int Publications { get; private set; }
    internal Action<int>? BeforeRun { get; set; }
    public int WorkLimit => workLimit;
    public OrdinarySessionCompletionPolicy CompletionPolicy => activePolicy;

    public void Run(int workCount)
    {
        BeforeRun?.Invoke(workCount);
        Completed += workCount;
    }

    public ArtifactReference Finish()
    {
        Publications++;
        return new(
            "report",
            ProtocolConstants.ContractId,
            "application/json",
            "report.json",
            "2",
            Convert.ToHexStringLower(SHA256.HashData("{}"u8))
        );
    }

    public void Dispose() { }

    internal static OrdinarySessionOpen Open(int workLimit = 2)
    {
        return OrdinarySessionOpen.Read(
            SessionSourceFixture.Canonical(
                new
                {
                    kind = "open",
                    request = new { fixture = "ordinary-request-byte-slice" },
                    sequence = 0,
                    session_id = SessionSourceFixture.Nonce,
                    session_work_limit = workLimit,
                }
            )
        );
    }

    internal static MemoryStream Commands(params object[] commands)
    {
        MemoryStream stream = new();
        foreach (object command in commands)
        {
            OrdinarySessionWire.Write(stream, command);
        }
        stream.Position = 0;
        return stream;
    }

    internal static JsonElement[] Responses(MemoryStream stream)
    {
        return SessionSourceFixture.ReadAllResponseFrames(stream);
    }

    internal static void Serve(Stream input, Stream output, SessionControlFixture operation, string verb = "train")
    {
        if (verb == "forward")
        {
            operation.activePolicy = OrdinarySessionCompletionPolicy.PositivePrefixWithinLimit;
        }
        OrdinarySessionExecution.Serve(
            input,
            output,
            Open(operation.WorkLimit),
            verb,
            operation,
            JsonSerializer.SerializeToElement(new { fixture = "not-source-proof" })
        );
    }
}
