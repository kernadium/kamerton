using System;
using System.IO;
using Kamerton.Contracts.Semantics;

namespace Kamerton.SnapshotArtifacts.EngineState;

/// <summary>Authenticated identity of one canonical engine-parameter checkpoint.</summary>
internal sealed record EngineStateArtifact(ulong ByteCount, string Sha256, ParameterGenerationId ParameterGenerationId);

/// <summary>Engine-state refusal after a well-formed artifact fails semantic authentication.</summary>
internal sealed class EngineStateException : IOException
{
    internal EngineStateException(string message)
        : base(message) { }

    internal EngineStateException(string message, Exception innerException)
        : base(message, innerException) { }
}
