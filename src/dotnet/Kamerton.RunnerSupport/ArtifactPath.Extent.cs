using System;
using System.IO;
using Kamerton.Contracts.V1;

namespace Kamerton.RunnerSupport;

internal static partial class ArtifactPath
{
    /// <summary>
    /// Returns an owned stream admitted by the same input path/identity policy; the caller authenticates its retained
    /// bytes.
    /// </summary>
    internal static FileStream OpenRetainedInput(string requestPath, ArtifactReference input)
    {
        string directory = Path.GetDirectoryName(Path.GetFullPath(requestPath))
            ?? throw new IOException("Request path has no parent directory.");
        return OpenInput(directory, input);
    }

    /// <summary>Checks declared and observed extent without proving file type or authenticating payload.</summary>
    internal static ulong ValidateInputExtent(string requestPath, ArtifactReference input, ulong maximumBytes)
    {
        ulong count = ParseByteCount(input.ByteCount, input.Name);
        if (count == 0 || count > maximumBytes)
        {
            throw new ArgumentException($"Input {input.Name} exceeds its implementation resource budget.");
        }
        using FileStream stream = OpenRetainedInput(requestPath, input);
        try
        {
            return (ulong)stream.Length == count
                ? count
                : throw new IOException($"Input {input.Name} has the wrong byte count.");
        }
        catch (NotSupportedException error)
        {
            throw new IOException($"Input {input.Name} has no supported byte extent.", error);
        }
    }
}
