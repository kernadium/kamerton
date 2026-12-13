using System;
using System.Globalization;
using System.IO;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;

namespace Kamerton.RunnerSupport.Initialization;

/// <summary>Authenticates the exact ordinary request-local seed document, never golden evidence.</summary>
internal static class InitializationDocument
{
    internal static AuthenticatedInitializationInput Parse(byte[] payload, ArtifactReference reference)
    {
        ArgumentNullException.ThrowIfNull(reference);
        try
        {
            int byteCount = int.Parse(reference.ByteCount, NumberStyles.None, CultureInfo.InvariantCulture);
            return AuthenticatedInitializationInput.Parse(payload, byteCount, reference.Sha256);
        }
        catch (Exception error) when (error is ArgumentException or FormatException or OverflowException)
        {
            throw new InvalidDataException("Ordinary initialization input authentication failed.", error);
        }
    }
}
