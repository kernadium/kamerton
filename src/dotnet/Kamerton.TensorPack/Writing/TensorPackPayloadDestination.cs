using System;
using System.IO;

namespace Kamerton.TensorPack.Writing;

internal static class TensorPackPayloadDestination
{
    internal static void Validate(Stream destination)
    {
        ArgumentNullException.ThrowIfNull(destination);
        if (!destination.CanWrite)
        {
            throw new TensorPackConfigurationException("TensorPack staged record destination must be writable.");
        }

        if (destination.CanSeek && (destination.Position != 0 || destination.Length != 0))
        {
            throw new TensorPackConfigurationException(
                "TensorPack staged record destination must be empty and positioned at its beginning."
            );
        }
    }
}
