using System;

namespace Kamerton.Contracts.V1.OptimizerArtifacts;

/// <summary>Raised when optimizer metadata, state, or arithmetic violates its contract.</summary>
public sealed class OptimizerException : Exception
{
    internal OptimizerException(string message, Exception? innerException = null)
        : base(message, innerException) { }
}
