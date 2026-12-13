using System;

namespace Kamerton.Educational.Engine.Parameter;

/// <summary>Signals invalid input at the complete parameter-registry boundary.</summary>
internal sealed class ParameterRegistryException : ArgumentException
{
    internal ParameterRegistryException(string message, Exception? innerException = null)
        : base(message, innerException) { }
}
