using System;

namespace Kamerton.TensorPack;

internal sealed class TensorPackConfigurationException : ArgumentException
{
    internal TensorPackConfigurationException(string message, Exception? innerException = null)
        : base(message, innerException) { }
}
