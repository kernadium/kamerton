using System;
using System.IO;

namespace Kamerton.TensorPack;

internal sealed class TensorPackFormatException : IOException
{
    internal TensorPackFormatException(string message, Exception? innerException = null)
        : base(message, innerException) { }
}
