using System;

namespace Kamerton.Educational.DataType;

/// <summary>Refuses an invalid tensor storage type, descriptor binding, or typed read.</summary>
public sealed class DataTypeException : Exception
{
    internal DataTypeException(string message, Exception? innerException = null)
        : base(message, innerException) { }
}
