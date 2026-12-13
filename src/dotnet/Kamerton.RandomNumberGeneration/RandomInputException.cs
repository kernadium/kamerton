using System;

namespace Kamerton.RandomNumberGeneration;

internal sealed class RandomInputException : ArgumentException
{
    internal RandomInputException(string message, string parameterName)
        : base(message, parameterName) { }
}
