using System;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;

namespace Kamerton.Contracts.V1.OptimizerArtifacts;

/// <summary>Value identity for one immutable parameter generation.</summary>
internal sealed record class OptimizerParameterGenerationId
{
    private const int Sha256CharacterCount = 64;

    private OptimizerParameterGenerationId(string value)
    {
        Value = value;
    }

    internal string Value { get; }

    internal static OptimizerParameterGenerationId Parse(string value)
    {
        ArgumentNullException.ThrowIfNull(value);
        if (value.Length != Sha256CharacterCount)
        {
            throw new OptimizerException(
                "Parameter generation identity must contain 64 lowercase hexadecimal characters."
            );
        }

        if (!HexDigestFormat.IsLowerHex(value))
        {
            throw new OptimizerException(
                "Parameter generation identity must contain only lowercase hexadecimal characters."
            );
        }

        return new OptimizerParameterGenerationId(value);
    }

    public override string ToString()
    {
        return Value;
    }
}

/// <summary>Provider-observed name and shape without optimizer policy metadata.</summary>
internal sealed record OptimizerRegistryEntryDescriptor
{
    internal OptimizerRegistryEntryDescriptor(ParameterName name, TensorShape shape)
    {
        Name = name ?? throw new ArgumentNullException(nameof(name));
        Shape = shape ?? throw new ArgumentNullException(nameof(shape));
    }

    internal ParameterName Name { get; }

    internal TensorShape Shape { get; }
}
