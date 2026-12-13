using System;

namespace Kamerton.Contracts.Semantics;

/// <summary>Immutable authenticated identity of one ordered input/target batch.</summary>
public sealed record class BatchIdentity
{
    // PROTOCOL-001 contract: batch identities are bounded ASCII tokens. Changing this value
    // changes the admitted protocol identity grammar rather than an implementation limit.
    private const int MaximumCharacterCount = 128;

    private BatchIdentity(string value)
    {
        Value = value;
    }

    /// <summary>Gets the canonical ASCII batch identity.</summary>
    public string Value { get; }

    /// <summary>Parses one bounded ASCII batch identity without aliases or normalization.</summary>
    public static BatchIdentity Parse(string value)
    {
        ArgumentNullException.ThrowIfNull(value);
        if (value.Length is 0 or > MaximumCharacterCount || !IsAlphanumeric(value[0]))
        {
            throw InvalidIdentity(nameof(value));
        }

        for (int index = 1; index < value.Length; index++)
        {
            char character = value[index];
            if (
                character
                is not (>= 'A' and <= 'Z')
                    and not (>= 'a' and <= 'z')
                    and not (>= '0' and <= '9')
                    and not ('.' or '_' or ':' or '-')
            )
            {
                throw InvalidIdentity(nameof(value));
            }
        }

        return new BatchIdentity(value);
    }

    /// <inheritdoc />
    public override string ToString()
    {
        return Value;
    }

    private static ArgumentException InvalidIdentity(string parameterName)
    {
        return new ArgumentException("Batch identity must be a nonempty bounded ASCII identifier.", parameterName);
    }

    private static bool IsAlphanumeric(char value)
    {
        return value is >= 'A' and <= 'Z' or >= 'a' and <= 'z' or >= '0' and <= '9';
    }
}
