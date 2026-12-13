using System.Text.RegularExpressions;

namespace Kamerton.Contracts.V1;

/// <summary>Backend-free artifact wire spelling shared by request and persisted-report admission.</summary>
internal static partial class ArtifactIdentitySyntax
{
    [GeneratedRegex(
        @"\Akamerton:[a-z][a-z0-9_]*:(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\z",
        RegexOptions.CultureInvariant | RegexOptions.NonBacktracking
    )]
    private static partial Regex ContractIdPattern();

    [GeneratedRegex(
        @"\A[a-z0-9][a-z0-9.+-]*/[a-z0-9][a-z0-9.+-]*\z",
        RegexOptions.CultureInvariant | RegexOptions.NonBacktracking
    )]
    private static partial Regex MediaTypePattern();

    internal static bool IsName(string? value)
    {
        bool valid = !string.IsNullOrEmpty(value) && value[0] is >= 'a' and <= 'z';
        for (int index = 1; valid && index < value!.Length; index++)
        {
            valid = value[index] is >= 'a' and <= 'z' or >= '0' and <= '9' or '_';
        }
        return valid;
    }

    internal static bool IsContractId(string? value)
    {
        return value is not null && ContractIdPattern().IsMatch(value);
    }

    internal static bool IsMediaType(string? value)
    {
        return value is not null && MediaTypePattern().IsMatch(value);
    }
}
