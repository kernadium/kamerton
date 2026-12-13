using System;
using System.Collections.Generic;
using System.Globalization;
using Kamerton.Contracts.V1;

namespace Kamerton.RunnerSupport;

/// <summary>Parses step-role names and groups train inputs without selecting or executing an engine step.</summary>
internal static class TrainStepInputPairs
{
    internal static (int Ordinal, string Role) ParseStepName(string name)
    {
        ArgumentNullException.ThrowIfNull(name);
        if (!name.StartsWith("step_", StringComparison.Ordinal))
        {
            throw new ArgumentException("train step roles require exactly eight digits and input or target.");
        }

        // PROTOCOL-001 fixes eight ASCII ordinal digits and the two exact role suffixes.
        string role =
            name.Length == 19 && name.EndsWith("_input", StringComparison.Ordinal) ? "input"
            : name.Length == 20 && name.EndsWith("_target", StringComparison.Ordinal) ? "target"
            : throw new ArgumentException("train step roles require exactly eight digits and input or target.");
        string ordinalText = name.Substring(5, 8);
        if (
            !int.TryParse(ordinalText, NumberStyles.None, CultureInfo.InvariantCulture, out int ordinal)
            || ordinal.ToString("D8", CultureInfo.InvariantCulture) != ordinalText
        )
        {
            throw new ArgumentException("train ordinals must use eight canonical ASCII digits.");
        }

        return (ordinal, role);
    }

    internal static void Add(
        SortedDictionary<int, Dictionary<string, ArtifactReference>> steps,
        int ordinal,
        string role,
        ArtifactReference input
    )
    {
        if (!steps.TryGetValue(ordinal, out Dictionary<string, ArtifactReference>? pair))
        {
            pair = [with(StringComparer.Ordinal)];
            steps.Add(ordinal, pair);
        }

        if (!pair.TryAdd(role, input))
        {
            throw new ArgumentException("train has a duplicate step role.");
        }
    }
}
