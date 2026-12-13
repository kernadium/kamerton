using System.Globalization;

namespace Kamerton.Contracts.V1.Diagnostics;

/// <summary>Immutable canonical coordinate for one registered diagnostic subject.</summary>
internal sealed record DiagnosticSubjectId
{
    internal DiagnosticSubjectId(DiagnosticLevel level, int primaryOrdinal, int? memberOrdinal)
    {
        if (
            primaryOrdinal < 0
            || (level == DiagnosticLevel.PerLayer && memberOrdinal is not null)
            || (level != DiagnosticLevel.PerLayer && memberOrdinal is null or < 0)
        )
        {
            throw new DiagnosticException("Diagnostic subject coordinates do not match their registered level.");
        }

        Level = level;
        PrimaryOrdinal = primaryOrdinal;
        MemberOrdinal = memberOrdinal;
        CanonicalIdentity = string.Concat(
            level switch
            {
                DiagnosticLevel.PerNeuron => "per_neuron:",
                DiagnosticLevel.PerWeightBlock => "per_weight_block:",
                DiagnosticLevel.PerLayer => "per_layer:",
                _ => throw new DiagnosticException("Diagnostic level is outside the closed registry."),
            },
            primaryOrdinal.ToString(CultureInfo.InvariantCulture),
            memberOrdinal is null ? string.Empty : ":" + memberOrdinal.Value.ToString(CultureInfo.InvariantCulture)
        );
    }

    internal string CanonicalIdentity { get; }

    internal DiagnosticLevel Level { get; }

    internal int? MemberOrdinal { get; }

    internal int PrimaryOrdinal { get; }
}
