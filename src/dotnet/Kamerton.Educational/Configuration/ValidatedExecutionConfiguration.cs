namespace Kamerton.Educational.Configuration;

/// <summary>
/// Engine-internal execution identity. Construction is restricted to the protocol mapper so
/// computational code cannot receive an unvalidated wire DTO or an impossible field combination.
/// </summary>
internal sealed record ValidatedExecutionConfiguration(EducationalExecutionProfile Profile);

/// <summary>Closed execution profiles implemented by the educational engine.</summary>
internal enum EducationalExecutionProfile
{
    Fp32Diagnostic,
    Bfloat16Conformance,
}
