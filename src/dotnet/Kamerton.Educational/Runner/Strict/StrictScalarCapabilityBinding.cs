using System;
using System.Buffers.Binary;
using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Engine.ScalarSemantics;

namespace Kamerton.Educational.Runner.Strict;

/// <summary>Binds pure strict-scalar evidence to its protocol capability registration.</summary>
internal sealed class StrictScalarCapabilityBinding
{
    private const string RefusalExplanation =
        "The execution environment failed the strict scalar-semantics witness battery.";

    internal StrictScalarCapabilityBinding(StrictScalarSemanticsAssessment assessment)
    {
        Assessment = assessment ?? throw new ArgumentNullException(nameof(assessment));
        PredicateRegistration = CapabilityRegistry.DotNetEducationalStrictScalarSemantics;
        PredicateValue = assessment.IsSupported;
        Refusal = PredicateValue
            ? null
            : new CapabilityRefusal(
                PredicateRegistration.UnsupportedReasonCode,
                RefusalExplanation,
                PredicateRegistration.PredicateId,
                false
            );
        AssessmentIdentity = StrictScalarCapabilityIdentity.Compute(PredicateRegistration, Assessment);
    }

    internal StrictScalarSemanticsAssessment Assessment { get; }

    internal string AssessmentIdentity { get; }

    internal CapabilityPredicateRegistration PredicateRegistration { get; }

    internal bool PredicateValue { get; }

    internal CapabilityRefusal? Refusal { get; }
}

/// <summary>Authenticates capability registration and complete strict-scalar evidence.</summary>
internal static class StrictScalarCapabilityIdentity
{
    private const string SchemaIdentity = "strict_scalar_semantics_assessment_v1";

    internal static string Compute(
        CapabilityPredicateRegistration registration,
        StrictScalarSemanticsAssessment assessment
    )
    {
        ArgumentNullException.ThrowIfNull(registration);
        ArgumentNullException.ThrowIfNull(assessment);
        using IncrementalHash digest = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        AppendText(digest, SchemaIdentity);
        AppendText(digest, registration.Kind);
        AppendText(digest, registration.PredicateId);
        AppendText(digest, registration.EvaluationClassification);
        AppendText(digest, registration.ProviderRouteId);
        AppendText(digest, registration.UnsupportedReasonCode);
        AppendText(digest, assessment.BatteryRevision);
        AppendText(digest, assessment.ExecutedRuntimeIdentity);
        AppendText(digest, assessment.FixtureIdentity.SourcePath);
        AppendText(digest, assessment.FixtureIdentity.ByteCount.ToString(CultureInfo.InvariantCulture));
        AppendText(digest, assessment.FixtureIdentity.Sha256);
        AppendText(digest, assessment.FixtureIdentity.SchemaVersion);
        AppendWitnesses(digest, assessment.WitnessResults);
        ReadOnlySpan<byte> predicateBytes = [Convert.ToByte(assessment.IsSupported)];
        digest.AppendData(predicateBytes);
        return Convert.ToHexStringLower(digest.GetHashAndReset());
    }

    private static void AppendWitnesses(IncrementalHash digest, ReadOnlySpan<StrictScalarWitnessResult> results)
    {
        Span<byte> witnessBytes = stackalloc byte[20];
        foreach (StrictScalarWitnessResult result in results)
        {
            BinaryPrimitives.WriteInt32BigEndian(witnessBytes, (int)result.WitnessId);
            BinaryPrimitives.WriteUInt64BigEndian(witnessBytes[4..], result.ExpectedBits);
            BinaryPrimitives.WriteUInt64BigEndian(witnessBytes[12..], result.ObservedBits);
            digest.AppendData(witnessBytes);
        }
    }

    private static void AppendText(IncrementalHash digest, string value)
    {
        int byteCount = Encoding.UTF8.GetByteCount(value);
        Span<byte> lengthBytes = stackalloc byte[4];
        BinaryPrimitives.WriteInt32BigEndian(lengthBytes, byteCount);
        digest.AppendData(lengthBytes);
        digest.AppendData(Encoding.UTF8.GetBytes(value));
    }
}
