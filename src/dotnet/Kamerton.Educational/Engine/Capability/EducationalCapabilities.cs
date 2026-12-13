using System;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.Engine.ScalarSemantics;

namespace Kamerton.Educational.Engine.Capability;

/// <summary>Owns capability evaluation for the educational engine mechanism.</summary>
internal static class EducationalCapabilities
{
    internal static EducationalCapabilitySnapshot QueryCapabilities(ValidatedExecutionConfiguration execution)
    {
        ArgumentNullException.ThrowIfNull(execution);
        RequireKnownProfile(execution.Profile);
        EducationalDTypeCapability[] dtypeCapabilities =
        [
            EvaluateDType(ElementDType.BFloat16),
            EvaluateDType(ElementDType.Binary32),
        ];
        return new EducationalCapabilitySnapshot(
            StrictScalarSemantics.EvaluateProduction(),
            dtypeCapabilities,
            runtimeTopologyExposed: false,
            vectorInstructionRoutePresent: false,
            softwareManagedSharedMemoryRoutePresent: false
        );
    }

    private static EducationalDTypeCapability EvaluateDType(ElementDType dtype)
    {
        bool typePresent = ElementDTypeContract.GetStorageElementType(dtype) is not null;
        return new EducationalDTypeCapability(
            dtype,
            typePresent,
            LibraryAccelerated: CapabilityAnswer.NotClaimed,
            NativeMatrixCoreOnThisDevice: CapabilityAnswer.NotClaimed
        );
    }

    private static void RequireKnownProfile(EducationalExecutionProfile profile)
    {
        if (
            profile
            is not EducationalExecutionProfile.Fp32Diagnostic
                and not EducationalExecutionProfile.Bfloat16Conformance
        )
        {
            throw new ArgumentOutOfRangeException(
                nameof(profile),
                "Execution profile is outside the educational engine capability domain."
            );
        }
    }
}
