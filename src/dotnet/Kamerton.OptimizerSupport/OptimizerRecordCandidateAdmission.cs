using System.Collections.Generic;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.TensorPack;

namespace Kamerton.OptimizerSupport;

/// <summary>
/// Record schema plus the engine's storage policy context, payload, cohort count and state construction.
/// </summary>
internal interface IOptimizerRecordCandidateFactory<TDescriptor, TPayload, TState> : IOptimizerRecordSchema
    where TDescriptor : IParameterShape
{
    IReadOnlyList<TDescriptor> ParameterPlan { get; }
    OptimizerVariant Variant { get; }
    TPayload CreatePayload(OptimizerParameterMomentState[] entries);
    ulong CreateCohortCount();
    TState CreateState(
        TPayload payload,
        UpdateCohortAgeState ages,
        OptimizerParameterGenerationId parameterGenerationId
    );
}

/// <summary>Orders record authentication and capture; engines retain payload construction and policy.</summary>
internal static class OptimizerRecordCandidateAdmission
{
    internal static TState FromDecodedRecords<TDescriptor, TStoragePolicy, TPayload, TState, TFactory>(
        TFactory factory,
        OptimizerParameterGenerationId parameterGenerationId,
        IReadOnlyList<OptimizerStateDecodedRecord> records
    )
        where TDescriptor : IParameterShape
        where TStoragePolicy : struct, IOptimizerMomentStoragePolicy<TDescriptor>
        where TFactory : struct, IOptimizerRecordCandidateFactory<TDescriptor, TPayload, TState>
    {
        Dictionary<string, OptimizerStateDecodedRecord> byName = OptimizerRecordAdmission.AuthenticateDecodedInventory(
            factory,
            records
        );
        OptimizerParameterMomentState[] entries = OptimizerRecordAdmission.CreateDecodedParameterEntries<
            TDescriptor,
            TStoragePolicy
        >(factory.ParameterPlan, factory.Variant, byName);
        TPayload payload = factory.CreatePayload(entries);
        ulong cohortCount = factory.CreateCohortCount();
        UpdateCohortAgeState ages = OptimizerRecordAdmission.ReadCohortAges(cohortCount, byName);
        return factory.CreateState(payload, ages, parameterGenerationId);
    }

    internal static TState FromRecords<TDescriptor, TStoragePolicy, TPayload, TState, TFactory>(
        TFactory factory,
        OptimizerParameterGenerationId parameterGenerationId,
        IReadOnlyList<TensorPackRecord> records
    )
        where TDescriptor : IParameterShape
        where TStoragePolicy : struct, IOptimizerMomentStoragePolicy<TDescriptor>
        where TFactory : struct, IOptimizerRecordCandidateFactory<TDescriptor, TPayload, TState>
    {
        Dictionary<string, TensorPackRecord> byName = OptimizerRecordAdmission.AuthenticateInventory(factory, records);
        OptimizerParameterMomentState[] entries = OptimizerRecordAdmission.CreateParameterEntries<
            TDescriptor,
            TStoragePolicy
        >(factory.ParameterPlan, factory.Variant, byName);
        TPayload payload = factory.CreatePayload(entries);
        ulong cohortCount = factory.CreateCohortCount();
        UpdateCohortAgeState ages = OptimizerRecordAdmission.ReadCohortAges(cohortCount, byName);
        return factory.CreateState(payload, ages, parameterGenerationId);
    }
}
