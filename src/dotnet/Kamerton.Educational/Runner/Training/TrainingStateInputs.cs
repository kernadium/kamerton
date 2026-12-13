using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.Runner.Executions;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.Admission;

namespace Kamerton.Educational.Runner.Training;

/// <summary>Joins request identities to the existing descriptor and native initialization/reset admission.</summary>
internal static class TrainingStateInputs
{
    internal static EducationalExecution Resume(
        RunnerInvocation invocation,
        EngineRequest request,
        AdmittedConfiguration configuration,
        ValidatedExecutionConfiguration execution
    )
    {
        Dictionary<string, ArtifactReference> inputs = request.Inputs.ToDictionary(input => input.Name);
        ArtifactReference descriptor = inputs["optimizer_state"];
        byte[] descriptorBytes = ArtifactPath.ReadAuthenticatedMetadata(invocation.RequestPath, descriptor);
        OptimizerStateArtifact decoded = OptimizerStateArtifactCodec.Decode(
            descriptorBytes,
            ulong.Parse(descriptor.ByteCount, CultureInfo.InvariantCulture),
            descriptor.Sha256
        );
        RequirePayload(inputs["optimizer_state_tensorpack"], decoded.StateTensorPack);
        RequirePayload(inputs["neuron_reset_ledger"], decoded.NeuronResetGenerationLedger);
        byte[] initialization = ArtifactPath.ReadAuthenticatedMetadata(
            invocation.RequestPath,
            inputs["initialization_record"]
        );
        ArtifactReference? reset = inputs.GetValueOrDefault("last_reset_event");
        byte[] resetBytes = reset is null ? [] : ArtifactPath.ReadAuthenticatedMetadata(invocation.RequestPath, reset);
        // Each native reader verifies the descriptor-bound exact SHA, CRC and EOF before returning an owner.
        return EducationalExecution.ResumeTraining(
            configuration,
            execution,
            Source(invocation, inputs["parameters"]),
            inputs["parameters"].Sha256,
            new OptimizerMemoryBoundedByteSource(descriptorBytes),
            descriptor.Sha256,
            Source(invocation, inputs["optimizer_state_tensorpack"]),
            Source(invocation, inputs["neuron_reset_ledger"]),
            initialization,
            resetBytes,
            reset?.Sha256
        );
    }

    private static void RequirePayload(ArtifactReference reference, PayloadIdentity expected)
    {
        if (
            reference.ByteCount != expected.ByteCount.ToString(CultureInfo.InvariantCulture)
            || reference.Sha256 != expected.Sha256
        )
        {
            throw new InvalidDataException(
                "Request state member disagrees with its authenticated optimizer descriptor."
            );
        }
    }

    private static TrainingArtifactSource Source(RunnerInvocation invocation, ArtifactReference artifact)
    {
        string directory = Path.GetDirectoryName(Path.GetFullPath(invocation.RequestPath))!;
        return new TrainingArtifactSource(
            Path.GetFullPath(artifact.Path, directory),
            ulong.Parse(artifact.ByteCount, CultureInfo.InvariantCulture)
        );
    }
}

/// <summary>
/// Caller-owned bounded source; native readers authenticate each opening against its declared identity.
/// </summary>
internal sealed class TrainingArtifactSource(string path, ulong byteCount) : IOptimizerBoundedByteSource
{
    public ulong ByteCount { get; } = byteCount;

    public Stream OpenSource()
    {
        return File.OpenRead(path);
    }
}
