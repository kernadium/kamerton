using System.IO;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.RunnerSupport;
using Xunit;

namespace Kamerton.Educational.Tests.Initialization;

/// <summary>Checks the shared stage port's owned-source type without claiming initialization numerics.</summary>
public sealed class InitializationStagingOwnershipTests
{
    /// <summary>Completing the stage retains its fresh private folder only until the typed lease closes.</summary>
    [Fact]
    public void ShouldReleaseCompletedPrivateStorageWhenOwnedReopenedSourceIsDisposed()
    {
        // Given: A new stage with synthetic sealed members in its own per-run temporary folder.
        using RunnerOptimizerArtifactStageSet stage = new();
        string directory = stage.StagingDirectory;
        foreach (
            OptimizerArtifactMember member in new[]
            {
                OptimizerArtifactMember.Descriptor,
                OptimizerArtifactMember.StateTensorPack,
                OptimizerArtifactMember.NeuronResetGenerationLedger,
            }
        )
        {
            _ = OptimizerArtifactLifecycle.StageBytes(stage, member, [0x12]);
        }

        // When: The port returns an explicitly owned lease and the owner completes its stage.
        using (IOptimizerOwnedBoundedByteSource source = stage.Reopen(OptimizerArtifactMember.StateTensorPack))
        {
            stage.Complete();
            Assert.True(Directory.Exists(directory));
            using Stream reader = source.OpenSource();
            Assert.Equal(0x12, reader.ReadByte());
            Assert.Equal(-1, reader.ReadByte());
        }

        // Then: Reader-before-lease disposal releases the last owner without a nullable cast.
        Assert.False(Directory.Exists(directory));
    }
}
