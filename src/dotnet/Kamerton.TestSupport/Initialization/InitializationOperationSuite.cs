using System.IO;
using System.Threading.Tasks;
using Kamerton.RunnerSupport.Initialization;
using Xunit;

namespace Kamerton.TestSupport.Initialization;

/// <summary>
/// Ordinary seed-input initialization without golden authority or output lookup. Written once; each engine's subclass
/// supplies the request context of its own entrypoints.
/// </summary>
public abstract class InitializationOperationSuite
{
    /// <summary>Creates the engine's initialization request in a fresh folder.</summary>
    /// <param name="training">Whether the request declares the optimizer state outputs.</param>
    /// <param name="hybrid">Whether the request selects the q8 rather than the AdamW32 optimizer.</param>
    internal abstract InitializationOperationContext CreateContext(bool training = true, bool hybrid = false);

    /// <summary>Native, direct-process and isolated-process initialization share actual persisted bytes.</summary>
    [Theory]
    [InlineData(false, false, Label = "graph")]
    [InlineData(true, false, Label = "adamw32")]
    [InlineData(true, true, Label = "hybrid")]
    public async Task ShouldPublishEquivalentOutputsWhenOrdinarySeedInputIsAvailable(bool training, bool hybrid)
    {
        // Given: Independent requests with exactly one bounded ordinary seed input.
        using InitializationOperationContext direct = CreateContext(training, hybrid);
        using InitializationOperationContext process = CreateContext(training, hybrid);
        string processTemporaryDirectory = InitializationPublicationAssertions.PrepareProcessDirectory(
            process.DirectoryPath
        );

        // When: Both supported process entrypoints initialize the same model and seed.
        Assert.Equal(0, direct.Run());
        (int exitCode, string stdout, string stderr) = await process.RunBuiltProcessAsync(processTemporaryDirectory);

        // Then: All declared bytes and reports agree, and the ordinary record names the actual native output.
        InitializationPublicationAssertions.AssertProcessOutcome(
            0,
            exitCode,
            stdout,
            stderr,
            processTemporaryDirectory
        );
        direct.AssertNativeOutputs();
        process.AssertNativeOutputs();
        foreach (string name in InitializationRequestContract.OutputNames(training).ToArray())
        {
            Assert.Equal(File.ReadAllBytes(direct.OutputPath(name)), File.ReadAllBytes(process.OutputPath(name)));
        }

        Assert.Equal(File.ReadAllBytes(direct.ReportPath), File.ReadAllBytes(process.ReportPath));
    }

    /// <summary>Envelope and closed seed-input failures preserve existing process classifications.</summary>
    [Theory]
    [InlineData("unknown-field", 4, Label = "unknown-input-field")]
    [InlineData("seed", 4, Label = "malformed-seed")]
    [InlineData("extent", 4, Label = "trailing-unauthenticated-byte")]
    [InlineData("digest", 4, Label = "input-digest")]
    [InlineData("configuration", 2, Label = "seed-in-model")]
    [InlineData("output-order", 2, Label = "wrong-output-order")]
    public void ShouldPublishNoOutputsWhenInitializationInputIsInvalid(string mutation, int expectedExit)
    {
        // Given: One malformed input, envelope or declaration under otherwise valid configuration.
        using InitializationOperationContext context = CreateContext();
        context.Mutate(mutation);

        // When: Ordinary request admission authenticates its declared input.
        int exit = context.Run();

        // Then: The existing classification is reported and no numerical or lineage output escapes.
        Assert.Equal(expectedExit, exit);
        foreach (string name in InitializationRequestContract.OutputNames(true))
        {
            Assert.False(File.Exists(context.OutputPath(name)));
        }
    }

    /// <summary>Publication remains create-once even when the final descriptor destination conflicts.</summary>
    [Fact]
    public void ShouldPreserveExistingOutputWhenCreateOncePublicationConflicts()
    {
        // Given: A preexisting final descriptor in the last declared output slot.
        using InitializationOperationContext context = CreateContext();
        byte[] existing = [0x12, 0x34];
        File.WriteAllBytes(context.OutputPath("initial_optimizer_state"), existing);

        // When: Initialization attempts its complete publication transaction.
        Assert.Equal(4, context.Run());

        // Then: Neither earlier outputs nor the existing bytes are replaced.
        Assert.Equal(existing, File.ReadAllBytes(context.OutputPath("initial_optimizer_state")));
        Assert.False(File.Exists(context.OutputPath("initial_parameters")));
        Assert.False(File.Exists(context.OutputPath("initialization_record")));
        Assert.False(File.Exists(context.OutputPath("initial_neuron_reset_ledger")));
    }

    /// <summary>A refused create-once publication releases init-owned temporary optimizer storage.</summary>
    /// <param name="hybrid">Whether initialization uses the q8 rather than AdamW32 state.</param>
    [Theory]
    [InlineData(false, Label = "adamw32")]
    [InlineData(true, Label = "hybrid")]
    public async Task ShouldRemovePrivateOptimizerStorageWhenBuiltInitializationPublicationConflicts(bool hybrid)
    {
        // Given: The engine's ordinary-init fixture with its selected optimizer.
        using InitializationOperationContext context = CreateContext(hybrid: hybrid);

        // When: The scenario invokes the engine's ordinary executable with its private temp directory.
        // Then: Shared assertions prove create-once refusal, preserved output bytes and private-storage cleanup.
        await InitializationPublicationAssertions.AssertPublicationConflictAsync(
            context.DirectoryPath,
            context.OutputPath,
            context.RunBuiltProcessAsync
        );
    }
}
