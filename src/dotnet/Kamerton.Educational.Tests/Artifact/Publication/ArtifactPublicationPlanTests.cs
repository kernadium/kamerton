using System;
using System.IO;
using Kamerton.Contracts.V1;
using Kamerton.RunnerSupport;
using Xunit;
using static Kamerton.Educational.Tests.Artifact.Publication.ArtifactPublicationTestContext;

namespace Kamerton.Educational.Tests.Artifact.Publication;

/// <summary>Verifies immutable publication-plan containment and uniqueness.</summary>
public sealed class ArtifactPublicationPlanTests
{
    /// <summary>Verifies direct construction cannot bypass output-root containment.</summary>
    [Fact]
    public void ShouldRejectPlanWhenOutputDestinationEscapesDirectory()
    {
        // Given: An output target whose destination escapes the publication directory.
        string directory = CreateTestDirectory();
        try
        {
            OutputDeclaration declaration = CreateDeclaration("first");
            ArtifactPublicationTarget[] targets = [new(declaration, Path.Combine(directory, "..", "outside.bin"))];

            // When: A publication plan is constructed from the escaping target.
            void Act()
            {
                _ = new ArtifactPublicationPlan(directory, Path.Combine(directory, "report.json"), targets);
            }

            // Then: Plan construction rejects the out-of-root destination.
            Assert.Throws<ArgumentException>(Act);
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    /// <summary>Verifies two declarations cannot alias one native destination.</summary>
    [Fact]
    public void ShouldRejectPlanWhenOutputDestinationsCollide()
    {
        // Given: Two output declarations targeting the same native destination.
        string directory = CreateTestDirectory();
        try
        {
            string collision = Path.Combine(directory, "collision.bin");
            ArtifactPublicationTarget[] targets =
            [
                new(CreateDeclaration("first"), collision),
                new(CreateDeclaration("second"), collision),
            ];

            // When: A publication plan is constructed from the colliding targets.
            void Act()
            {
                _ = new ArtifactPublicationPlan(directory, Path.Combine(directory, "report.json"), targets);
            }

            // Then: Plan construction rejects the destination collision.
            Assert.Throws<ArgumentException>(Act);
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    private static OutputDeclaration CreateDeclaration(string name)
    {
        return new OutputDeclaration(
            name,
            $"kamerton:test_{name}:1.0",
            "application/octet-stream",
            $"outputs/{name}.bin"
        );
    }
}
