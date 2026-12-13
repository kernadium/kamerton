using System.IO;
using Kamerton.RunnerSupport;
using Xunit;

namespace Kamerton.Educational.Tests.Runner;

/// <summary>Verifies exact request-stream extent authentication.</summary>
public sealed class RequestReaderTests
{
    /// <summary>Verifies bytes beyond the sampled extent are rejected.</summary>
    [Fact]
    public void ShouldRejectRequestWhenStreamContainsBytesBeyondDeclaredExtent()
    {
        // Given: a two-byte request stream with a declared extent of one byte.
        using MemoryStream stream = new([0x7B, 0x7D]);

        // When: the runner reads exactly the declared request extent.
        void Act()
        {
            RunnerRequestMechanics.ReadDeclaredRequestBytes(stream, 1);
        }

        // Then: the unread trailing byte causes an I/O refusal.
        Assert.Throws<IOException>(Act);
    }
}
