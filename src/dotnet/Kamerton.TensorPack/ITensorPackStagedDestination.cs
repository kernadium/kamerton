using System.IO;

namespace Kamerton.TensorPack;

/// <summary>Owns private staging, independent reopening, and create-once publication.</summary>
internal interface ITensorPackStagedDestination
{
    /// <summary>Opens a new private destination that is not externally visible.</summary>
    Stream OpenStagingDestination();

    /// <summary>Reopens the complete staged bytes from their beginning for verification.</summary>
    Stream OpenStagedSource();

    /// <summary>Publishes the verified stage exactly once or throws without publishing.</summary>
    void PublishCreateOnce(TensorPackWriteResult result);

    /// <summary>Removes an unpublished stage; this operation is safe after any prepublication failure.</summary>
    void AbortStaging();
}
