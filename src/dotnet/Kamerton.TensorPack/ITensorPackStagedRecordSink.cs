using System.IO;

namespace Kamerton.TensorPack;

/// <summary>Stages streamed records privately and exposes them only after complete authentication.</summary>
internal interface ITensorPackStagedRecordSink
{
    /// <summary>Opens fresh private storage; the reader writes exactly the payload and closes it.</summary>
    Stream OpenRecord(TensorPackRecordDescriptor descriptor);

    /// <summary>Atomically exposes every staged record, or throws without exposing any record.</summary>
    void Commit();

    /// <summary>Discards every private record; safe after any failure before successful commit.</summary>
    void Abort();
}
