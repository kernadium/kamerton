namespace Kamerton.Educational.DataType;

/// <summary>
/// Consumer-owned port for the codec that canonically renders and digests record fields.
/// </summary>
internal interface IMaterializationRecordDigestAuthority
{
    string DigestMaterializationRecord(TensorMaterializationRecordFields recordFields);
}
