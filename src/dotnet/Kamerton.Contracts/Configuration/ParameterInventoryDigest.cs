using System;
using System.Globalization;
using System.Linq;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;

namespace Kamerton.Contracts.Configuration;

/// <summary>Canonical SHA-256 digest over the closed GRAPH-001 parameter descriptor inventory.</summary>
internal static class ParameterInventoryDigest
{
    internal static string ComputeSha256(ModelConfiguration model)
    {
        ArgumentNullException.ThrowIfNull(model);
        object[] descriptors =
        [
            .. ParameterShapePlan
                .Create(model)
                .Select(descriptor => new
                {
                    name = descriptor.Name.CanonicalName,
                    shape = descriptor
                        .Shape.Dimensions.ToArray()
                        .Select(value => value.ToString(CultureInfo.InvariantCulture))
                        .ToArray(),
                    kind = JsonNamingPolicy.SnakeCaseLower.ConvertName(descriptor.Kind.ToString()),
                    graph_role = JsonNamingPolicy.SnakeCaseLower.ConvertName(descriptor.GraphRole.ToString()),
                    block_ordinal = descriptor.BlockOrdinal?.ToString(CultureInfo.InvariantCulture),
                }),
        ];
        return ProtocolJson.CanonicalSha256(JsonSerializer.SerializeToUtf8Bytes(descriptors));
    }
}
