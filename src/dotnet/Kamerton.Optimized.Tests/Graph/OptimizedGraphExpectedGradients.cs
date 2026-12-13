namespace Kamerton.Optimized.Tests.Graph;

/// <summary>
/// The independent known-answer parameter gradients, as exact binary32 bits, for each loss and output head.
/// </summary>
internal static class OptimizedGraphExpectedGradients
{
    internal static OptimizedGraphExpectedGradient[] MseBiasFreeGradients()
    {
        return
        [
            ExpectedGradient("input_projection.weight", 0x3DD47846U, 0xBE47BFD6U, 0xBD94C81EU, 0x3E0EDBEAU),
            ExpectedGradient("blocks.00000000.normalization_scale", 0x3D00CABFU, 0x3C8E0E66U),
            ExpectedGradient(
                "blocks.00000000.up_projection.weight",
                0x3ABFCC8FU,
                0xBA6B33FEU,
                0xBC750067U,
                0x3C427694U
            ),
            ExpectedGradient(
                "blocks.00000000.gate_projection.weight",
                0xB94B1700U,
                0x3B1F8E48U,
                0xBCFE3FD0U,
                0x3CA4C4A6U
            ),
            ExpectedGradient(
                "blocks.00000000.down_projection.weight",
                0x3B5F09CAU,
                0xBCEE495EU,
                0xBB278A87U,
                0x3C9E41ACU
            ),
            ExpectedGradient("blocks.00000001.normalization_scale", 0x3CD42E2EU, 0x3BB82ED2U),
            ExpectedGradient(
                "blocks.00000001.up_projection.weight",
                0xBBD6B878U,
                0xBB9F1AD8U,
                0x3CA3198EU,
                0xBCD1FDFAU
            ),
            ExpectedGradient(
                "blocks.00000001.gate_projection.weight",
                0x3CD66E47U,
                0xBC541AD4U,
                0x3B44EA94U,
                0x3BDB3466U
            ),
            ExpectedGradient(
                "blocks.00000001.down_projection.weight",
                0xBB8CE810U,
                0x3BCB3D72U,
                0x3AA6AE20U,
                0xBBA14BACU
            ),
            ExpectedGradient("final_normalization.normalization_scale", 0x3EC24A4EU, 0x3E82CDF2U),
            ExpectedGradient("output_projection.weight", 0x3EF508F4U, 0xBE8E3F8CU, 0xBEA2CF90U, 0x3E49A873U),
        ];
    }

    internal static OptimizedGraphExpectedGradient[] MseBiasedGradients()
    {
        return
        [
            ExpectedGradient("input_projection.weight", 0x3DC41494U, 0xBE2CBD75U, 0xBDB6342EU, 0x3E1C362EU),
            ExpectedGradient("blocks.00000000.normalization_scale", 0x3C0E4406U, 0x3B0743F4U),
            ExpectedGradient(
                "blocks.00000000.up_projection.weight",
                0x3A88C520U,
                0xBA277176U,
                0x3C0BE3BEU,
                0xBADA0CF8U
            ),
            ExpectedGradient(
                "blocks.00000000.gate_projection.weight",
                0x39BE7EE0U,
                0x3AC27D70U,
                0xBC60923AU,
                0x3C17A317U
            ),
            ExpectedGradient(
                "blocks.00000000.down_projection.weight",
                0x3B1D0B53U,
                0xBBBB46E8U,
                0xBAE82DF3U,
                0xBC40FA2CU
            ),
            ExpectedGradient("blocks.00000001.normalization_scale", 0x3D2538F5U, 0x3C5B66F0U),
            ExpectedGradient(
                "blocks.00000001.up_projection.weight",
                0xBCC58664U,
                0x3C1FDB9DU,
                0x3C25C15EU,
                0xBC5FF536U
            ),
            ExpectedGradient(
                "blocks.00000001.gate_projection.weight",
                0x3D389EB3U,
                0xBCD02689U,
                0x3C7E2E8BU,
                0xBB93CF26U
            ),
            ExpectedGradient(
                "blocks.00000001.down_projection.weight",
                0xBC930E5EU,
                0x3B5DC0F1U,
                0x3CC16644U,
                0xBAE3AB64U
            ),
            ExpectedGradient("final_normalization.normalization_scale", 0x3EC94781U, 0x3E7A0C06U),
            ExpectedGradient("output_projection.weight", 0x3EFBEA33U, 0xBE8A5131U, 0xBEABFBE5U, 0x3E3F2CD5U),
            ExpectedGradient("output_projection.bias", 0x3E76BC44U, 0xBE126531U),
        ];
    }

    internal static OptimizedGraphExpectedGradient[] CrossEntropyBiasFreeGradients()
    {
        return
        [
            ExpectedGradient("input_projection.weight", 0x3E2FCC28U, 0xBEAC61F7U, 0xBE5C4EB9U, 0x3EC84ED4U),
            ExpectedGradient("blocks.00000000.normalization_scale", 0x3D56A878U, 0x3D31F8DEU),
            ExpectedGradient(
                "blocks.00000000.up_projection.weight",
                0x3B236222U,
                0xBAD1E2B4U,
                0xBCBE25D4U,
                0x3CABEBC4U
            ),
            ExpectedGradient(
                "blocks.00000000.gate_projection.weight",
                0xBD0E4081U,
                0x3CAFBEE5U,
                0xBD82ECAFU,
                0x3D2A753BU
            ),
            ExpectedGradient(
                "blocks.00000000.down_projection.weight",
                0x3BDCD526U,
                0xBD957AC4U,
                0xBBC0847EU,
                0x3CBC0640U
            ),
            ExpectedGradient("blocks.00000001.normalization_scale", 0x3D76D03AU, 0x3C94CDBEU),
            ExpectedGradient(
                "blocks.00000001.up_projection.weight",
                0xBCAB16CAU,
                0xBBC1CF0CU,
                0x3D2ADBA4U,
                0xBD5BB096U
            ),
            ExpectedGradient(
                "blocks.00000001.gate_projection.weight",
                0x3D8688C4U,
                0xBD097E5CU,
                0x3B9BB544U,
                0x3C73EE9AU
            ),
            ExpectedGradient(
                "blocks.00000001.down_projection.weight",
                0x3C0F1500U,
                0x3C5AA5A2U,
                0x3CBE6D50U,
                0xBC21740EU
            ),
            ExpectedGradient("final_normalization.normalization_scale", 0x3F395626U, 0x3F108D5CU),
            ExpectedGradient("output_projection.weight", 0x3F4CD87BU, 0xBEF5BD1EU, 0xBF4CD87CU, 0x3EF5BD1EU),
        ];
    }

    internal static OptimizedGraphExpectedGradient[] CrossEntropyBiasedGradients()
    {
        return
        [
            ExpectedGradient("input_projection.weight", 0x3E2C9A94U, 0xBEA766E2U, 0xBE5E2E4DU, 0x3EC7D11AU),
            ExpectedGradient("blocks.00000000.normalization_scale", 0x3D3D02C4U, 0x3D1D061EU),
            ExpectedGradient(
                "blocks.00000000.up_projection.weight",
                0x3B170655U,
                0xBAC23274U,
                0xBC884584U,
                0x3C8C5209U
            ),
            ExpectedGradient(
                "blocks.00000000.gate_projection.weight",
                0xBD06440CU,
                0x3CA53E38U,
                0xBD703DF4U,
                0x3D1CDCA0U
            ),
            ExpectedGradient(
                "blocks.00000000.down_projection.weight",
                0x3BCFF56CU,
                0xBD83FEB5U,
                0xBBB89375U,
                0x3C74AD14U
            ),
            ExpectedGradient("blocks.00000001.normalization_scale", 0x3D8273FFU, 0x3CA42CE4U),
            ExpectedGradient(
                "blocks.00000001.up_projection.weight",
                0xBCD154F6U,
                0xBAEEBB10U,
                0x3D1D6E03U,
                0xBD4B2F97U
            ),
            ExpectedGradient(
                "blocks.00000001.gate_projection.weight",
                0x3D900844U,
                0xBD16610AU,
                0x3C09FB36U,
                0x3C3B4C1EU
            ),
            ExpectedGradient(
                "blocks.00000001.down_projection.weight",
                0x3B80DAA8U,
                0x3C49408EU,
                0x3CEB14EAU,
                0xBC13093AU
            ),
            ExpectedGradient("final_normalization.normalization_scale", 0x3F38DDD1U, 0x3F0E8B35U),
            ExpectedGradient("output_projection.weight", 0x3F4C537CU, 0xBEF2530FU, 0xBF4C537CU, 0x3EF2530FU),
            ExpectedGradient("output_projection.bias", 0x3D693168U, 0xBD693158U),
        ];
    }

    private static OptimizedGraphExpectedGradient ExpectedGradient(string name, params uint[] bits)
    {
        return new OptimizedGraphExpectedGradient(name, OptimizedGraphKnownAnswerData.Bits(bits));
    }
}
