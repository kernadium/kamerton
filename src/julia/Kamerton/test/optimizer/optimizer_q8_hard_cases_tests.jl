using Printf
isdefined(Main, :Test) || using Test
isdefined(Main, :Kamerton) || using Kamerton

function _q8_parse_hex_f32(word::AbstractString)
    return reinterpret(Float32, parse(UInt32, word; base = 16))
end

function _q8_hex_f32(val::Float32)
    return lowercase(@sprintf("%08x", reinterpret(UInt32, val)))
end

function _find_q8_hard_cases_path()
    candidates = (
        normpath(
            joinpath(
                @__DIR__,
                "../../../../dotnet/Kamerton.TestSupport/Optimizer/q8-hard-cases.json",
            ),
        ),
        normpath(
            joinpath(
                @__DIR__,
                "../../../../..",
                "src/dotnet/Kamerton.TestSupport/Optimizer/q8-hard-cases.json",
            ),
        ),
        "src/dotnet/Kamerton.TestSupport/Optimizer/q8-hard-cases.json",
    )
    for path in candidates
        isfile(path) && return path
    end
    error("q8-hard-cases.json not found in any expected location")
end

@testset "Should execute canonical q8 hard cases bit-for-bit on CPU when fixtures run" begin
    # Given: the canonical 24 hard cases from dotnet test support fixture
    fixture_path = _find_q8_hard_cases_path()
    raw = read(fixture_path)
    root = Dict(Kamerton._parse_json(raw).members)
    cases = root["cases"]
    @test length(cases) == 24

    # When: each hard case is evaluated through CPU encode and decode pathways
    for item in cases
        case_entry = Dict(item.members)
        id = String(case_entry["id"])
        op = String(case_entry["operation"])
        kind_str = String(case_entry["kind"])
        kind =
            kind_str == "signed_first_moment" ? :first :
            kind_str == "unsigned_second_moment" ? :second :
            error("unknown moment kind: $kind_str in case $id")
        expected_decoded = [String(w) for w in case_entry["expected_decoded_words"]]

        if op == "encode"
            inputs = [_q8_parse_hex_f32(String(w)) for w in case_entry["input_words"]]
            expected_codes = UInt8[UInt8(Int(x)) for x in case_entry["expected_codes"]]
            expected_scale_word = lowercase(String(case_entry["expected_scale_word"]))

            codes, scale = Kamerton._encode_q8_block(kind, inputs)
            @test codes == expected_codes
            @test _q8_hex_f32(scale) == expected_scale_word

            buf_codes = fill(UInt8(0xaa), length(inputs))
            scale_ip = Kamerton._encode_q8_block!(buf_codes, kind, inputs)
            @test buf_codes == expected_codes
            @test _q8_hex_f32(scale_ip) == expected_scale_word

            decoded = Kamerton._decode_q8_block(kind, codes, scale)
            @test [_q8_hex_f32(v) for v in decoded] == expected_decoded

            buf_dec = fill(NaN32, length(codes))
            Kamerton._decode_q8_block!(buf_dec, kind, codes, scale)
            @test [_q8_hex_f32(v) for v in buf_dec] == expected_decoded
        elseif op == "decode"
            codes = UInt8[UInt8(Int(x)) for x in case_entry["codes"]]
            scale = _q8_parse_hex_f32(String(case_entry["scale_word"]))

            decoded = Kamerton._decode_q8_block(kind, codes, scale)
            @test [_q8_hex_f32(v) for v in decoded] == expected_decoded

            buf_dec = fill(NaN32, length(codes))
            Kamerton._decode_q8_block!(buf_dec, kind, codes, scale)
            @test [_q8_hex_f32(v) for v in buf_dec] == expected_decoded
        else
            error("Unknown operation $op in case $id")
        end
    end

    # Then: all 24 cases produce exact canonical bit-for-bit scale and decoded patterns
end
