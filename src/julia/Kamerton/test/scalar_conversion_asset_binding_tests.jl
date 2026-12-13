@testset "Should disclose semantic conversion routes when their governing asset is read" begin
    # Given: the governing asset at its declared repository-relative path in this checkout.
    repository_root = normpath(joinpath(@__DIR__, "..", "..", "..", ".."))
    asset_bytes =
        read(joinpath(repository_root, Kamerton._SCALAR_CONVERSION_KAT_SOURCE_PATH))

    # When: the generated asset declares each route consumed by scalar conversion.
    document = Dict(Kamerton._parse_json(asset_bytes).members)
    routes = Dict(document["routes"].members)
    # Then: source, destination and rounding remain exact without repository-byte pins.
    for (dtype, name) in ((Kamerton.FP32, "fp32"), (Kamerton.BF16, "bf16"))
        identity = Kamerton._resolved_conversion_route_identity(dtype)
        route = Dict(routes[String(identity.route_identity.route_id)].members)
        @test identity.asset_identity.source_path ==
              Kamerton._SCALAR_CONVERSION_KAT_SOURCE_PATH
        @test route["source_dtype"] == "fp64"
        @test route["destination_dtype"] == name
        @test route["route_id"] == String(identity.route_identity.route_id)
        @test route["rounding"] == String(identity.route_identity.rounding)
        @test isempty(route["intermediate_dtypes"])
        @test identity.route_identity.rounding === Kamerton._ROUND_TO_NEAREST_TIES_TO_EVEN
        @test !isempty(route["vectors"])
    end
end
