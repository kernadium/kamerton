@testset "Should reject an absent or unrelated runtime handle without any HIP query when normpath supplies the fixture" begin
    # Given: fixture inputs from normpath
    library = normpath(
        joinpath(
            @__DIR__,
            "../../../../../build/reactant-hip-target/libkamerton_reactant_hip_target.so",
        ),
    )
    isfile(library) || error("Required Reactant target bridge was not built: $library")
    # This bridge itself has no HIP dependency. Its own handle cannot establish
    # a PJRT/HIP join; no Reactant or GPU runtime is imported for these controls.
    Libdl.dlopen(library) do handle
        query = Libdl.dlsym(handle, :kamerton_reactant_hip_target)
        for (runtime_handle, expected) in ((C_NULL, -1), (handle, -5))
            ordinal, version = Ref{Cint}(-1), Ref{Cint}(0)
            target, path = zeros(UInt8, 256), zeros(UInt8, 4096)
            status = ccall(
                query,
                Cint,
                (
                    Ptr{Cvoid},
                    Cint,
                    Ref{Cint},
                    Ref{Cint},
                    Ptr{UInt8},
                    Csize_t,
                    Ptr{UInt8},
                    Csize_t,
                ),
                runtime_handle,
                Cint(7),
                ordinal,
                version,
                target,
                length(target),
                path,
                length(path),
            )
            # When: ccall consumes the prepared inputs
            # Then: reject an absent or unrelated runtime handle without any HIP query
            @test status == expected
            @test ordinal[] == -1 && version[] == 0
            @test all(iszero, target) && all(iszero, path)
        end
    end
end
