# Included last by every lane, after the lane has loaded its backend extensions and defined its
# test ports: the core's typed port fallbacks must stay less specific than every implementation.

"""Core port operations with typed fallbacks; each backend extension and test port implements them."""
port_operations_with_fallbacks() = (
    Kamerton._runner_native_training_products,
    Kamerton._runner_resident_step!,
    Kamerton._runner_resident_candidate,
)

"""Ambiguous method pairs of `operations` that involve a method defined in `modules`."""
function port_operation_ambiguities(modules, operations)
    operation_types = Set{Any}(typeof.(operations))
    return filter(Test.detect_ambiguities(modules...; recursive = true)) do (left, _)
        Base.unwrap_unionall(left.sig).parameters[1] in operation_types
    end
end

@testset "Should leave no port operation ambiguous when the lane's extensions and test ports are loaded" begin
    # Given: every loaded Kamerton package and backend extension, and the lane's own test ports.
    packages = filter(
        loaded -> startswith(String(nameof(loaded)), "Kamerton"),
        collect(values(Base.loaded_modules)),
    )
    # When: Test.detect_ambiguities examines those modules for the port operations.
    ambiguities =
        port_operation_ambiguities((packages..., Main), port_operations_with_fallbacks())
    # Then: no port operation has an ambiguous method pair.
    @test isempty(ambiguities)
end

@testset "Should report a varargs port implementation when a typed fallback makes it ambiguous" begin
    # Given: a fixture interface with a typed fallback, an implementer with a varargs tail (the
    # shape of the Reactant failure port that broke) and one with the interface's signature.
    fixture = Module(gensym(:PortAmbiguityFixture))
    Core.eval(
        fixture,
        quote
            struct VarargsPort end
            struct ExplicitPort end
            varargs_operation(port, runtime, view, extent::Int) =
                throw(MethodError(varargs_operation, (port, runtime, view, extent)))
            varargs_operation(port::VarargsPort, runtime, arguments...) = :delegated
            explicit_operation(port, runtime, view, extent::Int) =
                throw(MethodError(explicit_operation, (port, runtime, view, extent)))
            explicit_operation(port::ExplicitPort, runtime, view, extent::Int) = :delegated
        end,
    )
    varargs_operation = Base.invokelatest(getfield, fixture, :varargs_operation)
    explicit_operation = Base.invokelatest(getfield, fixture, :explicit_operation)
    # When: the same check examines each fixture operation.
    varargs = port_operation_ambiguities((fixture,), (varargs_operation,))
    explicit = port_operation_ambiguities((fixture,), (explicit_operation,))
    # Then: only the varargs implementer is reported, as exactly one ambiguous pair.
    @test length(varargs) == 1
    @test isempty(explicit)
end
