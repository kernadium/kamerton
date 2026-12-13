@testset "Should select replay when checked and timed launches name the same policy" begin
    # Given: the explicit launch policy used by both checks and timing.
    environment = Dict("KAMERTON_TUNING_PHASE" => "replay")
    # When: the host-only policy is selected.
    phase = KamertonReactantHost._reactant_launch_autotune_phase(environment)
    # Then: complete READ is required, while an unknown spelling is refused.
    @test KamertonReactantHost._reactant_autotune_policy(phase) ==
          (; update = false, require_complete = true)
    @test_throws ArgumentError KamertonReactantHost._reactant_launch_autotune_phase(
        Dict("KAMERTON_TUNING_PHASE" => "read"),
    )
end

function reactant_autotune_test_context(; changes...)
    original = (;
        device_uuid = repeat("1", 32),
        target_value = "observed-test-device",
        hip_driver_version = "observed-test-api",
        kernel_release = "observed-test-kernel",
        kernel_version = "observed-test-build",
        amdgpu_build_note_sha256 = repeat("2", 64),
        runtime_sha256 = repeat("3", 64),
        compiler_sha256 = repeat("4", 64),
        reactant_version = "observed-test-reactant",
        reactant_jll_version = "observed-test-jll",
        julia_version = "observed-test-julia",
        autotune_level = "4",
    )
    return merge(original, (; changes...))
end

function reactant_autotune_runtime_fixture()
    fixture = Module(gensym(:AutotuneRuntimeFixture))
    Core.eval(fixture, :(using Kamerton, SHA))
    # A type-only stand-in permits loading the production adapter without loading a vendor.
    Core.eval(
        fixture,
        :(
            module Reactant
            abstract type ConcreteRArray end
            module Proto
            module xla
            const var"DebugOptions.AutotuneCacheMode" =
                (; AUTOTUNE_CACHE_MODE_UPDATE = 1, AUTOTUNE_CACHE_MODE_READ = 2)
            end
            end
            module XLA
            const BACKEND = Ref("rocm")
            default_backend() = BACKEND[]
            platform_name(backend) = backend
            get_default_debug_options() =
                (; xla_gpu_autotune_level = 4, xla_gpu_deterministic_ops = false)
            get_debug_options(; kwargs...) =
                merge(get_default_debug_options(), (; kwargs...))
            end
            end
        ),
    )
    Base.include(fixture, joinpath(@__DIR__, "../../src/reactant_backend.jl"))
    Base.include(
        fixture,
        joinpath(@__DIR__, "../../src/runner/reactant/reactant_target_identity.jl"),
    )
    Base.include(
        fixture,
        joinpath(@__DIR__, "../../ext/runtime/reactant_target_observation.jl"),
    )
    return fixture
end

const REACTANT_AUTOTUNE_TEST_TARGET = "observed-test-device"

fixture_property(target_module::Module, binding_name::Symbol) =
    Base.invokelatest(getproperty, target_module, binding_name)

"""The production adapter with a resolved route whose library lists the observed chip."""
function reactant_autotune_tuned_fixture()
    fixture = reactant_autotune_runtime_fixture()
    inventory = (;
        path = "fixture-library",
        bundle_count = 1,
        processors = [REACTANT_AUTOTUNE_TEST_TARGET],
    )
    fixture_property(fixture, :_REACTANT_AUTOTUNE_ROUTE)[] =
        KamertonReactantHost._reactant_autotune_route(
            [REACTANT_AUTOTUNE_TEST_TARGET],
            inventory,
            fixture_property(fixture, :_REACTANT_ROCM_TUNED_AUTOTUNE_LEVEL),
        )
    return fixture
end

@testset "Should apply route-specific options when the private phase is scoped [$phase/$backend]" for phase in
                                                                                                      (
        :tuning,
        :conformance,
        :timing,
    ),
    backend in ("cpu", "rocm")
    # Given: the actual compile-options adapter with a type-only vendor stand-in.
    core = Kamerton
    fixture = reactant_autotune_tuned_fixture()
    xla_module = fixture_property(fixture_property(fixture, :Reactant), :XLA)
    fixture_property(xla_module, :BACKEND)[] = backend
    # When: an internal caller explicitly scopes the phase, without a public request field.
    options = KamertonReactantHost._with_reactant_autotune_phase(phase) do
        Base.invokelatest(fixture_property(fixture, :_reactant_autotune_debug_options))
    end
    # Then: replay pairs READ with completeness, and ordinary default tuning is unchanged.
    @test options.xla_gpu_experimental_autotune_cache_mode == (phase === :tuning ? 1 : 2)
    @test options.xla_gpu_require_complete_aot_autotune_results == (phase !== :tuning)
    if backend == "rocm"
        @test options.xla_gpu_autotune_level == 3
    else
        @test !haskey(options, :xla_gpu_autotune_level)
    end
    @test KamertonReactantHost._reactant_autotune_policy() ==
          (; update = true, require_complete = false)
end

@testset "Should restore the private autotune phase when nested work throws" begin
    # Given: ordinary default UPDATE, without a campaign phase carrier.
    core = Kamerton
    # When: nested timing work fails inside an explicitly scoped conformance call.
    KamertonReactantHost._with_reactant_autotune_phase(:conformance) do
        failure = captured_test_failure() do
            KamertonReactantHost._with_reactant_autotune_phase(:timing) do
                throw(ArgumentError("fixture failure"))
            end
        end
        # Then: the exception propagates while the outer scope remains complete-cache READ.
        @test failure isa ArgumentError
        @test KamertonReactantHost._reactant_autotune_policy() ==
              (; update = false, require_complete = true)
    end
    @test KamertonReactantHost._reactant_autotune_policy() ==
          (; update = true, require_complete = false)
end

@testset "Should refuse a private phase when its name has no replay semantics" begin
    # Given: a name outside the closed internal tuning/conformance/timing phase set.
    core = Kamerton
    # When: the caller tries to scope ordinary compilation with it.
    failure = captured_test_failure(
        () -> KamertonReactantHost._with_reactant_autotune_phase(identity, :strict),
    )
    # Then: numeric strictness is not reinterpreted as a benchmark or replay phase.
    @test failure isa ArgumentError
    @test KamertonReactantHost._reactant_autotune_policy() ==
          (; update = true, require_complete = false)
end

@testset "Should inventory native nested choices when temporary storage also exists" begin
    # Given: both native device layouts and their vendor temporary entries in owned scratch.
    core = Kamerton
    mktempdir() do directory
        choices = joinpath(directory, "xla_gpu_per_fusion_autotune_cache_dir")
        device = joinpath(choices, "device-test")
        version = joinpath(device, "version-test")
        mkpath(version)
        mkpath(joinpath(choices, "tmp"))
        write(joinpath(device, "first.pb"), "first-choice")
        write(joinpath(version, "second.pb"), "second-choice")
        write(joinpath(version, ".tmp_second_123"), "unfinished")
        write(joinpath(choices, "tmp", "unfinished.textproto"), "unfinished")
        # When: the actual inventory records only persistent native choices.
        entries = KamertonReactantHost._reactant_autotune_cache_inputs(directory)
        # Then: relative paths distinguish versions and a later scratch change changes no choice.
        @test [entry["name"] for entry in entries] == [
            joinpath("device-test", "first.pb"),
            joinpath("device-test", "version-test", "second.pb"),
        ]
        @test [entry["sha256"] for entry in entries] == bytes2hex.(core.sha256.(["first-choice", "second-choice"]))
        write(joinpath(version, ".tmp_second_123"), "other unfinished")
        @test KamertonReactantHost._reactant_autotune_cache_inputs(directory) == entries
    end
end

@testset "Should refuse symlink cache entries even when their names look temporary [$name]" for name in
                                                                                                (
    "fusion.textproto",
    "device-test",
    "tmp",
    ".tmp_choice",
)
    # Given: an owned cache directory with a symlink to separately retained fixture bytes.
    core = Kamerton
    mktempdir() do directory
        choices = joinpath(directory, "xla_gpu_per_fusion_autotune_cache_dir")
        mkpath(choices)
        retained = joinpath(directory, "retained")
        write(retained, "untouched")
        symlink(retained, joinpath(choices, name))
        # When: inventory examines the native cache, including excluded temporary names.
        failure = captured_test_failure(
            () -> KamertonReactantHost._reactant_autotune_cache_inputs(directory),
        )
        # Then: no link is followed or removed and its target bytes stay unchanged.
        @test failure isa ArgumentError
        @test read(retained, String) == "untouched"
    end
end

@testset "Should refuse cache inventory when its nesting exceeds the pinned device and version layout" begin
    # Given: an extra directory level not produced by the pinned native store.
    core = Kamerton
    mktempdir() do directory
        choices = joinpath(directory, "xla_gpu_per_fusion_autotune_cache_dir")
        mkpath(joinpath(choices, "device", "version", "unexpected"))
        # When: the production inventory reaches the unrecognized shape.
        failure = captured_test_failure(
            () -> KamertonReactantHost._reactant_autotune_cache_inputs(directory),
        )
        # Then: unbounded recursion or silent omission does not authorize reuse.
        @test failure isa ArgumentError
    end
end

@testset "Should retain native autotuning when the effective compiler policy is enabled [$case_id]" for (
    case_id,
    level,
    deterministic,
    permitted,
) in (
    ("default-on", 4, false, true),
    ("approved-rocm-safety-limitation", 3, false, true),
    ("other-native-on", 1, false, true),
    ("disabled", 0, false, false),
    ("deterministic-disables-tuning", 4, true, false),
    ("boolean-is-not-level", true, false, false),
)
    # Given: observed options, without importing Reactant or touching a device.
    core = Kamerton
    # When: the backend-free policy checks whether tuning really remains enabled.
    failure = captured_test_failure(
        () -> KamertonReactantHost._require_reactant_autotuning(level, deterministic),
    )
    # Then: native positive levels are preserved; disabling settings never pass.
    @test permitted ? failure === nothing : failure isa CapabilityRefused
    if !permitted
        @test failure.message == "reactant_autotuning_disabled"
    end
end

@testset "Should separate authenticated cache choices when one observed context field changes [$field]" for field in
                                                                                                            (
    :device_uuid,
    :target_value,
    :hip_driver_version,
    :kernel_release,
    :kernel_version,
    :amdgpu_build_note_sha256,
    :runtime_sha256,
    :compiler_sha256,
    :reactant_version,
    :reactant_jll_version,
    :julia_version,
    :autotune_level,
)
    # Given: one named HOST fixture, not real driver/device evidence.
    core = Kamerton
    original = reactant_autotune_test_context()
    replacement =
        field in
        (:device_uuid, :amdgpu_build_note_sha256, :runtime_sha256, :compiler_sha256) ?
        repeat("a", length(getproperty(original, field))) : "other-observed-value"
    changed = merge(original, NamedTuple{(field,)}((replacement,)))
    mktempdir() do directory
        # When: identical and changed contexts request the production cache partition.
        first = KamertonReactantHost._reactant_autotune_cache_directory(directory, original)
        reused =
            KamertonReactantHost._reactant_autotune_cache_directory(directory, original)
        other = KamertonReactantHost._reactant_autotune_cache_directory(directory, changed)
        # Then: only equal complete contexts reuse choices, and the old namespace stays.
        @test first == reused
        @test first.identity != other.identity
        @test isdir(first.directory) && isdir(other.directory)
        @test read(joinpath(first.directory, "context.json")) ==
              KamertonReactantHost._reactant_autotune_context_bytes(original)
    end
end

@testset "Should refuse unauthenticated cache reuse when its context record is changed" begin
    # Given: a complete context record subsequently tampered with in isolated scratch.
    core = Kamerton
    context = reactant_autotune_test_context()
    mktempdir() do directory
        selected =
            KamertonReactantHost._reactant_autotune_cache_directory(directory, context)
        path = joinpath(selected.directory, "context.json")
        write(path, "tampered")
        # When: the same observed context attempts reuse.
        failure = captured_test_failure(
            () -> KamertonReactantHost._reactant_autotune_cache_directory(
                directory,
                context,
            ),
        )
        # Then: no stale bytes are accepted, replaced or deleted.
        @test failure isa ArgumentError
        @test read(path, String) == "tampered"
    end
end

@testset "Should authenticate cache-base custody before inspecting an invalid context when cache lookup checks base ownership" begin
    # Given: independently invalid base paths and a context with the wrong field inventory.
    invalid_context = (; device_uuid = "")
    failure = captured_test_failure(
        () -> KamertonReactantHost._reactant_autotune_cache_directory(
            "relative-cache",
            invalid_context,
        ),
    )
    @test failure isa ArgumentError
    @test sprint(showerror, failure) ==
          "ArgumentError: autotune cache base must be absolute"
    mktempdir() do directory
        real = joinpath(directory, "real")
        mkdir(real; mode = 0o700)
        linked = joinpath(directory, "linked")
        symlink(real, linked)
        # When: a symlink or a nonprivate base is paired with that invalid context.
        linked_failure = captured_test_failure(
            () -> KamertonReactantHost._reactant_autotune_cache_directory(
                linked,
                invalid_context,
            ),
        )
        chmod(real, 0o755)
        private_failure = captured_test_failure(
            () -> KamertonReactantHost._reactant_autotune_cache_directory(
                real,
                invalid_context,
            ),
        )
        # Then: custody errors win, and no context partition is written.
        @test sprint(showerror, linked_failure) ==
              "ArgumentError: autotune cache path contains a symlink"
        @test sprint(showerror, private_failure) ==
              "ArgumentError: autotune cache base must be private owned storage"
        @test !ispath(joinpath(real, "device-contexts"))
        chmod(real, 0o700)
        context_failure = captured_test_failure(
            () -> KamertonReactantHost._reactant_autotune_cache_directory(
                real,
                invalid_context,
            ),
        )
        @test sprint(showerror, context_failure) ==
              "ArgumentError: autotune context fields differ"
    end
end

@testset "Should bind saved input choices when the framework cache already contains a fusion" begin
    # Given: an isolated fixture with one framework-owned file and authenticated context.
    core = Kamerton
    mktempdir() do directory
        selected = KamertonReactantHost._reactant_autotune_cache_directory(
            directory,
            reactant_autotune_test_context(),
        )
        @test isempty(
            KamertonReactantHost._reactant_autotune_cache_inputs(selected.directory),
        )
        choices = joinpath(selected.directory, "xla_gpu_per_fusion_autotune_cache_dir")
        mkpath(choices)
        write(joinpath(choices, "fusion-test.textproto"), "fixture-choice")
        # When: the production inventory records the exact available cache bytes.
        entries = KamertonReactantHost._reactant_autotune_cache_inputs(selected.directory)
        # Then: context and input identity are captured, not claimed as physical persistence proof.
        @test only(entries) == Dict{String,Any}(
            "name" => "fusion-test.textproto",
            "bytes" => 14,
            "sha256" => bytes2hex(core.sha256("fixture-choice")),
        )
        @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
    end
end

@testset "Should keep tuning enabled when persistent choices cannot be observed" begin
    # Given: the production adapter with an unavailable observed kernel-driver identity.
    fixture = reactant_autotune_tuned_fixture()
    observation = (; value = REACTANT_AUTOTUNE_TEST_TARGET)
    options = (; xla_gpu_autotune_level = 4, xla_gpu_deterministic_ops = false)
    mktempdir() do directory
        cache = (;
            CACHE_DIR = Ref{Union{Nothing,String}}(directory),
            AUTOTUNE_CACHE_ENABLED = Ref(true),
        )
        fixture_property(fixture, :_REACTANT_AUTOTUNE_CACHE_BASE)[] = directory
        unavailable =
            (observation, observed_options) ->
                throw(ArgumentError("loaded driver build note unavailable"))
        # When: the actual adapter handles that precise failure before compilation.
        @test_logs (:info, r"autotuning stays enabled") Base.invokelatest(
            fixture_property(fixture, :_reactant_configure_autotune_cache!),
            observation;
            options,
            cache,
            context_builder = unavailable,
        )
        record = fixture_property(fixture, :_REACTANT_AUTOTUNE_CACHE_OBSERVATION)[]
        # Then: only persistence is disabled, and no mismatch or unsupported verdict is invented.
        @test options.xla_gpu_autotune_level == 4
        @test !cache.AUTOTUNE_CACHE_ENABLED[]
        @test record["status"] == "not_saved"
        @test record["repeatability"] == "not_assessed"
        @test occursin("loaded driver build note unavailable", record["reason"])
        @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
    end
end

@testset "Should install the existing per-fusion cache when observed context is reusable" begin
    # Given: the production adapter and vendor defaults whose level differs from the approved route.
    fixture = reactant_autotune_tuned_fixture()
    observation = (; value = REACTANT_AUTOTUNE_TEST_TARGET)
    xla_module = fixture_property(fixture_property(fixture, :Reactant), :XLA)
    defaults = Base.invokelatest(fixture_property(xla_module, :get_default_debug_options))
    observed = Ref{Any}(nothing)
    context =
        (observation, options) -> begin
            observed[] = options
            reactant_autotune_test_context(;
                autotune_level = string(options.xla_gpu_autotune_level),
            )
        end
    mktempdir() do directory
        cache = (;
            CACHE_DIR = Ref{Union{Nothing,String}}(directory),
            AUTOTUNE_CACHE_ENABLED = Ref(false),
        )
        fixture_property(fixture, :_REACTANT_AUTOTUNE_CACHE_BASE)[] = directory
        # When: two ordinary preparations select the production framework cache directory.
        @test_logs (:info, "Reactant autotune cache inputs") Base.invokelatest(
            fixture_property(fixture, :_reactant_configure_autotune_cache!),
            observation;
            cache,
            context_builder = context,
        )
        first = cache.CACHE_DIR[]
        @test_logs (:info, "Reactant autotune cache inputs") Base.invokelatest(
            fixture_property(fixture, :_reactant_configure_autotune_cache!),
            observation;
            cache,
            context_builder = context,
        )
        record = fixture_property(fixture, :_REACTANT_AUTOTUNE_CACHE_OBSERVATION)[]
        # Then: the same context reuses its original namespace without nesting or changing options.
        @test cache.AUTOTUNE_CACHE_ENABLED[]
        @test cache.CACHE_DIR[] == first
        @test record["status"] == "configured"
        @test record["repeatability"] == "not_assessed"
        @test record["context"]["autotune_level"] == "3"
        @test record["autotune_reason"] == KamertonReactantHost._REACTANT_TUNED_CHIP_REASON
        @test observed[].xla_gpu_autotune_level == 3
        default_context_cache = KamertonReactantHost._reactant_autotune_cache_directory(
            directory,
            reactant_autotune_test_context(),
        )
        @test first != default_context_cache.directory
        @test defaults ==
              Base.invokelatest(fixture_property(xla_module, :get_default_debug_options))
        @test defaults.xla_gpu_autotune_level == 4
    end
end
