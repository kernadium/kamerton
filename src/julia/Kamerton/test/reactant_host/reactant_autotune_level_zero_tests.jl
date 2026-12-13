"""The production adapter with a resolved route for a chip its library has no code for."""
function reactant_autotune_untuned_fixture()
    fixture = reactant_autotune_runtime_fixture()
    inventory = (; path = "fixture-library", bundle_count = 1, processors = ["gfx1100"])
    route = KamertonReactantHost._reactant_autotune_route(["gfx1151"], inventory, 3)
    fixture_property(fixture, :_REACTANT_AUTOTUNE_ROUTE)[] = route
    return fixture
end

const OFFLOAD_BUNDLE_FIXTURE_MAGIC = "__CLANG_OFFLOAD_BUNDLE__"
const OFFLOAD_DEVICE_FIXTURE_PREFIX = "hipv4-amdgcn-amd-amdhsa--"
const OFFLOAD_HOST_FIXTURE_IDENTIFIER = "host-x86_64-unknown-linux-gnu-"

"""One uncompressed offload bundle whose entries each hold a short fixture payload."""
function offload_bundle_fixture_bytes(identifiers; magic = OFFLOAD_BUNDLE_FIXTURE_MAGIC)
    payload = Vector{UInt8}(codeunits("fixture-code-object"))
    header_bytes = 32 + sum(identifier -> 24 + sizeof(identifier), identifiers)
    bundle = IOBuffer()
    write(bundle, magic, htol(UInt64(length(identifiers))))
    for (index, identifier) in enumerate(identifiers)
        entry_offset = header_bytes + (index - 1) * length(payload)
        write(bundle, htol(UInt64(entry_offset)), htol(UInt64(length(payload))))
        write(bundle, htol(UInt64(sizeof(identifier))), identifier)
    end
    foreach(_ -> write(bundle, payload), identifiers)
    return take!(bundle)
end

"""Write one ELF64 section header: name, type, file offset, size and alignment."""
function elf64_section_header_fixture(image, name_offset, section_type, placement)
    write(image, htol(UInt32(name_offset)), htol(UInt32(section_type)))
    (; offset, size, alignment) = placement
    write(image, htol(UInt64(0)), htol(UInt64(0))) # sh_flags and sh_addr.
    write(image, htol(UInt64(offset)), htol(UInt64(size)))
    write(image, htol(UInt32(0)), htol(UInt32(0))) # sh_link and sh_info.
    write(image, htol(UInt64(alignment)), htol(UInt64(0))) # sh_addralign and sh_entsize.
    return nothing
end

"""A minimal little-endian ELF64 image whose .hip_fatbin section holds the given bundles."""
function prebuilt_library_fixture(path, bundles; alignment = 16, truncate_by = 0)
    section = UInt8[]
    for bundle in bundles
        padding = cld(length(section), alignment) * alignment - length(section)
        append!(section, zeros(UInt8, padding), bundle)
    end
    names = Vector{UInt8}(codeunits("\0.shstrtab\0.hip_fatbin\0"))
    fatbin_offset = cld(64 + length(names), alignment) * alignment
    table_offset = cld(fatbin_offset + length(section), 8) * 8
    image = IOBuffer()
    # Identification: magic, ELFCLASS64, ELFDATA2LSB and EV_CURRENT, then padding.
    write(image, UInt8[0x7f, 0x45, 0x4c, 0x46, 0x02, 0x01, 0x01], zeros(UInt8, 9))
    write(image, htol(UInt16(3)), htol(UInt16(0)), htol(UInt32(1))) # ET_DYN; version 1.
    write(image, htol(UInt64(0)), htol(UInt64(0)), htol(UInt64(table_offset)))
    write(image, htol(UInt32(0)), htol(UInt16(64)), htol(UInt16(0)), htol(UInt16(0)))
    write(image, htol(UInt16(64)), htol(UInt16(3)), htol(UInt16(1))) # Three sections.
    write(image, names, zeros(UInt8, fatbin_offset - 64 - length(names)), section)
    write(image, zeros(UInt8, table_offset - fatbin_offset - length(section)))
    write(image, zeros(UInt8, 64)) # The null section header.
    names_placement = (; offset = 64, size = length(names), alignment = 1)
    elf64_section_header_fixture(image, 1, 3, names_placement) # SHT_STRTAB
    section_size = length(section) - truncate_by
    fatbin_placement = (; offset = fatbin_offset, size = section_size, alignment)
    elf64_section_header_fixture(image, 11, 1, fatbin_placement) # SHT_PROGBITS
    write(path, take!(image))
    return path
end

"""Inventory a two-bundle fixture library through the production adapter's reader."""
function reactant_library_fixture_inventory(fixture, directory, processors; options...)
    prefix = get(options, :prefix, OFFLOAD_DEVICE_FIXTURE_PREFIX)
    identifiers = [
        OFFLOAD_HOST_FIXTURE_IDENTIFIER,
        (prefix * processor for processor in processors)...,
    ]
    magic = get(options, :magic, OFFLOAD_BUNDLE_FIXTURE_MAGIC)
    bundles = [offload_bundle_fixture_bytes(identifiers; magic) for _ = 1:2]
    path = prebuilt_library_fixture(
        joinpath(directory, "libReactantExtra.so"),
        bundles;
        truncate_by = get(options, :truncate_by, 0),
    )
    return Base.invokelatest(
        fixture_property(fixture, :_reactant_library_code_objects),
        path,
    )
end

@testset "Should admit autotune level zero when the prebuilt library has no code for the observed chip [$case_id]" for (
    case_id,
    prefix,
) in (
    ("hipv4-prefix", "hipv4-amdgcn-amd-amdhsa--"),
    ("hip-prefix", "hip-amdgcn-amd-amdhsa--"),
)
    # Given: a library whose every bundle carries host code and two other chips' device code.
    fixture = reactant_autotune_runtime_fixture()
    mktempdir() do directory
        inventory = reactant_library_fixture_inventory(
            fixture,
            directory,
            ("gfx1030", "gfx1100");
            prefix,
        )
        # When: the guard and the route resolver see the absent chip.
        failure = captured_test_failure(
            () -> KamertonReactantHost._require_reactant_autotuning(
                0,
                false,
                "gfx1151",
                inventory,
            ),
        )
        route = KamertonReactantHost._reactant_autotune_route(["gfx1151"], inventory, 3)
        # Then: both bundles were read, level 0 is admitted and the reason is recorded.
        @test inventory.bundle_count == 2
        @test inventory.processors == ["gfx1030", "gfx1100"]
        @test failure === nothing
        @test route.level == 0
        @test route.reason == KamertonReactantHost._REACTANT_UNTUNED_CHIP_REASON
    end
end

@testset "Should refuse autotune level zero when the prebuilt library may run on the chip [$case_id]" for (
    case_id,
    processors,
    target,
) in (
    ("release-adds-the-chip", ("gfx1100", "gfx1151"), "gfx1151"),
    ("listed-chip-with-features", ("gfx1100",), "gfx1100:sramecc-:xnack-"),
    ("generic-code-object", ("gfx11-generic",), "gfx1151"),
    ("unreadable-library", nothing, "gfx1151"),
    ("unobserved-chip", ("gfx1100",), nothing),
)
    # Given: a library inventory that does or may carry code for the chip, or none at all.
    fixture = reactant_autotune_runtime_fixture()
    mktempdir() do directory
        inventory =
            processors === nothing ? nothing :
            reactant_library_fixture_inventory(fixture, directory, processors)
        # When: level 0 is requested for that chip.
        failure = captured_test_failure(
            () -> KamertonReactantHost._require_reactant_autotuning(
                0,
                false,
                target,
                inventory,
            ),
        )
        # Then: the ordinary guard applies and the resolved route keeps tuning on.
        @test failure isa CapabilityRefused
        @test failure.message == "reactant_autotuning_disabled"
        if target !== nothing
            route = KamertonReactantHost._reactant_autotune_route([target], inventory, 3)
            @test route.level == 3
            @test route.reason != KamertonReactantHost._REACTANT_UNTUNED_CHIP_REASON
        end
    end
end

@testset "Should treat the library inventory as unreadable when an offload bundle is malformed [$case_id]" for (
    case_id,
    options,
) in (
    ("compressed-bundle", (; magic = "CCOB" * repeat("\0", 20))),
    ("truncated-section", (; truncate_by = 8)),
)
    # Given: a library whose offload section the uncompressed bundle grammar cannot read.
    fixture = reactant_autotune_runtime_fixture()
    mktempdir() do directory
        # When: the production reader inventories it.
        failure = captured_test_failure(
            () -> reactant_library_fixture_inventory(
                fixture,
                directory,
                ("gfx1100",);
                options...,
            ),
        )
        # Then: no inventory is invented, so an unreadable library keeps tuning required.
        @test failure isa ArgumentError
        route = KamertonReactantHost._reactant_autotune_route(["gfx1151"], nothing, 3)
        @test route.level == 3
        @test route.reason == KamertonReactantHost._REACTANT_UNREADABLE_LIBRARY_REASON
    end
end

@testset "Should record autotune level zero in each result when the chip runs untuned" begin
    # Given: the production adapter with a resolved route for a chip the library lacks.
    core = Kamerton
    fixture = reactant_autotune_untuned_fixture()
    source = (;
        commit = "0123456789abcdef0123456789abcdef01234567",
        tree = "89abcdef0123456789abcdef0123456789abcdef",
    )
    locks = Dict{String,Any}("files" => Any[], "absence_reason" => "synthetic fixture")
    # When: compile options and a result's producer identity are built from that route.
    options =
        Base.invokelatest(fixture_property(fixture, :_reactant_autotune_debug_options))
    rows = Base.invokelatest(fixture_property(fixture, :_reactant_autotune_toolchain))
    unregistered_error = captured_test_failure(
        () -> core._runner_producer_identity("synthetic-test", :host, source, locks, rows),
    )
    @test unregistered_error isa RunnerError
    @test unregistered_error.code == :snapshot_binding_failed
    producer = core._runner_producer_identity(
        core._RUNNER_BACKWARD_FAMILY_ID,
        :host,
        source,
        locks,
        rows,
    )
    # The result's wire bytes, read back through the existing producer grammar.
    published = core._runner_validate_snapshot_producer(
        core._parse_json(core._canonical_json(producer)),
    )
    # Then: XLA compiles at level 0 and the result names that level and its reason.
    entries = [Dict(entry.members) for entry in Dict(published.members)["toolchain"]]
    toolchain = Dict(entry["name"] => entry["version"] for entry in entries)
    @test options.xla_gpu_autotune_level == 0
    @test toolchain["xla_gpu_autotune_level"] == "0"
    @test toolchain["xla_gpu_autotune_reason"] ==
          KamertonReactantHost._REACTANT_UNTUNED_CHIP_REASON
end

@testset "Should disable replay completeness when an untuned ROCm chip resolves to autotune level zero [$phase]" for phase in
                                                                                                                     (
    :tuning,
    :conformance,
    :timing,
)
    # Given: the production adapter with an untuned ROCm route at autotune level 0.
    core = Kamerton
    fixture = reactant_autotune_untuned_fixture()
    # When: debug options are built inside each private autotune phase scope.
    options = KamertonReactantHost._with_reactant_autotune_phase(phase) do
        Base.invokelatest(fixture_property(fixture, :_reactant_autotune_debug_options))
    end
    # Then: READ mode stays active during replay while completeness is disabled because level 0 writes no cache entries.
    @test options.xla_gpu_autotune_level == 0
    @test options.xla_gpu_experimental_autotune_cache_mode == (phase === :tuning ? 1 : 2)
    @test !options.xla_gpu_require_complete_aot_autotune_results
end

@testset "Should configure the untuned chip's cache when its executed device lacks library code" begin
    # Given: the production adapter, an untuned route and the executed device's chip.
    core = Kamerton
    fixture = reactant_autotune_untuned_fixture()
    context =
        (observation, options) -> reactant_autotune_test_context(;
            target_value = observation.value,
            autotune_level = string(options.xla_gpu_autotune_level),
        )
    mktempdir() do directory
        cache = (;
            CACHE_DIR = Ref{Union{Nothing,String}}(directory),
            AUTOTUNE_CACHE_ENABLED = Ref(false),
        )
        fixture_property(fixture, :_REACTANT_AUTOTUNE_CACHE_BASE)[] = directory
        # When: the executed device is observed and its cache is selected.
        @test_logs (:info, "Reactant autotune cache inputs") Base.invokelatest(
            fixture_property(fixture, :_reactant_configure_autotune_cache!),
            (; value = "gfx1151");
            cache,
            context_builder = context,
        )
        record = fixture_property(fixture, :_REACTANT_AUTOTUNE_CACHE_OBSERVATION)[]
        # Then: level 0 owns its own cache partition and the record names why.
        @test record["context"]["autotune_level"] == "0"
        @test record["autotune_reason"] ==
              KamertonReactantHost._REACTANT_UNTUNED_CHIP_REASON
        @test cache.AUTOTUNE_CACHE_ENABLED[]
    end
end

@testset "Should publish context atomically without error when concurrent callers race on a fresh autotune cache" begin
    # Given: a fresh autotune cache base, valid context, and a multi-process + multi-task race
    context = reactant_autotune_test_context()
    expected = KamertonReactantHost._reactant_autotune_context_bytes(context)
    project_dir = normpath(joinpath(@__DIR__, "../.."))
    host_file = normpath(joinpath(@__DIR__, "../../src/runner/reactant/reactant_host.jl"))
    mktempdir() do base
        worker_script =
            "using Kamerton; include(" *
            repr(host_file) *
            "); ctx = " *
            repr(context) *
            "; res = KamertonReactantHost._reactant_autotune_cache_directory(" *
            repr(base) *
            ", ctx); println(res.identity)"
        # When: four independent child processes and four tasks simultaneously initialize the same partition
        outputs = [IOBuffer() for _ = 1:4]
        procs = [
            run(
                pipeline(
                    ignorestatus(
                        `$(Base.julia_cmd()) --startup-file=no --history-file=no --depwarn=error --project=$project_dir -e $worker_script`,
                    );
                    stdout = outputs[i],
                );
                wait = false,
            ) for i = 1:4
        ]
        tasks = [
            @async KamertonReactantHost._reactant_autotune_cache_directory(base, context) for _ = 1:4
        ]
        foreach(wait, procs)
        task_results = fetch.(tasks)
        selected = first(task_results)

        # Then: every concurrent caller succeeds with identical identity, exact bytes, zero leftover scratch, and symlink refusal
        @test all(p -> p.exitcode == 0, procs)
        @test all(i -> strip(String(take!(outputs[i]))) == selected.identity, 1:4)
        @test all(==(selected), task_results)
        @test read(joinpath(selected.directory, "context.json")) == expected
        @test !any(startswith(".tmp_"), readdir(selected.directory))
        @test !any(startswith(".tmp_"), readdir(dirname(selected.directory)))

        # Leftover sibling .tmp_context_* scratch in device-contexts never blocks fresh publication
        mktempdir() do stale_base
            parent = joinpath(stale_base, "device-contexts")
            mkpath(parent; mode = 0o700)
            write(joinpath(parent, ".tmp_context_stale"), "partial")
            created =
                KamertonReactantHost._reactant_autotune_cache_directory(stale_base, context)
            @test created.identity == selected.identity
            @test read(joinpath(created.directory, "context.json")) == expected
        end

        # Symlink (live and dangling) planted at context.json is still refused without modification
        for mode in (:live, :dangling)
            mktempdir() do sym_base
                part = joinpath(sym_base, "device-contexts", selected.identity)
                mkpath(part; mode = 0o700)
                ctx_path = joinpath(part, "context.json")
                target = joinpath(sym_base, "target.json")
                mode === :live && write(target, expected)
                symlink(target, ctx_path)
                err = captured_test_failure(
                    () -> KamertonReactantHost._reactant_autotune_cache_directory(
                        sym_base,
                        context,
                    ),
                )
                @test err isa ArgumentError
                @test islink(ctx_path)
            end
        end
    end
end

@testset "Should refuse incomplete pre-existing namespaces and preserve colliding staging paths when autotune cache admission runs" begin
    # Given: pre-existing populated and empty namespaces lacking context.json, plus colliding staging paths
    context = reactant_autotune_test_context()
    expected = KamertonReactantHost._reactant_autotune_context_bytes(context)
    identity = bytes2hex(Kamerton.sha256(expected))
    mktempdir() do base
        part = joinpath(base, "device-contexts", identity)
        choices = joinpath(part, "xla_gpu_per_fusion_autotune_cache_dir")
        mkpath(choices; mode = 0o700)
        old_choice = joinpath(choices, "prior.textproto")
        write(old_choice, "unprovenanced-choice")

        # When: admission inspects a pre-existing populated namespace without context.json
        pop_err = captured_test_failure(
            () ->
                KamertonReactantHost._reactant_autotune_cache_directory(base, context),
        )

        # Then: admission refuses without creating context.json or altering prior choices
        @test pop_err isa ArgumentError
        @test !ispath(joinpath(part, "context.json"))
        @test read(old_choice, String) == "unprovenanced-choice"
    end
    mktempdir() do empty_base
        part = joinpath(empty_base, "device-contexts", identity)
        mkpath(part; mode = 0o700)
        empty_err = captured_test_failure(
            () -> KamertonReactantHost._reactant_autotune_cache_directory(
                empty_base,
                context,
            ),
        )
        @test empty_err isa ArgumentError
        @test !ispath(joinpath(part, "context.json"))
    end
    mktempdir() do stage_base
        parent = joinpath(stage_base, "device-contexts")
        mkpath(parent; mode = 0o700)
        part = joinpath(parent, identity)
        colliding_file = joinpath(parent, ".tmp_context_owned_file")
        write(colliding_file, "sibling-owned-file")
        file_err = captured_test_failure(
            () -> KamertonReactantHost._publish_reactant_autotune_directory!(
                part,
                expected;
                staging = colliding_file,
            ),
        )
        @test file_err isa Base.IOError && file_err.code == Base.UV_EEXIST
        @test isfile(colliding_file) && read(colliding_file, String) == "sibling-owned-file"
        @test !ispath(part)

        colliding_dir = joinpath(parent, ".tmp_context_owned_dir")
        mkdir(colliding_dir; mode = 0o700)
        marker = joinpath(colliding_dir, "keep")
        write(marker, "sibling-owned-dir")
        dir_err = captured_test_failure(
            () -> KamertonReactantHost._publish_reactant_autotune_directory!(
                part,
                expected;
                staging = colliding_dir,
            ),
        )
        @test dir_err isa Base.IOError && dir_err.code == Base.UV_EEXIST
        @test isdir(colliding_dir) && read(marker, String) == "sibling-owned-dir"
        @test !ispath(part)
    end
end

@testset "Should ignore transient scratch entries while refusing symlinks when autotune cache choices are inventoried" begin
    # Given: a valid autotune choice directory with concurrent transient .tmp_* scratch activity
    core = Kamerton
    context = reactant_autotune_test_context()
    mktempdir() do base
        selected = KamertonReactantHost._reactant_autotune_cache_directory(base, context)
        choices = joinpath(selected.directory, "xla_gpu_per_fusion_autotune_cache_dir")
        nested = joinpath(choices, "gfx1151", "v1")
        mkpath(nested)
        write(joinpath(choices, "root.textproto"), "root-choice")
        write(joinpath(nested, "fusion.pb"), "nested-choice")
        write(joinpath(choices, ".tmp_root_scratch"), "partial-root")
        write(joinpath(nested, ".tmp_nested_scratch"), "partial-nested")

        # When: concurrent scratch creation/deletion races with inventory walks and vanished-file reads
        stop = Ref(false)
        churn = @async begin
            idx = 0
            while !stop[]
                idx += 1
                p = joinpath(nested, ".tmp_churn_$(idx)")
                write(p, "scratch")
                rm(p; force = true)
                yield()
            end
        end
        observed = Any[]
        try
            for _ = 1:10
                push!(
                    observed,
                    KamertonReactantHost._reactant_autotune_cache_inputs(
                        selected.directory,
                    ),
                )
                yield()
            end
        finally
            stop[] = true
            wait(churn)
        end
        vanished = KamertonReactantHost._reactant_autotune_cache_entry(
            choices,
            joinpath(choices, "vanished.textproto"),
            0,
        )

        # Then: valid entries match exact digests, transient scratch and vanished entries never fail, and symlinks or bad layouts are refused
        expected = [
            Dict{String,Any}(
                "name" => joinpath("gfx1151", "v1", "fusion.pb"),
                "bytes" => 13,
                "sha256" => bytes2hex(core.sha256("nested-choice")),
            ),
            Dict{String,Any}(
                "name" => "root.textproto",
                "bytes" => 11,
                "sha256" => bytes2hex(core.sha256("root-choice")),
            ),
        ]
        @test all(==(expected), observed)
        @test vanished === nothing

        tmp_link = joinpath(choices, ".tmp_symlink_escape")
        symlink(joinpath(choices, "root.textproto"), tmp_link)
        @test_throws ArgumentError KamertonReactantHost._reactant_autotune_cache_inputs(
            selected.directory,
        )
        @test_throws ArgumentError KamertonReactantHost._reactant_autotune_cache_entry(
            choices,
            tmp_link,
            0,
        )
        rm(tmp_link)

        dangling_tmp = joinpath(choices, ".tmp_dangling_escape")
        symlink(joinpath(choices, "missing.textproto"), dangling_tmp)
        @test_throws ArgumentError KamertonReactantHost._reactant_autotune_cache_inputs(
            selected.directory,
        )
        rm(dangling_tmp)

        bad_file = joinpath(choices, "unexpected.txt")
        write(bad_file, "unexpected")
        @test_throws ArgumentError KamertonReactantHost._reactant_autotune_cache_inputs(
            selected.directory,
        )
    end
end
