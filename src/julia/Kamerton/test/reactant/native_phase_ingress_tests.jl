@testset "Should exclude disallowed paths when inspecting the Reactant extension" begin
    # Given: the Reactant extension root and its directory restrictions
    ext_root = normpath(joinpath(@__DIR__, "../../ext"))
    disallowed_dirs = ("checked", "graph", "optimizer", "training")

    # When: the directories and extension sources are inspected
    present_disallowed_dirs =
        filter(dir -> ispath(joinpath(ext_root, dir)), disallowed_dirs)
    disallowed_refs = Tuple{String,String}[]
    pattern = r"(?:checked|graph|optimizer|training)/reactant_"
    for file in (
        joinpath(ext_root, "KamertonReactantExt.jl"),
        (
            file for dir in ("compute", "runner", "runtime") for
            file in sort(readdir(joinpath(ext_root, dir); join = true)) if
            endswith(file, ".jl")
        )...,
    )
        code = join((first(split(line, "#"; limit = 2)) for line in eachline(file)), "\n")
        occursin(pattern, code) &&
            push!(disallowed_refs, (relpath(file, ext_root), pattern.pattern))
    end

    # Then: none of the four directories exist and no inspected source references them
    @test isempty(present_disallowed_dirs)
    @test isempty(disallowed_refs)
end

@testset "Should export and authenticate same-run composed forward activations when composed observer runs on unified train-step" begin
    # Given: a unified train-step fixture on the active Reactant route and the composed observer support
    isdefined(@__MODULE__, :ordinary_composed_compute_export) ||
        include("ordinary/ordinary_composed_observer_test_support.jl")
    isdefined(@__MODULE__, :_shipping_wire_request) ||
        include("../runner/session/shipping_runner_verbs_tests.jl")
    route_provider =
        REACTANT_OPTIMIZER_TEST_BACKEND == "rocm" ? "reactant_project_owned_optimizer" :
        "reactant_project_owned_cpu_optimizer"
    route = only(
        row["resolved_execution"] for
        row in Kamerton._runner_training_state_residency("julia") if
        row["resolved_execution"]["provider_id"] == route_provider
    )
    execution =
        Kamerton._execution_from_json(Kamerton._parse_json(Kamerton._canonical_json(route)))
    fixture = _native_cyclic_training_fixture(execution)
    cfg = fixture.configuration
    pack = Kamerton._RUNNER_TENSORPACK_IDENTITY
    base_rows = _native_train_base_rows(fixture)
    in_bytes =
        write_tensor_pack((Kamerton._engine_tensor_record("input", fixture.inputs[1]),))
    tgt_bytes =
        write_tensor_pack((Kamerton._engine_tensor_record("target", fixture.target),))
    cfg_doc = Kamerton._parse_json(serialize_configuration(cfg))
    ts_rows = vcat(
        base_rows,
        Any[
            ("input", pack, "input.tensorpack", in_bytes),
            ("target", pack, "target.tensorpack", tgt_bytes),
        ],
    )
    ts_req, ts_payloads = _shipping_wire_request(
        "train-step",
        execution,
        cfg_doc,
        ts_rows,
        _shipping_output_decls(Kamerton._RUNNER_TRAIN_STEP_OUTPUTS),
    )
    ts_arts = Dict(p.reference.name => p for p in ts_payloads)
    admitted = Kamerton._runner_train_step_state(cfg, ts_arts)

    # When: the unified capture kernel runs, ordinary_composed_compute_export writes the observation, and reader authenticates it
    withenv(_SHIPPING_SOURCE_ENV...) do
        mktempdir() do dir
            req_path = joinpath(dir, "step.json")
            write(req_path, Vector{UInt8}(codeunits(ts_req.canonical_json)))
            ctx = REACTANT_EXTENSION._reactant_compute_observe_target(cfg)
            staged = REACTANT_EXTENSION._reactant_stage_train_step_owner(
                ctx,
                cfg,
                (; artifacts = ts_arts, admitted),
            )
            source_gen = staged.owner.optimizer_state.parameter_generation_id.value
            step = REACTANT_EXTENSION._reactant_execute_train_step_capture_kernel!(
                ctx,
                staged.owner,
                staged.entry,
                admitted.freeze,
            )
            ordinary_composed_compute_export(
                ctx,
                staged.owner,
                staged.entry,
                step,
                REACTANT_EXTENSION,
                req_path,
            )
            output_rec = Kamerton._compute_cache_encode(
                "output",
                Kamerton.backend_to_host(ctx.backend, step.output_d),
            )
            output_art = RunnerArtifactPayload(
                RunnerOutputDeclaration("output", pack..., "out/output.tensorpack"),
                write_tensor_pack((output_rec,)),
            )
            report_json = Kamerton._canonical_json(
                Dict(
                    "provenance" => Dict(
                        "update_evidence" => Dict(
                            "before" => Dict("parameter_generation_id" => source_gen),
                        ),
                    ),
                ),
            )
            published = (;
                request = ts_req,
                outputs = Dict("output" => output_art),
                report = (; bytes = String(report_json)),
            )
            observed = ordinary_composed_observation_read(
                dir,
                "step",
                published,
                Kamerton._runner_source_context(),
                cfg,
            )

            # Then: the exported activation cache matches the full device cache plan and refuses duplicate overwrite
            @test length(observed) == length(Kamerton._runner_device_cache_plan(cfg))
            dup_err = captured_test_failure(
                () -> ordinary_composed_compute_export(
                    ctx,
                    staged.owner,
                    staged.entry,
                    step,
                    REACTANT_EXTENSION,
                    req_path,
                ),
            )
            @test dup_err isa RunnerError && dup_err.code === :invalid_request
        end
    end
end
