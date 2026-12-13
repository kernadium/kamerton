@testset "Should keep logical answer identities when current data is placed externally" begin
    # Given: usable source data and a distinct explicitly selected external store.
    mktempdir() do directory
        source = joinpath(directory, "source")
        external = joinpath(directory, "answers")
        for logical in
            ("docs/evidence/goldens/v1", "docs/evidence/goldens/tolerance-calibration")
            mkpath(joinpath(source, logical))
            mkpath(joinpath(external, logical))
            # When: logical answer directories are resolved with and without an external root.
            default_path = Kamerton._runner_answer_directory(
                logical;
                source_root = source,
                configured_root = nothing,
            )
            external_path = Kamerton._runner_answer_directory(
                logical;
                source_root = source,
                configured_root = external,
            )
            # Then: only data placement changes while registries stay in source.
            @test default_path == joinpath(source, logical)
            @test external_path == joinpath(external, logical)
        end
        @test !ispath(joinpath(external, "spec"))
        for configured in ("", "relative", joinpath(directory, "missing"))
            @test_throws RunnerError Kamerton._runner_answer_directory(
                "docs/evidence/goldens/v1";
                source_root = source,
                configured_root = configured,
            )
        end
        for foreign in (
            "docs/evidence/tolerance/retained-answer",
            "spec/assets/tolerance/calibration.json",
            "../outside",
        )
            @test_throws RunnerError Kamerton._runner_answer_directory(
                foreign;
                source_root = source,
                configured_root = external,
            )
        end
        linked = joinpath(directory, "linked")
        symlink(external, linked)
        @test_throws RunnerError Kamerton._runner_answer_directory(
            "docs/evidence/goldens/v1";
            source_root = source,
            configured_root = linked,
        )
    end
end

@testset "Should bind declaration-only roster to finite admission [julia-roster] when given the frozen shared inventory, expansion does not execute an engine" begin
    core = Kamerton
    bytes = core._runner_read_selftest_inventory()
    inventory = core._runner_selftest_inventory(bytes)
    let engine = "julia"
        routes = core._runner_declared_execution_routes(engine)
        roster = core._runner_declared_selftest_roster(engine, bytes)
        rows = core._parse_json(roster)
        # Given: the frozen shared inventory, expansion does not execute an engine.
        # When: the current closed wire declaration is decoded
        # Then: the four common rows and exactly two rows per admitted route survive.
        @test length(rows) == 4 + 2 * length(routes)
        @test length(unique(Dict(row.members)["fixture_id"] for row in rows)) ==
              length(rows)
        @test core._runner_selftest_roster_sha256(engine) == bytes2hex(core.sha256(roster))
        for source in inventory["common_rows"]
            id = Dict(source.members)["fixture_id"]
            actual = only(row for row in rows if Dict(row.members)["fixture_id"] == id)
            @test core._canonical_json(actual) == core._canonical_json(source)
        end
        for route in routes
            execution =
                core._runner_execution(core._parse_json(core._canonical_json(route)))
            selected = only(
                row.route for row in core._JULIA_EXECUTION_DECLARATIONS if
                row.provider == execution.provider_id
            )
            @test core._runner_declared_route(execution, selected)
            suffix = bytes2hex(core.sha256(core._canonical_json(route)))
            for template in inventory["route_templates"]
                entry = Dict(template.members)
                entry["numeric_mode"] == route["compute_dtype"] || continue
                source = Dict(entry["row"].members)
                actual = Dict(
                    only(
                        row for row in rows if Dict(row.members)["fixture_id"] ==
                        source["fixture_id"] * "__" * suffix
                    ).members,
                )
                comparison = Dict(actual["comparison"].members)
                @test core._canonical_json(pop!(comparison, "admitted_route")) ==
                      core._canonical_json(route)
                @test core._canonical_json(comparison) ==
                      core._canonical_json(source["comparison"])
                @test actual["input_sha256"] == source["input_sha256"]
            end
        end
    end
    # Every declared provider and device belongs to the same public engine.
    @test Set(
        (row.engine, row.backend, row.device) for row in core._JULIA_EXECUTION_DECLARATIONS
    ) == Set((
        ("julia", "cpu_blas", "cpu"),
        ("julia", "reactant_xla", "gfx1151"),
        ("julia", "reactant_xla", "cpu"),
    ))
    @test_throws ConfigurationError core._runner_declared_execution_routes("unregistered")
    @testset "Should refuse caller-selected declaration resources when the generated entrypoint is required" begin
        # Given: the generated inventory and isolated resource locations.
        # When: the caller selects an absent, truncated or corrupted alternate file.
        # Then: no alternate resource replaces the generator-owned entrypoint.
        mktempdir() do directory
            path = joinpath(directory, "inventory.json")
            @test_throws RunnerError core._runner_read_selftest_inventory(path)
            write(path, bytes[1:(end-1)])
            @test_throws RunnerError core._runner_read_selftest_inventory(path)
            corrupt = copy(bytes)
            corrupt[1] ⊻= 0x01
            write(path, corrupt)
            @test_throws RunnerError core._runner_read_selftest_inventory(path)
            cd(directory) do
                @test core._runner_read_selftest_inventory() == bytes
            end
        end
    end
end

@testset "Should authenticate the declared roster [julia-roster-$case_id] when given an otherwise authenticated device assessment with a broken declaration" for (
    case_id,
    mutation,
) in (
    ("missing", result -> delete!(result, "selftest_fixture_roster_sha256")),
    ("substituted", result -> result["selftest_fixture_roster_sha256"] = repeat("0", 64)),
)
    # Given: a valid capabilities report; only its advertised roster digest changes.
    fixture = capability_fixture()
    @test Kamerton._authenticate_runner_result(
        fixture.request,
        fixture.result,
        fixture.authority,
    ) === nothing
    result =
        result_with_report_mutation(fixture, report -> mutation(report["capabilities"]))
    # When: publication authenticates the changed report.
    error = captured_test_failure(
        () -> Kamerton._authenticate_runner_result(
            fixture.request,
            result,
            fixture.authority,
        ),
    )
    # Then: authenticate the declared roster [julia-roster-$case_id]
    @test error isa RunnerError
    @test error.code == :invalid_result
end

@testset "Should reject unknown profile and permission before the native port [julia-registry-negative] when an unknown execution profile is requested" begin
    # Given: an authenticated graph request with its declared input payloads.
    core = Kamerton
    host_request, base, _, inputs = runner_forward_fixture(bf16 = true)
    for (route, make_configuration, make_executor) in (
        (:host, identity, _ -> Kamerton._RunnerForwardExecutor()),
        (
            :reactant,
            reactant_runner_configuration,
            callback -> KamertonReactantHost._RunnerReactantExecutor(callback),
        ),
        (
            :reactant_cpu,
            config -> configuration_identity_replace(
                config;
                execution = runner_declared_execution(
                    "julia",
                    "cpu";
                    backend = "reactant_xla",
                ),
            ),
            callback -> KamertonReactantHost._RunnerReactantExecutor(callback),
        ),
    )
        configuration = make_configuration(base)
        fields = (;
            (
                name => getfield(configuration.execution_configuration, name) for
                name in fieldnames(ExecutionConfiguration)
            )...
        )
        for change in (
            (configuration_id = "not_a_declared_profile",),
            (materialization_permission = "forbid",),
        )
            execution = ExecutionConfiguration(; merge(fields, change)...)
            changed = configuration_identity_replace(configuration; execution)
            document = Dict(
                core._parse_json(Vector{UInt8}(codeunits(host_request.canonical_json))).members,
            )
            document["configuration"] = core._parse_json(serialize_configuration(changed))
            document["requested_execution"] =
                execution_document(changed.execution_configuration)
            request = parse_request(core._canonical_json(document))
            # When: admission rejects an unknown profile before the consumer port
            # Then: reject unknown profile and permission before the native port [julia-registry-negative]
            @test_throws ConfigurationError core._runner_declared_route(execution, route)
            calls = Ref(0)
            executor = make_executor(
                (args...) ->
                    (calls[] += 1; error("unknown registry value reached native work")),
            )
            result = core._execute_runner_request(executor, request, inputs)
            @test result.exit_code == 2 && isempty(result.outputs) && calls[] == 0
        end
    end
end
