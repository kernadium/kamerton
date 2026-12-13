# Shared backend-neutral unit tests for physical-core topology and host compute kernel helpers.

function _write_synthetic_cpu_topology(
    root::AbstractString,
    core_map::Vector{Tuple{Int,Int,Int}},
)
    for (cpu_id, pkg_id, core_id) in core_map
        topo = joinpath(root, "cpu$cpu_id", "topology")
        mkpath(topo)
        write(joinpath(topo, "physical_package_id"), "$pkg_id\n")
        write(joinpath(topo, "core_id"), "$core_id\n")
    end
    return nothing
end

@testset "Should collapse SMT siblings into physical core counts and report resolution basis when affinity lists are parsed" begin
    # Given: synthetic sysfs topology with 4 physical cores (8 SMT threads) and varied affinity masks
    mktempdir() do dir
        topo = joinpath(dir, "cpu")
        _write_synthetic_cpu_topology(
            topo,
            [
                (0, 0, 0),
                (1, 0, 1),
                (2, 0, 2),
                (3, 0, 3),
                (4, 0, 0),
                (5, 0, 1),
                (6, 0, 2),
                (7, 0, 3),
            ],
        )
        all_status = joinpath(dir, "status_all")
        write(all_status, "Name:\tjulia\nCpus_allowed_list:\t0-7\n")
        subset_status = joinpath(dir, "status_subset")
        write(subset_status, "Name:\tjulia\nCpus_allowed_list:\t0,2,4,6\n")
        single_status = joinpath(dir, "status_single")
        write(single_status, "Cpus_allowed_list:\t0\n")
        bad_status = joinpath(dir, "status_bad")
        write(bad_status, "Cpus_allowed_list:\t5-2\n")

        empty_topo = joinpath(dir, "empty_sysfs")
        mkpath(joinpath(empty_topo, "cpu0", "topology"))
        write(joinpath(empty_topo, "cpu0", "topology", "physical_package_id"), "\n")
        write(joinpath(empty_topo, "cpu0", "topology", "core_id"), "0\n")

        # When: physical core detection parses the synthetic affinity and topology files
        full = Kamerton.allowed_physical_cores_with_basis(;
            status_path = all_status,
            topology_root = topo,
        )
        single = Kamerton.allowed_physical_cores_with_basis(;
            status_path = single_status,
            topology_root = topo,
        )
        subset = Kamerton.allowed_physical_cores_with_basis(;
            status_path = subset_status,
            topology_root = topo,
        )
        no_sysfs = Kamerton.allowed_physical_cores_with_basis(;
            status_path = subset_status,
            topology_root = joinpath(dir, "missing_sysfs"),
        )
        empty_sysfs = Kamerton.allowed_physical_cores_with_basis(;
            status_path = subset_status,
            topology_root = empty_topo,
        )
        missing_err = captured_test_failure(
            () -> Kamerton.allowed_physical_cores_with_basis(;
                status_path = joinpath(dir, "missing_status"),
                topology_root = topo,
            ),
        )

        # Then: SMT pairs collapse to physical cores, missing or empty sysfs counts allowed logical CPUs, and missing/malformed status fails closed
        @test full == (; count = 4, basis = "sysfs_physical_cores")
        @test subset == (; count = 2, basis = "sysfs_physical_cores")
        @test single == (; count = 1, basis = "sysfs_physical_cores")
        @test Kamerton._cpu_blas_topology_basis(single.count, single.basis) ==
              "floor_2_sysfs_physical_cores"
        @test Kamerton._cpu_blas_topology_basis(1, "procfs_allowed_logical_cpus") ==
              "floor_2_procfs_allowed_logical_cpus"
        @test no_sysfs == (; count = 4, basis = "procfs_allowed_logical_cpus")
        @test empty_sysfs == (; count = 4, basis = "procfs_allowed_logical_cpus")
        @test missing_err isa ArgumentError
        bad_err = captured_test_failure(
            () -> Kamerton.allowed_physical_cores_with_basis(;
                status_path = bad_status,
                topology_root = topo,
            ),
        )
        @test bad_err isa ArgumentError
        @test occursin("malformed CPU list", bad_err.msg)
        @test occursin("5-2", bad_err.msg)
    end
end

@testset "Should skip same-type compute_cast copies, round BF16 branchlessly, match vectorized cohort ordinals, and preserve binary32 log1p CE when host helpers run" begin
    # Given: typed host arrays, BF16 rounding edge values, a two-block model configuration, and near-zero/tied softmax logits
    f32_arr = Float32[1.0f0, -2.5f0, 3.0f0]
    bf16_arr = Kamerton.compute_cast(Core.BFloat16, f32_arr)
    kbf16_arr = Kamerton.compute_cast(Kamerton.BFloat16, f32_arr)
    model = Kamerton.ModelConfiguration(;
        input_width = UInt64(3),
        model_width = UInt64(4),
        intermediate_width = UInt64(5),
        output_width = UInt64(3),
        block_count = UInt64(2),
        output_bias = true,
        rms_epsilon = 1.0f-5,
    )
    descriptors = Kamerton.plan_parameter_shapes(model)
    tied_logits = Float32[2.0f0 2.0f0]
    tied_onehot = Float32[1.0f0 0.0f0]
    near_zero_logits = Float32[10.0f0 -10.0f0]
    near_zero_onehot = Float32[1.0f0 0.0f0]
    cpu_caps = Kamerton.backend_capabilities(Kamerton.cpu_blas_backend())

    # When: same-type casts, branchless BF16 casts, vectorized cohort ordinals, and binary32 log1p CE execute
    same_f32 = Kamerton.compute_cast(Float32, f32_arr)
    same_bf16 = Kamerton.compute_cast(Core.BFloat16, bf16_arr)
    same_kbf16 = Kamerton.compute_cast(Kamerton.BFloat16, kbf16_arr)
    nan_bf16 = Kamerton.compute_cast_scalar(Core.BFloat16, NaN32)
    snan_bf16 = Kamerton.compute_cast_scalar(
        Core.BFloat16,
        reinterpret(Float32, UInt32(0x7f80_0001)),
    )
    inf_bf16 = Kamerton.compute_cast_scalar(Core.BFloat16, Inf32)
    ninf_bf16 = Kamerton.compute_cast_scalar(Core.BFloat16, -Inf32)
    tie_even_down = Kamerton.compute_cast_scalar(
        Core.BFloat16,
        reinterpret(Float32, UInt32(0x3f80_8000)),
    )
    tie_even_up = Kamerton.compute_cast_scalar(
        Core.BFloat16,
        reinterpret(Float32, UInt32(0x3f81_8000)),
    )
    tied_loss = Kamerton.compute_softmax_ce_loss(tied_logits, tied_onehot)
    single_near_zero = Kamerton.compute_softmax_ce_loss(near_zero_logits, near_zero_onehot)

    # Then: same-type casts are zero-copy, BF16 quiet-NaN and RNE ties match IEEE-754, host blas_threads is honest, cohort ordinals match scalar reference, and log1p matches exact binary32 log1p
    @test same_f32 === f32_arr
    @test same_bf16 === bf16_arr
    @test same_kbf16 === kbf16_arr
    @test reinterpret(UInt16, nan_bf16) == UInt16(0x7fc0)
    @test isnan(Kamerton.compute_cast_scalar(Float32, nan_bf16))
    @test reinterpret(UInt16, snan_bf16) == UInt16(0x7fc0)
    @test isnan(Kamerton.compute_cast_scalar(Float32, snan_bf16))
    @test reinterpret(UInt16, inf_bf16) == UInt16(0x7f80)
    @test reinterpret(UInt16, ninf_bf16) == UInt16(0xff80)
    @test reinterpret(UInt16, tie_even_down) == UInt16(0x3f80)
    @test reinterpret(UInt16, tie_even_up) == UInt16(0x3f82)
    @test cpu_caps.blas_threads == Kamerton.LinearAlgebra.BLAS.get_num_threads()
    @test tied_loss == log1p(1.0f0)
    @test single_near_zero > 0.0f0
    @test single_near_zero == log1p(exp(-20.0f0))
    for descriptor in descriptors
        vectorized = Kamerton._parameter_cohort_ordinals(model, descriptor)
        expected = [
            Kamerton._cohort_ordinal(model, descriptor, UInt64(idx - 1)) for
            idx = 1:Int(descriptor.shape.checked_element_count)
        ]
        @test vectorized == expected
    end
end

function _run_staged_launcher(
    launcher_path::AbstractString,
    stub_bin::AbstractString;
    extra_env::Dict{String,String} = Dict{String,String}(),
)
    env = Dict{String,String}()
    for (k, v) in ENV
        k in (
            "JULIA_NUM_THREADS",
            "KAMERTON_JULIA_THREADS_BASIS",
            "KAMERTON_PROC_STATUS_PATH",
            "KAMERTON_CPU_TOPOLOGY_ROOT",
        ) && continue
        env[k] = v
    end
    env["PATH"] = stub_bin
    merge!(env, extra_env)
    out_buf = IOBuffer()
    err_buf = IOBuffer()
    cmd = setenv(Cmd([String(launcher_path), "--sentinel-arg"]), env)
    proc = run(pipeline(ignorestatus(cmd); stdout = out_buf, stderr = err_buf))
    return (;
        exitcode = proc.exitcode,
        stdout = String(take!(out_buf)),
        stderr = String(take!(err_buf)),
    )
end

function _stage_launcher_fixture(dir::AbstractString, pkg_root::AbstractString)
    staged_bin = joinpath(dir, "build", "bin")
    staged_cfg = joinpath(dir, "src", "julia", "Kamerton", "src", "configuration")
    stub_bin = joinpath(dir, "stub_bin")
    mkpath(staged_bin)
    mkpath(staged_cfg)
    mkpath(stub_bin)
    cp(
        joinpath(pkg_root, "src", "configuration", "kamerton-julia-threads.in"),
        joinpath(staged_cfg, "kamerton-julia-threads.in"),
    )
    stub_julia = joinpath(stub_bin, "julia")
    write(
        stub_julia,
        "#!/bin/sh\nprintf 'ARGS=%s|THREADS=%s|BASIS=%s\\n' \"\$*\" \"\${JULIA_NUM_THREADS:-}\" \"\${KAMERTON_JULIA_THREADS_BASIS:-}\"\n",
    )
    chmod(stub_julia, 0o755)
    topo = joinpath(dir, "cpu")
    _write_synthetic_cpu_topology(
        topo,
        [
            (0, 0, 0),
            (1, 0, 1),
            (2, 0, 2),
            (3, 0, 3),
            (4, 0, 0),
            (5, 0, 1),
            (6, 0, 2),
            (7, 0, 3),
        ],
    )
    status_all = joinpath(dir, "status_all")
    write(status_all, "Name:\tjulia\nCpus_allowed_list:\t0-7\n")
    status_subset = joinpath(dir, "status_subset")
    write(status_subset, "Name:\tjulia\nCpus_allowed_list:\t0,2,4,6\n")
    status_missing_field = joinpath(dir, "status_missing_field")
    write(status_missing_field, "Name:\tjulia\n")
    status_bad = joinpath(dir, "status_bad")
    write(status_bad, "Cpus_allowed_list:\t5-2\n")
    empty_topo = joinpath(dir, "empty_topo")
    mkpath(empty_topo)
    return (;
        staged_bin,
        stub_bin,
        topo,
        empty_topo,
        status_all,
        status_subset,
        status_missing_field,
        status_bad,
        missing_status = joinpath(dir, "missing_status"),
        host_expected = Kamerton.allowed_physical_cores_with_basis(),
    )
end

function _assert_launcher_resolution_cases(launcher::AbstractString, fx)
    live = _run_staged_launcher(launcher, fx.stub_bin)
    all_res = _run_staged_launcher(
        launcher,
        fx.stub_bin;
        extra_env = Dict(
            "KAMERTON_PROC_STATUS_PATH" => fx.status_all,
            "KAMERTON_CPU_TOPOLOGY_ROOT" => fx.topo,
        ),
    )
    sub_res = _run_staged_launcher(
        launcher,
        fx.stub_bin;
        extra_env = Dict(
            "KAMERTON_PROC_STATUS_PATH" => fx.status_subset,
            "KAMERTON_CPU_TOPOLOGY_ROOT" => fx.topo,
        ),
    )
    logical_res = _run_staged_launcher(
        launcher,
        fx.stub_bin;
        extra_env = Dict(
            "KAMERTON_PROC_STATUS_PATH" => fx.status_subset,
            "KAMERTON_CPU_TOPOLOGY_ROOT" => fx.empty_topo,
        ),
    )
    override_res = _run_staged_launcher(
        launcher,
        fx.stub_bin;
        extra_env = Dict(
            "JULIA_NUM_THREADS" => "3",
            "KAMERTON_PROC_STATUS_PATH" => fx.missing_status,
        ),
    )
    @test live.exitcode == 0
    @test occursin("--threads=$(fx.host_expected.count) ", live.stdout)
    @test occursin(
        "|THREADS=$(fx.host_expected.count)|BASIS=$(fx.host_expected.basis)\n",
        live.stdout,
    )
    @test all_res.exitcode == 0
    @test occursin("--threads=4 ", all_res.stdout)
    @test occursin("|THREADS=4|BASIS=sysfs_physical_cores\n", all_res.stdout)
    @test sub_res.exitcode == 0
    @test occursin("--threads=2 ", sub_res.stdout)
    @test occursin("|THREADS=2|BASIS=sysfs_physical_cores\n", sub_res.stdout)
    @test logical_res.exitcode == 0
    @test occursin("--threads=4 ", logical_res.stdout)
    @test occursin("|THREADS=4|BASIS=procfs_allowed_logical_cpus\n", logical_res.stdout)
    @test override_res.exitcode == 0
    @test occursin("--threads=3 ", override_res.stdout)
    @test occursin("|THREADS=3|BASIS=env_override\n", override_res.stdout)
    return nothing
end

function _assert_launcher_refusal_cases(launcher::AbstractString, fx)
    missing_res = _run_staged_launcher(
        launcher,
        fx.stub_bin;
        extra_env = Dict("KAMERTON_PROC_STATUS_PATH" => fx.missing_status),
    )
    no_field_res = _run_staged_launcher(
        launcher,
        fx.stub_bin;
        extra_env = Dict("KAMERTON_PROC_STATUS_PATH" => fx.status_missing_field),
    )
    bad_res = _run_staged_launcher(
        launcher,
        fx.stub_bin;
        extra_env = Dict("KAMERTON_PROC_STATUS_PATH" => fx.status_bad),
    )
    @test missing_res.exitcode == 1
    @test isempty(missing_res.stdout)
    @test occursin("set JULIA_NUM_THREADS explicitly", missing_res.stderr)
    @test no_field_res.exitcode == 1
    @test isempty(no_field_res.stdout)
    @test occursin("set JULIA_NUM_THREADS explicitly", no_field_res.stderr)
    @test bad_res.exitcode == 1
    @test isempty(bad_res.stdout)
    @test occursin("malformed Cpus_allowed_list", bad_res.stderr)
    return nothing
end

@testset "Should resolve allowed physical cores, respect overrides, and fail closed without procfs affinity when launchers execute" begin
    # Given: the public Julia launcher, its thread policy and a stub interpreter.
    pkg_root = normpath(joinpath(@__DIR__, "../.."))
    mktempdir() do dir
        fx = _stage_launcher_fixture(dir, pkg_root)
        # When: the registered command starts with explicit or inferred thread counts.
        template = joinpath(pkg_root, "bin", "kamerton-engine-julia.in")
        launcher = joinpath(fx.staged_bin, "kamerton-engine-julia")
        write(launcher, read(template))
        chmod(launcher, 0o755)
        # Then: valid settings are honored and unresolved settings fail closed.
        _assert_launcher_resolution_cases(launcher, fx)
        _assert_launcher_refusal_cases(launcher, fx)
    end
end

@testset "Should record julia_threads and launcher basis before BLAS mechanism when host capability evidence builds" begin
    # Given: a host execution configuration and an explicit launcher thread-resolution basis in ENV
    execution = ExecutionConfiguration(;
        engine_id = "julia",
        backend_id = "cpu_blas",
        provider_id = "julia_project_owned_blas",
        configuration_id = "bf16_mixed_fp32_master",
        target_id = "host_cpu",
        device_id = "cpu",
        master_dtype = :fp32,
        compute_dtype = :bf16,
        accumulation_dtype = :fp32,
        storage_dtype = :fp32,
        materialization_permission = "full_host_materialization_allowed",
    )
    authority = RunnerCapabilityAuthority(
        execution;
        target_identity_scheme = Kamerton._RUNNER_HOST_TARGET_SCHEME,
        target_identity_value = Kamerton._runner_host_target_value(),
        producer_identity_sha256 = repeat("a", 64),
        producer_argv = ["julia"],
    )

    # When: host capability evidence is constructed under an explicit launcher basis and direct invocation
    explicit_runtime = withenv("KAMERTON_JULIA_THREADS_BASIS" => "sysfs_physical_cores") do
        Kamerton._runner_host_capability_evidence(
            execution,
            authority;
            execution_mechanism = :openblas_sgemm,
            execution_threads = 4,
            execution_threads_basis = "sysfs_physical_cores",
            execution_kernel_set = "ZEN",
        )["executed_runtime_identity"]
    end
    direct_runtime = withenv("KAMERTON_JULIA_THREADS_BASIS" => nothing) do
        Kamerton._runner_host_capability_evidence(
            execution,
            authority;
            execution_mechanism = :openblas_sgemm,
            execution_threads = 4,
        )["executed_runtime_identity"]
    end

    # Then: executed_runtime_identity records julia_threads and bases before the trailing BLAS suffix
    expected_threads = Threads.nthreads(:default)
    @test occursin(
        " julia_threads=$(expected_threads) julia_threads_basis=sysfs_physical_cores blas_threads_basis=sysfs_physical_cores mechanism=openblas_sgemm threads=4 blas_kernel_set=ZEN",
        explicit_runtime,
    )
    @test endswith(
        explicit_runtime,
        " mechanism=openblas_sgemm threads=4 blas_kernel_set=ZEN",
    )
    @test occursin(
        " julia_threads=$(expected_threads) julia_threads_basis=direct_invocation mechanism=openblas_sgemm threads=4",
        direct_runtime,
    )
    @test endswith(direct_runtime, " mechanism=openblas_sgemm threads=4")
end
