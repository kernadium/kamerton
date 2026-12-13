# Delayed-completion controls for whole-step compute_train_run! and shipping
# Reactant --session paths using the shared synchronization completion primitive.

isdefined(@__MODULE__, :_DelayedSyncComputeBackend) ||
    include("compute_train_session_control_support.jl")
isdefined(@__MODULE__, :_train_raw_f32_artifact) || include("compute_train_step_support.jl")

function _session_fixture_compute_batches(owner, session_fixture)
    batches = Tuple(
        Kamerton.compute_place_training_batch(owner, inp, session_fixture.target) for
        inp in session_fixture.inputs
    )
    ids = Tuple(
        (; input_sha256 = b.input_sha256, target_sha256 = b.target_sha256) for b in batches
    )
    return batches, ids
end

function _run_framed_bad_step_session(executor, request, payloads, prepare)
    return mktempdir() do directory
        for payload in payloads
            write(joinpath(directory, payload.reference.path), payload.bytes)
        end
        commit = "0123456789abcdef0123456789abcdef01234567"
        tree = "89abcdef0123456789abcdef0123456789abcdef"
        source_reference = _native_stage_source_binding(directory, commit, tree)
        in_stream = _native_session_input_stream(request, 4, (3,); send_finish = true)
        out_stream = IOBuffer()
        code = cd(directory) do
            withenv(
                "KAMERTON_SOURCE_COMMIT" => commit,
                "KAMERTON_SOURCE_TREE" => tree,
                "KAMERTON_SOURCE_BINDING_REFERENCE" => source_reference,
            ) do
                Kamerton._runner_session_main(
                    ["train", "--session", "--report", "out/report.json"];
                    executor,
                    input = in_stream,
                    output = out_stream,
                    prepare,
                )
            end
        end
        frame_stream = IOBuffer(take!(out_stream))
        frames = Dict{String,Any}[]
        while !eof(frame_stream)
            push!(
                frames,
                Dict(
                    Kamerton._runner_session_object(
                        Kamerton._runner_session_read_frame(frame_stream),
                    ).members,
                ),
            )
        end
        return (; code, frames, published = _collect_published_files(directory))
    end
end

function _assert_compute_train_session_bad_step(
    executor,
    inner_backend,
    session_fixture,
    request,
    payloads,
)
    nan_mat = copy(_suite_matrix_from_view(session_fixture.inputs[1], Float32))
    nan_mat[1, 1] = NaN32
    nan_in_art = _train_raw_f32_artifact("input", "input", nan_mat)
    tgt_art = _train_source_artifact_payload("target", "target", session_fixture.target)
    bad_owner_ref = Ref{Any}(nothing)
    stage_bad(owner) = begin
        batches, ids = _session_fixture_compute_batches(owner, session_fixture)
        nan_batch = Kamerton.compute_place_training_batch(owner, nan_in_art, tgt_art)
        return (batches[1], nan_batch, batches[2]),
        (
            ids[1],
            (;
                input_sha256 = nan_batch.input_sha256,
                target_sha256 = nan_batch.target_sha256,
            ),
            ids[2],
        )
    end
    bad_out = _run_framed_bad_step_session(
        executor,
        request,
        payloads,
        _compute_train_session_prepare(inner_backend, stage_bad; owner_ref = bad_owner_ref),
    )
    @test bad_out.code == 3
    @test [f["kind"] for f in bad_out.frames] == ["ready"]
    @test Set(keys(bad_out.published)) == Set(["report.json"])
    report = Dict(Kamerton._parse_json(bad_out.published["report.json"]).members)
    @test report["exit_code"] == 3
    @test report["status"] == "non_finite"
    @test isempty(report["outputs"])
    @test Dict(report["error"].members)["reason_code"] == "non_finite"
    @test bad_owner_ref[].retired == true
    @test bad_owner_ref[].step_cursor == UInt64(1)
    @test bad_owner_ref[].optimizer_state.update_count == UInt64(1)
    return nothing
end

function assert_compute_train_delayed_completion_session(inner_backend)
    session_fixture = _native_cyclic_training_fixture(
        cpu_blas_test_execution("compute_train_session");
        seed = 31,
    )
    stage_good(owner) = _session_fixture_compute_batches(owner, session_fixture)
    request, payloads = _stage_compute_train_session_request(session_fixture, 4)
    req_by_name = Dict(ref.name => ref for ref in request.inputs)
    executor = _ComputeTrainSessionExecutor()

    hold_backend = _DelayedSyncComputeBackend(inner_backend; mode = :hold)
    owner_ref = Ref{Any}(nothing)
    held = _drive_delayed_session_control(
        executor,
        request,
        payloads,
        4,
        2,
        _compute_train_session_prepare(hold_backend, stage_good; owner_ref),
        hold_backend.arrived,
        hold_backend.release,
    )
    @test !held.ack_premature
    @test held.ack_frame !== nothing && held.ack_frame["kind"] == "completed"
    @test held.ack_frame["completed_work"] == 2 &&
          held.ack_frame["completed_total_work"] == 2
    @test held.finish_frame !== nothing && held.finish_frame["kind"] == "finished"
    @test held.exit_code == 0
    synced = first(hold_backend.observed_sync_values)
    owner = owner_ref[]
    @test owner._staged_batches[1].input_sha256 == req_by_name["step_00000000_input"].sha256
    @test owner._staged_batches[1].target_sha256 ==
          req_by_name["step_00000000_target"].sha256
    @test owner._staged_batches[2].input_sha256 == req_by_name["step_00000001_input"].sha256
    @test owner._staged_batches[2].target_sha256 ==
          req_by_name["step_00000001_target"].sha256
    @test synced isa Tuple && length(synced) == 6
    @test synced[1] === owner.params && synced[2] === owner.optimizer_state.moments
    @test synced[5] === owner.run_status && synced[6] === owner.last_loss

    mut_backend = _DelayedSyncComputeBackend(inner_backend; mode = :detached_mutation)
    mutated = _drive_delayed_session_control(
        executor,
        request,
        payloads,
        4,
        2,
        _compute_train_session_prepare(mut_backend, stage_good),
        mut_backend.arrived,
        mut_backend.release;
        bg_tasks = mut_backend.detached_tasks,
    )
    @test mutated.ack_premature

    extra_backend = _DelayedSyncComputeBackend(inner_backend; mode = :extra_hold)
    extra = _drive_delayed_session_control(
        executor,
        request,
        payloads,
        4,
        2,
        _compute_train_session_prepare(extra_backend, stage_good),
        extra_backend.arrived,
        extra_backend.release;
        hold_seconds = 0.05,
        ack_timeout = 0.15,
    )
    @test !extra.ack_premature && extra.ack_frame === nothing

    _assert_compute_train_session_bad_step(
        executor,
        inner_backend,
        session_fixture,
        request,
        payloads,
    )
    return nothing
end

function _make_shipping_sync_wrapper(
    extension,
    arrived::Channel,
    release::Channel,
    mode::Symbol,
    armed::Ref{Bool},
    tasks::Vector{Task},
    sync_calls::Ref{Int},
)
    default_sync = extension._REACTANT_COMPLETION_SYNC[]
    remaining_holds = Ref(mode === :extra_hold ? 2 : 1)
    signaled = Ref(false)
    delayed_sync = function (value)
        default_sync(value)
        armed[] || return nothing
        sync_calls[] += 1
        remaining_holds[] > 0 || return nothing
        remaining_holds[] -= 1
        if mode === :detached_mutation
            task = @async begin
                signaled[] || (signaled[] = true; put!(arrived, :shipping_sync))
                try
                    take!(release)
                catch
                end
            end
            push!(tasks, task)
            return nothing
        end
        signaled[] || (signaled[] = true; put!(arrived, :shipping_sync))
        try
            take!(release)
        catch
        end
        return nothing
    end
    return f ->
        Base.ScopedValues.with(f, extension._REACTANT_COMPLETION_SYNC => delayed_sync)
end

function _run_shipping_delayed_mode(
    executor,
    extension,
    request,
    payloads,
    mode::Symbol;
    hold_seconds::Float64 = 0.15,
    ack_timeout::Float64 = 60.0,
)
    arr, rel, tasks, armed, calls =
        Channel{Any}(4), Channel{Nothing}(4), Task[], Ref(false), Ref(0)
    res = _drive_delayed_session_control(
        executor,
        request,
        payloads,
        4,
        2,
        Kamerton._runner_prepare_session,
        arr,
        rel;
        hold_seconds,
        ack_timeout,
        bg_tasks = tasks,
        armed,
        run_wrapper = _make_shipping_sync_wrapper(
            extension,
            arr,
            rel,
            mode,
            armed,
            tasks,
            calls,
        ),
    )
    return res, calls[]
end

function assert_shipping_reactant_delayed_completion_session(
    executor_constructor,
    extension,
    provider_id::String,
)
    executor, execution = _reactant_cyclic_session_executor_and_execution(
        executor_constructor,
        extension,
        provider_id,
    )
    fixture = _native_cyclic_training_fixture(execution; seed = 0x0246)
    request, payloads = _stage_compute_train_session_request(fixture, 4)
    unheld = _native_run_framed_cyclic_train(executor, request, payloads, 4, (2,))
    @test unheld.exit_code == 0

    held, calls1 = _run_shipping_delayed_mode(executor, extension, request, payloads, :hold)
    @test !held.ack_premature && held.exit_code == 0 && calls1 >= 2
    @test held.ack_frame !== nothing && held.ack_frame["kind"] == "completed"
    @test held.ack_frame["completed_work"] == 2
    @test held.finish_frame !== nothing && held.finish_frame["kind"] == "finished"
    for (name, bytes) in unheld.published
        name == "report.json" && continue
        @test held.published[name] == bytes
    end

    mutated, _ = _run_shipping_delayed_mode(
        executor,
        extension,
        request,
        payloads,
        :detached_mutation,
    )
    @test mutated.ack_premature

    extra, _ = _run_shipping_delayed_mode(
        executor,
        extension,
        request,
        payloads,
        :extra_hold;
        hold_seconds = 0.05,
        ack_timeout = 0.15,
    )
    @test !extra.ack_premature && extra.ack_frame === nothing
    return nothing
end

mutable struct _CountingResetBackend{B<:Kamerton.AbstractComputeBackend} <:
               Kamerton.AbstractComputeBackend
    inner::B
    placements::Int
    downloads::Int
    compiles::Int
    syncs::Int
end
_CountingResetBackend(b) = _CountingResetBackend(b, 0, 0, 0, 0)
Kamerton.backend_capabilities(b::_CountingResetBackend) =
    Kamerton.backend_capabilities(b.inner)
Kamerton.backend_execution_scope(op::Function, b::_CountingResetBackend) =
    Kamerton.backend_execution_scope(op, b.inner)
function Kamerton.backend_array(b::_CountingResetBackend, values::AbstractArray)
    b.placements += 1
    return Kamerton.backend_array(b.inner, values)
end
function Kamerton.backend_to_host(b::_CountingResetBackend, values)
    b.downloads += 1
    return Kamerton.backend_to_host(b.inner, values)
end
function Kamerton.backend_synchronize(b::_CountingResetBackend, value)
    b.syncs += 1
    return Kamerton.backend_synchronize(b.inner, value)
end
function Kamerton.backend_compile_step(
    b::_CountingResetBackend,
    step_fn;
    donate::Bool = false,
    sync::Bool = true,
)
    b.compiles += 1
    return Kamerton.backend_compile_step(b.inner, step_fn; donate, sync)
end

struct _NonValidatingResetMaterialProvider <:
       Kamerton.AbstractOptimizerResetMaterialProvider
    inner::Kamerton.AbstractOptimizerResetMaterialProvider
    calls::Base.RefValue{Int}
end
function Kamerton.materialize_reset(
    provider::_NonValidatingResetMaterialProvider,
    request::Kamerton.OptimizerResetMaterialRequest,
)
    provider.calls[] += 1
    return Kamerton.materialize_reset(provider.inner, request)
end

function _assert_pre_device_staging_controls(owner, probe)
    bad_shape = (;
        input_host = Kamerton.compute_cast(Core.BFloat16, zeros(Float32, 1, 1)),
        target_host = Kamerton.compute_cast(Core.BFloat16, zeros(Float32, 2, 3)),
        input_sha256 = "11"^32,
        target_sha256 = "22"^32,
        compute_dtype = :bf16,
        loss_identity = :mean_squared_error,
    )
    bad_dtype = (;
        input_host = zeros(Float32, 2, 4),
        target_host = zeros(Float32, 2, 3),
        input_sha256 = "11"^32,
        target_sha256 = "22"^32,
        compute_dtype = :fp32,
        loss_identity = :mean_squared_error,
    )
    for bad in (bad_shape, bad_dtype)
        err = captured_test_failure(() -> Kamerton._compute_place_staged_batch(owner, bad))
        @test err isa OptimizerError && err.code === :configuration_mismatch
    end
    @test probe.placements == 0
    @test isempty(owner._staged_batches)
    return nothing
end

function assert_pre_device_reset_lineage_and_staging_controls(backend)
    fixture = _train_test_fixture(:adamw32; seed = 61)
    probe = _CountingResetBackend(backend)
    owner = _train_load_owner(probe, fixture)
    probe.placements = probe.downloads = probe.compiles = probe.syncs = 0
    _assert_pre_device_staging_controls(owner, probe)

    coords = (Kamerton.OptimizerResetCoordinate(UInt64(0), UInt64(1)),)
    real_provider =
        Kamerton._InitializationResetMaterialProvider(fixture.cfg, fixture.init_rec)
    rec_provider = _NonValidatingResetMaterialProvider(real_provider, Ref(0))
    pre_dump =
        (; parameter_registry = fixture.params, state_and_ledger = fixture.state_and_ledger)
    ledger_payload = Kamerton._encode_neuron_reset_ledger(
        fixture.model,
        fixture.state_and_ledger.neuron_reset_generation_ledger,
    )
    _, good_auth = _train_reset_authorities(fixture, pre_dump, ledger_payload)
    wrong_seed =
        "0x" * string(fixture.init_rec.parameter_seed ⊻ UInt64(1); base = 16, pad = 16)
    bad_seed_auth = Kamerton.OptimizerResetAuthorityValues(
        configuration_identity = good_auth.configuration_identity,
        configuration_sha256 = good_auth.configuration_sha256,
        current_parameter_generation_id = good_auth.current_parameter_generation_id,
        parameter_seed_identity = wrong_seed,
        generation_ledger_sha256 = good_auth.generation_ledger_sha256,
        initialization_event_identity_sha256 = good_auth.initialization_event_identity_sha256,
        action_identity_sha256 = good_auth.action_identity_sha256,
        neuron_reset_prng_identity = good_auth.neuron_reset_prng_identity,
    )
    bad_init_auth = Kamerton.OptimizerResetAuthorityValues(
        configuration_identity = good_auth.configuration_identity,
        configuration_sha256 = good_auth.configuration_sha256,
        current_parameter_generation_id = good_auth.current_parameter_generation_id,
        parameter_seed_identity = good_auth.parameter_seed_identity,
        generation_ledger_sha256 = good_auth.generation_ledger_sha256,
        initialization_event_identity_sha256 = "f"^64,
        action_identity_sha256 = good_auth.action_identity_sha256,
        neuron_reset_prng_identity = good_auth.neuron_reset_prng_identity,
    )
    for bad_auth in (bad_seed_auth, bad_init_auth)
        err = captured_test_failure(
            () -> Kamerton.compute_train_reset_neurons!(
                owner,
                coords,
                bad_auth,
                rec_provider,
            ),
        )
        @test err isa OptimizerError && err.code === :invalid_phase_authority
    end
    @test probe.syncs == 0 &&
          probe.downloads == 0 &&
          probe.placements == 0 &&
          probe.compiles == 0 &&
          rec_provider.calls[] == 0
    @test owner.retired == false
    return nothing
end
