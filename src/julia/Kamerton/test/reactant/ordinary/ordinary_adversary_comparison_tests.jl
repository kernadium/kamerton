if REACTANT_OPTIMIZER_TEST_BACKEND == "rocm"
    isdefined(@__MODULE__, :ordinary_adversary_apply_fixture) ||
        include("ordinary_phase_cli_test_support.jl")

    @testset "Should independently judge public adversary state when actual CLI graph gradients drive apply" begin
        # Given: authenticated initial1-adv state; not an isolated canonical-gradient experiment.
        fixture = ordinary_adversary_apply_fixture()
        # When: actual forward/cache-backward/apply executes twice through the shipping CLI.
        first = ordinary_source_bound_adversary_apply(fixture, "public-1-adv")
        first_graph_words = ordinary_graph_publication_words(first)
        first_state_words = Tuple(
            first.applied.outputs["next_$role"].bytes for
            role in Kamerton._RUNNER_UPDATE_STATE_ROLES
        )
        repeated = ordinary_source_bound_adversary_apply(fixture, "public-1-adv")
        graph = calibrated_graph_judge(
            ordinary_graph_publication_transports(first, "1-adv", "apply01"),
        )
        optimizer = only(calibrated_optimizer_judge((first.transport,)))
        # Then: exact own repeats and independent role outcomes retain their true scope.
        @test first_graph_words == ordinary_graph_publication_words(repeated)
        @test first_state_words == Tuple(
            repeated.applied.outputs["next_$role"].bytes for
            role in Kamerton._RUNNER_UPDATE_STATE_ROLES
        )
        @test first.source == repeated.source
        @test first.candidate.state_and_ledger.optimizer_state.cohort_ages.update_count ==
              UInt64(1)
        for result in (graph..., optimizer)
            assert_calibrated_comparison_pass(result)
        end
        println(
            "JULIA_PUBLIC_ADVERSARY_COMPARISONS ",
            String(
                Kamerton._canonical_json(
                    Dict(
                        "input_provenance" => "actual_source_bound_forward_cache_backward_gradient",
                        "graph" => graph,
                        "optimizer" => optimizer,
                        "source_commit" => first.source.commit,
                        "source_tree" => first.source.tree,
                        "artifact_directories" =>
                            [first.artifact_directory, repeated.artifact_directory],
                    ),
                ),
            ),
        )
    end

    @testset "Should independently judge public composed state when actual adversary train-step repeats" begin
        # Given: the same authored initial state, not a peer route's expected arrays.
        fixture = ordinary_adversary_apply_fixture()
        # When: each real train-step publishes its own seven outputs and producer report.
        first = ordinary_source_bound_adversary_train_step(fixture, "composed-1-adv")
        repeated = ordinary_source_bound_adversary_train_step(fixture, "composed-1-adv")
        forward = only(calibrated_graph_judge((first.forward_transport,)))
        backward = only(calibrated_graph_judge((first.backward_transport,)))
        optimizer = only(calibrated_optimizer_judge((first.optimizer_transport,)))
        # Then: own repeat, actual lineage and independently compared public roles hold.
        @test ordinary_train_step_publication_words(first.published) ==
              ordinary_train_step_publication_words(repeated.published)
        @test first.source == repeated.source
        @test write_tensor_pack(first.composed_records) ==
              write_tensor_pack(repeated.composed_records)
        @test first.candidate.state_and_ledger.optimizer_state.cohort_ages.update_count ==
              UInt64(1)
        for result in (forward, backward, optimizer)
            assert_calibrated_comparison_pass(result)
        end
        println(
            "JULIA_PUBLIC_ADVERSARY_TRAIN_STEP_COMPARISONS ",
            String(
                Kamerton._canonical_json(
                    Dict(
                        "forward" => forward,
                        "backward" => backward,
                        "optimizer" => optimizer,
                        "forward_required_roles" => first.forward_scope.required_roles,
                        "forward_published_roles" => first.forward_scope.published_roles,
                        "forward_unpublished_roles" =>
                            first.forward_scope.unpublished_roles,
                        "forward_observation" => "test-only same production result/cache; not a public export",
                        "source_commit" => first.source.commit,
                        "source_tree" => first.source.tree,
                        "artifact_directories" =>
                            [first.artifact_directory, repeated.artifact_directory],
                    ),
                ),
            ),
        )
    end
end
