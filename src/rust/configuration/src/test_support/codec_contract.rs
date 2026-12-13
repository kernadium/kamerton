//! One executable closed-record codec contract instantiated at each public consumer facade.

/// Instantiates the unchanged oracle/golden rows against the caller's actual admission function.
///
/// Shared row attributes keep the same named cases at every facade without copied mutation logic.
#[macro_export]
macro_rules! configuration_codec_contract_tests {
    ($admit:path, $digest:path) => {
        #[rstest]
        #[case::oracle_training($crate::test_support::golden_configuration::ORACLE_TRAINING, Some($crate::OptimizerVariant::AdamW32))]
        #[case::oracle_graph_only($crate::test_support::golden_configuration::ORACLE_GRAPH_ONLY, None)]
        #[case::golden_adversarial($crate::test_support::golden_configuration::ADVERSARIAL, Some($crate::OptimizerVariant::AdamW32))]
        #[case::golden_adamw32_mse($crate::test_support::golden_configuration::ADAMW32_MSE, Some($crate::OptimizerVariant::AdamW32))]
        #[case::golden_adamw32_cross_entropy($crate::test_support::golden_configuration::ADAMW32_CROSS_ENTROPY, Some($crate::OptimizerVariant::AdamW32))]
        #[case::golden_hybrid_cross_entropy(
            $crate::test_support::golden_configuration::HYBRID_CROSS_ENTROPY,
            Some($crate::OptimizerVariant::HybridBlockwiseAdamW8Bit)
        )]
        #[case::golden_benign_mse($crate::test_support::golden_configuration::BENIGN_MSE, None)]
        #[case::golden_benign_cross_entropy($crate::test_support::golden_configuration::BENIGN_CROSS_ENTROPY, None)]
        fn should_admit_and_reserialize_exact_bytes_when_namespace_optimizer_section_is_written(
            #[case] payload: &str,
            #[case] variant: Option<$crate::OptimizerVariant>,
        ) {
            // Given: one oracle or golden payload whose identity was fixed outside this codec.
            let bytes = payload.as_bytes();
            // When: the codec admits the exact bytes.
            let observed =
                $admit(bytes, bytes.len() as u64, &$digest(bytes)).map(
                    |admitted| {
                        (
                            admitted
                                .optimizer_configuration()
                                .map($crate::OptimizerConfiguration::optimizer_variant),
                            admitted.serialize(),
                        )
                    },
                );
            // Then: the branch is typed exactly and serialization reproduces the identical bytes.
            assert_eq!(observed, Ok((variant, Ok(bytes.to_vec()))));
        }

        #[rstest]
        #[case::unexpected_graph_only_object(
            $crate::test_support::golden_configuration::ORACLE_GRAPH_ONLY,
            "\"optimizer_configuration\":null",
            "\"optimizer_configuration\":{\"unknown_kind\":\"graph_only_a\"}"
        )]
        #[case::unexpected_training_kind(
            $crate::test_support::golden_configuration::ORACLE_TRAINING,
            "\"beta_two\":0.9990000128746033,",
            "\"beta_two\":0.9990000128746033,\"unknown_kind\":\"training_a\","
        )]
        #[case::empty_optimizer_object(
            $crate::test_support::golden_configuration::ORACLE_GRAPH_ONLY,
            "\"optimizer_configuration\":null",
            "\"optimizer_configuration\":{}"
        )]
        #[case::incomplete_training_branch($crate::test_support::golden_configuration::ORACLE_TRAINING, "\"beta_one\":0.8999999761581421,", "")]
        #[case::unknown_model_field(
            $crate::test_support::golden_configuration::ORACLE_TRAINING,
            "\"rms_epsilon\":9.5367431640625e-7}",
            "\"rms_epsilon\":9.5367431640625e-7,\"unknown\":0}"
        )]
        #[case::seed_is_not_a_model_field(
            $crate::test_support::golden_configuration::ORACLE_TRAINING,
            "\"output_width\":7,",
            "\"output_width\":7,\"parameter_seed\":\"0x0000000000000123\","
        )]
        #[case::loss_is_not_a_model_field(
            $crate::test_support::golden_configuration::ORACLE_TRAINING,
            "\"intermediate_width\":11,",
            "\"intermediate_width\":11,\"loss_identity\":\"softmax_cross_entropy\","
        )]
        #[case::batch_is_not_a_model_field(
            $crate::test_support::golden_configuration::ORACLE_TRAINING,
            "\"model_configuration\":{",
            "\"model_configuration\":{\"batch_size\":4,"
        )]
        #[case::workload_branch_is_required(
            $crate::test_support::golden_configuration::ORACLE_TRAINING,
            ",\"workload_configuration\":{\"batch_size\":4,\"loss_identity\":\"softmax_cross_entropy\"}",
            ""
        )]
        #[case::nullable_loss_field_is_required(
            $crate::test_support::golden_configuration::ORACLE_TRAINING,
            ",\"loss_identity\":\"softmax_cross_entropy\"",
            ""
        )]
        #[case::workload_is_closed($crate::test_support::golden_configuration::ORACLE_TRAINING, "\"batch_size\":4,", "\"batch_size\":4,\"extra\":0,")]
        #[case::positive_workload_batch($crate::test_support::golden_configuration::ORACLE_TRAINING, "\"batch_size\":4,", "\"batch_size\":0,")]
        fn should_reject_payload_when_oracle_closed_record_is_violated(
            #[case] payload: &str,
            #[case] before: &str,
            #[case] after: &str,
        ) {
            // Given: one .NET oracle mutation, authenticated at its own exact identity.
            assert!(payload.contains(before));
            let mutated = payload.replacen(before, after, 1).into_bytes();
            let digest = $digest(&mutated);
            // When: the codec admits the mutated bytes.
            let observed = $admit(&mutated, mutated.len() as u64, &digest);
            // Then: the closed graph-only/training record refuses it.
            assert!(observed.is_err());
        }
    };
}
