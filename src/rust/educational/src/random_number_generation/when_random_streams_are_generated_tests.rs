//! Registered numeric stream and checked word-range contract tests.

mod when_a_random_stream_is_constructed {
    use rstest::rstest;

    use super::super::{RandomInputError, construct_stream};

    #[rstest]
    #[case::parameter_uniform_first(0x1000_0000_0000_0000)]
    #[case::parameter_uniform_last(0x1000_0000_11E1_A301)]
    #[case::parameter_normal_first(0x1800_0000_0000_0000)]
    #[case::parameter_normal_last(0x1800_0008_F0D1_80FF)]
    #[case::input_zero(0x2000_0000_0000_0000)]
    #[case::input_three(0x2000_0000_0000_0003)]
    #[case::input_four(0x2000_0000_0000_0004)]
    #[case::input_six(0x2000_0000_0000_0006)]
    #[case::target_zero(0x3000_0000_0000_0000)]
    #[case::target_one(0x3000_0000_0000_0001)]
    #[case::target_three(0x3000_0000_0000_0003)]
    #[case::target_four(0x3000_0000_0000_0004)]
    #[case::target_six(0x3000_0000_0000_0006)]
    #[case::neuron_reset_first(0x4000_0000_0000_0000)]
    #[case::neuron_reset_last(0x4FFF_FFFD_2D8C_BCFF)]
    #[case::case_generation_first(0x5000_0000_0000_0000)]
    #[case::case_generation_last(0x5000_0000_0000_0006)]
    fn should_retain_seed_and_identity_when_stream_id_is_assigned(#[case] stream_id: u64) {
        // Given: one assigned numeric stream identity and a nonzero seed.
        let seed = 0x0123_4567_89AB_CDEF;

        // When: the immutable stream is constructed.
        let observed = construct_stream(stream_id, seed);

        // Then: both exact values are retained behind the validated constructor.
        assert_eq!(
            observed.map(|stream| (stream.stream_id(), stream.seed())),
            Ok((stream_id, seed))
        );
    }

    #[rstest]
    #[case::outside_domains(0)]
    #[case::after_parameter_uniform(0x1000_0000_11E1_A302)]
    #[case::before_parameter_normal(0x17FF_FFFF_FFFF_FFFF)]
    #[case::after_parameter_normal(0x1800_0008_F0D1_8100)]
    #[case::unassigned_input_one(0x2000_0000_0000_0001)]
    #[case::unassigned_input_two(0x2000_0000_0000_0002)]
    #[case::unassigned_input_five(0x2000_0000_0000_0005)]
    #[case::unassigned_input_seven(0x2000_0000_0000_0007)]
    #[case::unassigned_target_two(0x3000_0000_0000_0002)]
    #[case::unassigned_target_five(0x3000_0000_0000_0005)]
    #[case::unassigned_target_seven(0x3000_0000_0000_0007)]
    #[case::after_neuron_reset(0x4FFF_FFFD_2D8C_BD00)]
    #[case::after_case_generation(0x5000_0000_0000_0007)]
    fn should_refuse_identity_when_stream_id_is_unassigned(#[case] stream_id: u64) {
        // Given: one unassigned numeric stream identity.

        // When: stream construction validates the closed registry.
        let observed = construct_stream(stream_id, 0);

        // Then: the exact identity is returned in the typed refusal.
        assert_eq!(
            observed,
            Err(RandomInputError::UnassignedStreamId { stream_id })
        );
    }
}

mod when_a_word_range_is_generated {
    use rstest::rstest;

    use super::super::{
        RandomInputError, construct_stream, decode_word_offset, generate_words, philox_word_at,
    };

    #[rstest]
    #[case::first_parameter_block(
        0x1000_0000_0000_0000,
        0,
        0,
        vec![0x587B_E05D, 0xCCEB_B3D7, 0x5DD6_29EF, 0xBECE_FE79]
    )]
    #[case::unaligned_cross_block(
        0x1000_0000_0000_0001,
        0x0123_4567_89AB_CDEF,
        7,
        vec![0xDE4F_61DA, 0xE89D_747C, 0x423C_7FD4, 0xF63C_DD80, 0xF52F_A462]
    )]
    #[case::low_counter_carry(
        0x1000_0000_0000_0001,
        0x0123_4567_89AB_CDEF,
        17_179_869_182,
        vec![
            0xE69F_948E,
            0x3000_B431,
            0x771A_C95C,
            0x566D_BAD2,
            0x0FAF_7B80,
            0x771E_F76A,
        ]
    )]
    fn should_match_frozen_words_when_registered_range_is_read(
        #[case] stream_id: u64,
        #[case] seed: u64,
        #[case] word_offset: u128,
        #[case] expected: Vec<u32>,
    ) {
        // Given: a registered parameter stream, seed, and checked address.
        let stream = construct_stream(stream_id, seed);
        let word_count =
            u128::try_from(expected.len()).map_err(|_| RandomInputError::OutputLengthOverflow);

        // When: the exact retained range is materialized.
        let observed = stream.and_then(|stream| {
            word_count.and_then(|word_count| generate_words(&stream, word_offset, word_count))
        });

        // Then: every random-access word matches the frozen cross-language vector.
        assert_eq!(observed, Ok(expected));
    }

    #[test]
    fn should_map_high_seed_and_counter_halves_when_block_is_addressed() {
        // Given: a registered stream with nonzero seed and high counter address.
        let stream = construct_stream(0x1000_0000_0000_0000, 0x0123_4567_89AB_CDEF);
        let word_offset = u128::from(0xDEAD_BEEF_CAFE_BABE_u64) * 4;

        // When: one complete Philox block is generated.
        let observed = stream.and_then(|stream| generate_words(&stream, word_offset, 4));

        // Then: the output pins both seed-key halves and high-counter words.
        assert_eq!(
            observed,
            Ok(vec![0x81C7_18F0, 0x3895_B068, 0xFE29_9B7F, 0x560A_3460])
        );
    }

    #[test]
    fn should_refuse_word_when_lane_is_outside_closed_domain() {
        // Given: a registered stream and the first lane after the Philox block.
        let stream = construct_stream(0x1000_0000_0000_0000, 0);

        // When: one tuple addresses the invalid lane.
        let observed = stream.and_then(|stream| philox_word_at(&stream, 0, 4));

        // Then: tuple validation returns the exact lane refusal.
        assert_eq!(observed, Err(RandomInputError::LaneOutOfRange { lane: 4 }));
    }

    #[test]
    fn should_decode_last_offset_when_word_address_is_largest_valid_value() {
        // Given: the largest word offset in the 66-bit domain.
        let word_offset = (1_u128 << 66) - 1;

        // When: the address is decoded into its Philox counter and lane.
        let observed = decode_word_offset(word_offset);

        // Then: both components are at their exact maximum.
        assert_eq!(observed, Ok((u64::MAX, 3)));
    }

    #[test]
    fn should_match_terminal_words_when_range_ends_at_domain_boundary() {
        // Given: a registered parameter stream and a two-word terminal range.
        let stream = construct_stream(0x1000_0000_0000_0000, 0);
        let word_offset = (1_u128 << 66) - 2;

        // When: the terminal range is generated.
        let observed = stream.and_then(|stream| generate_words(&stream, word_offset, 2));

        // Then: both retained boundary words match exactly.
        assert_eq!(observed, Ok(vec![0x41A3_3495, 0x3CA5_C064]));
    }

    #[rstest]
    #[case::addition_overflow(u128::MAX, 1, RandomInputError::WordRangeAdditionOverflow)]
    #[case::offset_out_of_range(1_u128 << 66, 0, RandomInputError::WordOffsetOutOfRange)]
    #[case::range_out_of_range(
        (1_u128 << 66) - 1,
        2,
        RandomInputError::WordRangeOutOfRange
    )]
    fn should_refuse_before_allocation_when_word_range_is_invalid(
        #[case] word_offset: u128,
        #[case] word_count: u128,
        #[case] expected: RandomInputError,
    ) {
        // Given: a registered stream and one invalid word range.
        let stream = construct_stream(0x1000_0000_0000_0000, 0);

        // When: range arithmetic is validated before reservation.
        let observed = stream.and_then(|stream| generate_words(&stream, word_offset, word_count));

        // Then: the exact range refusal is returned without partial output.
        assert_eq!(observed, Err(expected));
    }
}
