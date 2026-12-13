function diagnostic_neuron_statistics_kat_rows()
    return (
        (
            "D-KAT-001-neuron-activation-statistics",
            :per_neuron,
            0,
            0,
            "activation_statistics",
            (
                0x3ff5555555555555,
                0x3ff3f49c0b9ad4dc,
                0x0000000000000000,
                0x4008000000000000,
            ),
        ),
        (
            "D-KAT-002-neuron-gradient-statistics",
            :per_neuron,
            0,
            0,
            "gradient_statistics",
            (0x3fd5555555555555, 0x3ffb31dc7ec2ea9e, 0x4008000000000000),
        ),
        (
            "D-KAT-003-neuron-zero-fraction",
            :per_neuron,
            0,
            0,
            "zero_fraction",
            (0x3fd5555555555555,),
        ),
        (
            "D-KAT-004-neuron-near-zero-fraction",
            :per_neuron,
            0,
            0,
            "near_zero_fraction",
            (0x3fd5555555555555,),
        ),
    )
end

function diagnostic_assert_numeric_kats(inspection, rows)
    @testset "Should match formula bits [$case_id] when row is evaluated" for (
            case_id,
            level,
            primary,
            member,
            suffix,
            expected,
        ) in rows
        # Given: one stable formula-row identity and its independently fixed bit image
        metric = diagnostic_metric(inspection, level, primary, member, suffix)

        # When: the raw binary64 images are read without decimal conversion
        actual = diagnostic_bits(metric)

        # Then: the row remains byte-exact under its stable D-KAT identity
        @test actual == expected
    end
    return nothing
end

function diagnostic_assert_neuron_formula_kats(inspection, correlation_bits)
    rows = (
        diagnostic_neuron_statistics_kat_rows()...,
        (
            "D-KAT-005-neuron-contribution-score",
            :per_neuron,
            0,
            0,
            "contribution_score",
            (0x401aaaaaaaaaaaaa,),
        ),
        (
            "D-KAT-006-neuron-error-correlation",
            :per_neuron,
            0,
            0,
            "error_correlation_score",
            (correlation_bits,),
        ),
        (
            "D-KAT-007-neuron-gate-open",
            :per_neuron,
            0,
            0,
            "gate_open_rate",
            (0x3ff0000000000000, 0x3fefffa0cb346f89),
        ),
        (
            "D-KAT-008-neuron-closed-gate",
            :per_neuron,
            0,
            1,
            "gate_open_rate",
            (0x0000000000000000, 0x3f07cd32e41dd960),
        ),
        (
            "D-KAT-009-neuron-zero-error-correlation",
            :per_neuron,
            0,
            1,
            "error_correlation_score",
            (0x0000000000000000,),
        ),
    )
    return diagnostic_assert_numeric_kats(inspection, rows)
end

function diagnostic_assert_weight_formula_kats(inspection)
    rows = (
        (
            "D-KAT-010-weight-absolute-mean",
            :per_weight_block,
            0,
            0,
            "absolute_mean",
            (0x3f9c000000000000, 0x3f90000000000000),
        ),
        (
            "D-KAT-011-weight-absolute-max",
            :per_weight_block,
            0,
            0,
            "absolute_max",
            (0x4010000000000000, 0x4008000000000000),
        ),
        (
            "D-KAT-012-weight-update-ratio",
            :per_weight_block,
            0,
            0,
            "update_to_weight_ratio",
            (0x3f64000000000000, 0x3fb6db6db6d7d69d),
        ),
        (
            "D-KAT-013-weight-moment-norms",
            :per_weight_block,
            0,
            0,
            "moment_norms",
            (0x4008000000000000, 0x4010000000000000),
        ),
        (
            "D-KAT-014-weight-quantization-error",
            :per_weight_block,
            0,
            0,
            "quantization_error",
            (0x3f01111555554f14,),
        ),
    )
    return diagnostic_assert_numeric_kats(inspection, rows)
end

function diagnostic_assert_layer_formula_kats(inspection)
    rows = (
        (
            "D-KAT-015-layer-activation-norm",
            :per_layer,
            0,
            nothing,
            "activation_norm",
            (0x4000547666079ba7,),
        ),
        (
            "D-KAT-016-layer-gradient-norm",
            :per_layer,
            0,
            nothing,
            "gradient_norm",
            (0x4010547666079ba7,),
        ),
        (
            "D-KAT-017-layer-weight-norm",
            :per_layer,
            0,
            nothing,
            "weight_norm",
            (0x401c48c6001f0ac0,),
        ),
        (
            "D-KAT-018-layer-update-norm",
            :per_layer,
            0,
            nothing,
            "update_norm",
            (0x3fd0000000000000,),
        ),
        (
            "D-KAT-019-output-activation-norm",
            :per_layer,
            1,
            nothing,
            "activation_norm",
            (0x3ff0000000000000,),
        ),
        (
            "D-KAT-020-output-gradient-norm",
            :per_layer,
            1,
            nothing,
            "gradient_norm",
            (0x4000000000000000,),
        ),
        (
            "D-KAT-021-output-weight-norm",
            :per_layer,
            1,
            nothing,
            "weight_norm",
            (0x4001e3779b97f4a8,),
        ),
        (
            "D-KAT-022-output-update-norm",
            :per_layer,
            1,
            nothing,
            "update_norm",
            (0x3fd0000000000000,),
        ),
    )
    return diagnostic_assert_numeric_kats(inspection, rows)
end

function diagnostic_assert_count_kats(inspection, high_error_count)
    rows = (
        ("D-KAT-023-layer-dead-count", 0, "dead_neuron_count", 1),
        (
            "D-KAT-024-layer-high-error-count",
            0,
            "high_error_neuron_count",
            high_error_count,
        ),
        ("D-KAT-025-layer-saturation-count", 0, "saturation_count", 2),
        ("D-KAT-026-output-dead-count", 1, "dead_neuron_count", 0),
        ("D-KAT-027-output-high-error-count", 1, "high_error_neuron_count", 0),
        ("D-KAT-028-output-saturation-count", 1, "saturation_count", 0),
    )
    @testset "Should match formula count [$case_id] when row is evaluated" for (
            case_id,
            layer,
            suffix,
            expected,
        ) in rows
        # Given: one stable count-row identity and its exact unsigned answer
        metric = diagnostic_metric(inspection, :per_layer, layer, nothing, suffix)

        # When: the unsigned payload is read from the raw result union
        actual = diagnostic_count(metric)

        # Then: the row remains exact under its stable D-KAT identity
        @test actual == expected
    end
    return nothing
end

function diagnostic_assert_provenance_kats(inspection)
    rows = (
        ("D-KAT-029-engine-provenance", "absolute_mean", "a"^64),
        ("D-KAT-030-optimizer-provenance", "moment_norms", "b"^64),
        (
            "D-KAT-031-joint-update-provenance",
            "update_to_weight_ratio",
            inspection.snapshot_identity_sha256,
        ),
        (
            "D-KAT-032-joint-q8-provenance",
            "quantization_error",
            inspection.snapshot_identity_sha256,
        ),
    )
    @testset "Should bind formula provenance [$case_id] when row is evaluated" for (
            case_id,
            suffix,
            expected,
        ) in rows
        # Given: one stable provenance-row identity and its authenticated source identity
        metric = diagnostic_metric(inspection, :per_weight_block, 0, 0, suffix)

        # When: the formula provenance identity is read
        actual = metric.provenance.identity_sha256

        # Then: the correct engine, optimizer, or joint snapshot remains bound
        @test actual == expected
    end
    return nothing
end

function diagnostic_assert_formula_kat(inspection, correlation_bits, high_error_count)
    @testset "Should retain complete registry [D-KAT-000] when fixture is inspected" begin
        # Given: one complete inspection built from the frozen formula fixture

        # When: its emitted metric inventory is counted
        metric_count = length(inspection.metrics)

        # Then: every registered formula row is present
        @test metric_count == 138
    end
    diagnostic_assert_neuron_formula_kats(inspection, correlation_bits)
    diagnostic_assert_weight_formula_kats(inspection)
    diagnostic_assert_layer_formula_kats(inspection)
    diagnostic_assert_count_kats(inspection, high_error_count)
    diagnostic_assert_provenance_kats(inspection)
    return nothing
end
