//! Closed reset-neurons admission, the reset-selection leaf, the post-reset generation and the
//! build-owned HIP route.

use std::collections::HashSet;
use std::error::Error;

use crate::engine::CubeClRuntimeRoute;

use super::parse_request;
use super::phase_authority::{ResetTransaction, post_reset_generation};
use super::request_test_support::{
    DIGEST, OPTIMIZER, PROTOCOL, RequestFixture, STATE, TENSORPACK, WORKLOAD, build_request,
};
use super::reset_request;
use super::runtime_adapter::require_compiled_route;

const MANDATORY_INPUTS: [(&str, (&str, &str)); 6] = [
    (
        "initialization_record",
        ("kamerton:initialization:1.0", "application/json"),
    ),
    ("optimizer_state", STATE),
    ("optimizer_state_tensorpack", TENSORPACK),
    ("parameters", TENSORPACK),
    ("neuron_reset_ledger", STATE),
    ("reset_selection", PROTOCOL),
];
const MANDATORY_OUTPUTS: [(&str, (&str, &str)); 5] = [
    ("next_optimizer_state", STATE),
    ("next_optimizer_state_tensorpack", TENSORPACK),
    ("next_parameters", TENSORPACK),
    ("next_neuron_reset_ledger", STATE),
    ("neuron_reset_event", PROTOCOL),
];

/// Declared roles, each with its exact contract and media type.
type Roles = Vec<(&'static str, (&'static str, &'static str))>;

/// One reset-neurons request with `inputs`, `outputs` and the optimizer and workload sections,
/// over two blocks of three intermediate units.
fn request(inputs: &Roles, outputs: &Roles, (optimizer, workload): (&str, &str)) -> String {
    let model = r#"{"block_count":2,"input_width":2,"intermediate_width":3,"model_width":2,"output_bias":true,"output_width":2,"rms_epsilon":9.999999974752427e-7}"#;
    build_request(
        RequestFixture {
            verb: "reset-neurons",
            request_id: "reset-1",
            model,
            optimizer,
            workload,
        },
        inputs,
        outputs,
    )
}

/// Returns whether one shape is admitted.
fn admitted(
    inputs: &Roles,
    outputs: &Roles,
    sections: (&str, &str),
) -> Result<bool, Box<dyn Error>> {
    let request = parse_request(request(inputs, outputs, sections).as_bytes())?;
    Ok(reset_request::admit(&request).is_ok())
}

#[test]
fn should_admit_only_the_closed_reset_shape_when_reset_neurons_is_requested()
-> Result<(), Box<dyn Error>> {
    // Given: the closed shape with and without each optional role, and shapes that each break one
    // rule: a missing, unknown, duplicated or mistyped input, a missing or extra output, a
    // workload, and no optimizer.
    let with = |extra: &[(&'static str, (&'static str, &'static str))]| {
        let mut inputs = MANDATORY_INPUTS.to_vec();
        inputs.extend_from_slice(extra);
        inputs
    };
    let outputs = MANDATORY_OUTPUTS.to_vec();
    let mut extra_output = outputs.clone();
    extra_output.push(("gradient_snapshot", TENSORPACK));
    let mut mistyped = MANDATORY_INPUTS.to_vec();
    mistyped[5] = ("reset_selection", TENSORPACK);
    let base = (OPTIMIZER, "null");
    let shapes: Vec<(Roles, Roles, (&str, &str))> = vec![
        (with(&[]), outputs.clone(), base),
        (
            with(&[("parameter_state_report", PROTOCOL)]),
            outputs.clone(),
            base,
        ),
        (
            with(&[("last_reset_event", PROTOCOL)]),
            outputs.clone(),
            base,
        ),
        (MANDATORY_INPUTS[..5].to_vec(), outputs.clone(), base),
        (
            with(&[("freeze_selection", PROTOCOL)]),
            outputs.clone(),
            base,
        ),
        (with(&[("parameters", TENSORPACK)]), outputs.clone(), base),
        (mistyped, outputs.clone(), base),
        (with(&[]), outputs[..4].to_vec(), base),
        (with(&[]), extra_output, base),
        (with(&[]), outputs.clone(), (OPTIMIZER, WORKLOAD)),
        (with(&[]), outputs, ("null", "null")),
    ];

    // When: each shape is admitted.
    let decisions = shapes
        .iter()
        .map(|(inputs, outputs, sections)| admitted(inputs, outputs, *sections))
        .collect::<Result<Vec<_>, _>>()?;

    // Then: only the closed shape, with either optional role, is admitted.
    let mut expected = vec![true; 3];
    expected.extend([false; 8]);
    assert_eq!(decisions, expected);
    Ok(())
}

#[test]
fn should_accept_only_canonical_ascending_coordinates_in_the_model_when_a_selection_is_parsed()
-> Result<(), Box<dyn Error>> {
    // Given: the admitted two-block model and leaves that are valid or break one leaf rule.
    let request = parse_request(
        request(
            &MANDATORY_INPUTS.to_vec(),
            &MANDATORY_OUTPUTS.to_vec(),
            (OPTIMIZER, "null"),
        )
        .as_bytes(),
    )?;
    let configuration = reset_request::admit(&request).map_err(|reason| reason.to_owned())?;
    let pair = |block: &str, index: &str| {
        format!(r#"{{"block_number":"{block}","intermediate_index":"{index}"}}"#)
    };
    let leaf = |items: &[String]| format!(r#"{{"selected_coordinates":[{}]}}"#, items.join(","));
    let leaves = [
        (leaf(&[pair("0", "2")]), Some(vec![(0, 2)])),
        (
            leaf(&[pair("0", "1"), pair("0", "2"), pair("1", "0")]),
            Some(vec![(0, 1), (0, 2), (1, 0)]),
        ),
        (leaf(&[]), None),
        (leaf(&[pair("1", "0"), pair("0", "1")]), None),
        (leaf(&[pair("0", "1"), pair("0", "1")]), None),
        (leaf(&[pair("2", "0")]), None),
        (leaf(&[pair("0", "3")]), None),
        (leaf(&[pair("01", "0")]), None),
        (leaf(&[pair("18446744073709551616", "0")]), None),
        (
            leaf(&[r#"{"block_number":0,"intermediate_index":"0"}"#.to_owned()]),
            None,
        ),
        (leaf(&[r#"{"block_number":"0"}"#.to_owned()]), None),
        (
            leaf(&[r#"{"block":"0","intermediate_index":"0"}"#.to_owned()]),
            None,
        ),
        (
            leaf(&[r#"{"block_number":"0","extra":"0","intermediate_index":"0"}"#.to_owned()]),
            None,
        ),
        (leaf(&[pair("0", "0")]).replace(':', ": "), None),
        (
            format!(r#"{{"annotation":null,{}"#, &leaf(&[pair("0", "0")])[1..]),
            None,
        ),
        (
            leaf(&[pair("0", "0")]).replace("selected_coordinates", "coordinates"),
            None,
        ),
        ("selected".to_owned(), None),
    ];

    // When: each leaf is parsed against the model.
    let parsed = leaves
        .iter()
        .map(|(text, _)| {
            reset_request::selection(text.as_bytes(), &configuration)
                .ok()
                .map(|coordinates| {
                    coordinates
                        .iter()
                        .map(|coordinate| {
                            (coordinate.block_number(), coordinate.intermediate_index())
                        })
                        .collect::<Vec<_>>()
                })
        })
        .collect::<Vec<_>>();

    // Then: only the canonical ascending in-model leaves parse, to exactly their coordinates.
    let expected = leaves
        .iter()
        .map(|(_, coordinates)| coordinates.clone())
        .collect::<Vec<_>>();
    assert_eq!(parsed, expected);
    Ok(())
}

#[test]
fn should_mint_the_same_post_generation_only_for_the_same_reset() -> Result<(), Box<dyn Error>> {
    // Given: one reset transaction and copies that each change one bound field.
    let base = ResetTransaction {
        configuration_sha256: DIGEST,
        source_generation: DIGEST,
        source_fingerprint: DIGEST,
        source_state: [b"descriptor", b"state", b"ledger"],
        initialization_record: b"record",
        coordinates: &[(0, 1)],
    };
    let other = "2".repeat(64);
    let changed = [
        ResetTransaction {
            configuration_sha256: &other,
            ..base
        },
        ResetTransaction {
            source_generation: &other,
            ..base
        },
        ResetTransaction {
            source_fingerprint: &other,
            ..base
        },
        ResetTransaction {
            source_state: [b"descriptos", b"state", b"ledger"],
            ..base
        },
        ResetTransaction {
            source_state: [b"descriptor", b"statf", b"ledger"],
            ..base
        },
        ResetTransaction {
            source_state: [b"descriptor", b"state", b"ledges"],
            ..base
        },
        ResetTransaction {
            initialization_record: b"recore",
            ..base
        },
        ResetTransaction {
            coordinates: &[(1, 0)],
            ..base
        },
        ResetTransaction {
            coordinates: &[(0, 1), (0, 2)],
            ..base
        },
        ResetTransaction {
            source_state: [b"descriptorstate", b"", b"ledger"],
            ..base
        },
    ];

    // When: each transaction mints its post-reset generation.
    let mint = |identity: &ResetTransaction<'_>| {
        post_reset_generation(identity)
            .map(|generation| generation.as_str().to_owned())
            .map_err(|failure| failure.message)
    };
    let minted = mint(&base)?;
    let mut generations = vec![minted.clone(), mint(&base)?];
    for identity in &changed {
        generations.push(mint(identity)?);
    }

    // Then: the same transaction mints the same generation and every change a distinct one.
    assert_eq!(generations[0], generations[1]);
    let distinct = generations.iter().collect::<HashSet<_>>();
    assert_eq!(distinct.len(), changed.len() + 1);
    Ok(())
}

#[test]
fn should_admit_only_runtime_routes_compiled_into_this_executable() {
    // Given: the sole shipped runtime route, HIP.
    let route = CubeClRuntimeRoute::HipAccelerator;

    // When: reset-neurons checks that route before any device work.
    let served = require_compiled_route(route).is_ok();

    // Then: the compiled routes are admitted; this is not a physical-device claim.
    assert_eq!(served, cfg!(feature = "hip"));
}
