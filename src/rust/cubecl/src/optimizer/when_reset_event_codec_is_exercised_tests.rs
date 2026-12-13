//! rust_cubecl-owned current reset-event grammar and material-binding refusal tests.

use std::error::Error;

use kamerton_contracts::v1::{
    OptimizerResetAuthorityValues, OptimizerResetCoordinate, OptimizerResetEvent,
    OptimizerResetEventSlice, OptimizerResetEventValues, OptimizerResetMaterialRequest,
    OptimizerResetSelection, OptimizerResetSliceMaterial, OptimizerResetTensorAxis,
    OptimizerResetTensorMaterial, authenticate_optimizer_reset_material_result,
    encode_optimizer_reset_event,
};

use super::OptimizerResetMaterialResult;
use super::neuron_reset_prng_identity;
use super::reset_event_codec::decode_reset_event;

const SHA: [&str; 3] = [
    "1111111111111111111111111111111111111111111111111111111111111111",
    "2222222222222222222222222222222222222222222222222222222222222222",
    "3333333333333333333333333333333333333333333333333333333333333333",
];

/// Events covering one and several slices, with and without a policy, and wide decimals.
fn events() -> Result<Vec<OptimizerResetEvent>, Box<dyn Error>> {
    let slice = |block: u64, index: u64, cohort: u64, generation: u32| {
        let selection = OptimizerResetSelection::new(
            OptimizerResetCoordinate::new(block, index),
            cohort,
            generation,
        );
        OptimizerResetEventSlice::new(selection, SHA[0].into(), SHA[1].into(), SHA[2].into())
    };
    let values = |policy: Option<&'static str>, variant: &'static str| OptimizerResetEventValues {
        action_identity_sha256: SHA[0],
        initialization_event_identity_sha256: SHA[1],
        policy_identity_sha256: policy,
        parameter_seed: "0x0000000000000123",
        optimizer_variant_identifier: variant,
        pre_parameter_generation_id: SHA[2],
        post_parameter_generation_id: SHA[0],
        pre_generation_ledger_sha256: SHA[1],
        post_generation_ledger_sha256: SHA[2],
    };
    Ok(vec![
        OptimizerResetEvent::new(values(None, "adamw32"), vec![slice(1, 169, 531, 1)])?,
        OptimizerResetEvent::new(
            values(Some(SHA[2]), "hybrid_blockwise_adamw8bit"),
            vec![slice(0, 0, 0, 2), slice(0, 1, 10, 1)],
        )?,
        OptimizerResetEvent::new(
            values(None, "adamw32"),
            vec![slice(99_999_999, 2_147_483_646, 18_446_744_073, 30_023_997)],
        )?,
    ])
}

#[test]
fn should_round_trip_all_event_shapes_under_the_operative_identity() -> Result<(), Box<dyn Error>> {
    // Given: one and several slices, optional policy, and wide decimal coordinates.
    for event in events()? {
        // When: the engine-owned current codec serializes and admits each event.
        let encoded = encode_optimizer_reset_event(&event)?;
        let decoded = decode_reset_event(&encoded)?;
        // Then: every complete DTO survives; exact byte KATs also cover actual reset publication.
        assert_eq!(*decoded.representation(), event);
        assert_eq!(
            encode_optimizer_reset_event(decoded.representation())?,
            encoded
        );
    }
    Ok(())
}

/// Copies of one operative event, each breaking one decoding rule.
fn broken(text: &str, law: &str) -> Vec<String> {
    vec![
        text.replacen(law, "foreign_neuron_reset_prng_v1", 1),
        text.replacen(law, "unknown_neuron_reset_law_v1", 1),
        text.replacen(
            "cohort_bias_correction_freeze_reset_v1",
            "foreign_age_v1",
            1,
        ),
        text.replacen(
            "\"schema\":\"kamerton.neuron-reset-event/v1\"",
            "\"schema\":\"kamerton.neuron-reset-event/v2\"",
            1,
        ),
        text.replacen("\"block_number\":\"1\"", "\"block_number\":\"01\"", 1),
        text.replacen("\"adamw32\"", "\"adamw64\"", 1),
        text.replacen(
            "\"parameter_seed\":\"0x0000000000000123\"",
            "\"parameter_seed\":\"0x123\"",
            1,
        ),
        text.replacen(",\"schema\"", ", \"schema\"", 1),
        text.replacen("{\"action", "{\"annotation\":null,\"action", 1),
        format!("{text}\n"),
    ]
}

#[test]
fn should_decode_only_the_operative_identity_when_a_reset_event_is_read()
-> Result<(), Box<dyn Error>> {
    // Given: one event encoded under the current semantic identity and copies that break one rule
    // each: a rule fingerprint, an unknown law, the age law, the schema, a noncanonical
    // decimal, the variant, the seed, whitespace, an unknown member and a trailing newline.
    let events = events()?;
    let event = events.first().ok_or("event")?;
    let operative = String::from_utf8(encode_optimizer_reset_event(event)?)?;
    let copies = broken(&operative, neuron_reset_prng_identity()?);

    // When: each is decoded.
    let decoded = decode_reset_event(operative.as_bytes()).map_err(|error| format!("{error:?}"))?;
    let refused = copies
        .iter()
        .map(|copy| {
            decode_reset_event(copy.as_bytes())
                .err()
                .map(|error| format!("{error:?}"))
        })
        .collect::<Vec<_>>();

    // Then: the current event round-trips, and each copy is refused under its own rule;
    // a noncanonical decimal fails only the canonical round trip.
    assert_eq!(*decoded.representation(), *event);
    let reasons = [
        "reset event grammar",
        "reset event grammar",
        "reset event grammar",
        "reset event schema",
        "reset event is not canonical",
        "reset event optimizer variant",
        "reset event values",
        "reset event grammar",
        "reset event grammar",
        "reset event grammar",
    ];
    assert_eq!(refused.len(), reasons.len());
    for (refusal, reason) in refused.iter().zip(reasons) {
        let refusal = refusal.as_deref().ok_or(reason)?;
        assert!(refusal.contains(reason), "{refusal} is not {reason}");
    }
    assert!(copies.iter().all(|copy| copy != &operative));
    Ok(())
}

/// Request, provider fields, and omitted-slice count for one binding control.
type MaterialBindingCase = (OptimizerResetMaterialRequest, [String; 5], usize);

/// Provider results that each break one binding, with the request they answer.
fn results() -> Result<Vec<MaterialBindingCase>, Box<dyn Error>> {
    let law = neuron_reset_prng_identity()?;
    let authorities =
        |meaning: &'static str, identity: &'static str| OptimizerResetAuthorityValues {
            configuration_identity: identity,
            configuration_sha256: SHA[0],
            current_parameter_generation_id: SHA[1],
            parameter_seed_identity: "0x0000000000000123",
            generation_ledger_sha256: SHA[2],
            initialization_event_identity_sha256: SHA[2],
            action_identity_sha256: SHA[0],
            policy_identity_sha256: None,
            neuron_reset_prng_id: meaning,
        };
    let selection = vec![OptimizerResetSelection::new(
        OptimizerResetCoordinate::new(0, 1),
        1,
        1,
    )];
    let request = |values| OptimizerResetMaterialRequest::new(values, selection.clone());
    let valid = request(authorities(law, "kamerton:configuration:1.0"));
    let fields = |provider: &str, seed: &str, route: &str, lineage: &str| {
        [provider, seed, route, lineage, ""].map(str::to_owned)
    };
    let good = fields(
        "kamerton:reset-material-provider:1.0",
        "0x0000000000000123",
        "kamerton:prng:neuron-reset-weight-slices:1",
        SHA[2],
    );
    let mut cases = vec![(valid.clone(), good.clone(), 0)];
    for index in 0..4 {
        let mut wrong = good.clone();
        wrong[index] = "x".into();
        cases.push((valid.clone(), wrong, 0));
    }
    cases.push((valid.clone(), good.clone(), 1));
    cases.push((
        request(authorities(
            "foreign_neuron_reset_prng_v1",
            "kamerton:configuration:1.0",
        )),
        good.clone(),
        0,
    ));
    cases.push((request(authorities(law, "other")), good.clone(), 0));
    // Distinct semantic failures: a nominal unknown law and an absent identity, not old revisions.
    cases.push((
        request(authorities(
            "unknown_neuron_reset_law_v1",
            "kamerton:configuration:1.0",
        )),
        good.clone(),
        0,
    ));
    cases.push((
        request(authorities("", "kamerton:configuration:1.0")),
        good,
        0,
    ));
    Ok(cases)
}

#[test]
fn should_refuse_each_broken_material_binding_under_the_operative_identity()
-> Result<(), Box<dyn Error>> {
    // Given: one valid current request and independently broken provider, seed, route,
    // lineage, slice-count, contract and semantic-law bindings.
    let cases = results()?;
    let law = neuron_reset_prng_identity()?;

    // When: rust_cubecl authenticates each complete material response under the operative identity.
    let decisions = cases
        .iter()
        .map(|(request, fields, missing)| {
            let slices = || {
                request
                    .selections()
                    .iter()
                    .skip(*missing)
                    .map(|selection| {
                        let tensor = || {
                            OptimizerResetTensorMaterial::new(
                                "blocks.00000000.up_projection.weight".into(),
                                OptimizerResetTensorAxis::Row,
                                1,
                                1,
                                vec![0; 4],
                                SHA[0].into(),
                            )
                        };
                        OptimizerResetSliceMaterial::new(
                            selection.clone(),
                            tensor(),
                            tensor(),
                            tensor(),
                        )
                    })
                    .collect::<Vec<_>>()
            };
            let mine = OptimizerResetMaterialResult::new(
                request.clone(),
                fields[0].clone(),
                fields[1].clone(),
                fields[2].clone(),
                fields[3].clone(),
                slices(),
            );
            authenticate_optimizer_reset_material_result(request, mine, law).is_ok()
        })
        .collect::<Vec<_>>();

    // Then: only the intact current-format response is accepted.
    let expected = (0..decisions.len())
        .map(|index| index == 0)
        .collect::<Vec<_>>();
    assert_eq!(decisions, expected);
    Ok(())
}
