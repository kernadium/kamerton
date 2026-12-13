//! Authentication and observable joins only: no TOL admission, thresholds or result projection.

use kamerton_contracts::v1::ProtocolJsonValue;
use kamerton_cryptography::sha256_hex;
use kamerton_tensorpack::TensorRecord;

use super::operation_failure::OperationFailure;
use super::selftest_case::{self, RetainedArtifact, artifact};
use super::selftest_execution::Observation;
use super::selftest_fixture::{FixtureInventory, array, field, json, text};

#[cfg(all(test, feature = "hip"))]
#[path = "selftest_assets/when_comparison_assets_are_joined_tests.rs"]
mod when_comparison_assets_are_joined_tests;

pub(super) struct NumericalMaterial {
    // Graph: two expected phase packs; optimizer: four expected members per apply.
    pub(super) expected: Vec<RetainedArtifact>,
    pub(super) tolerances: Vec<RetainedArtifact>,
}

pub(super) fn load(
    inventory: &FixtureInventory,
    declaration: &ProtocolJsonValue,
    input: &ProtocolJsonValue,
) -> Result<Option<NumericalMaterial>, OperationFailure> {
    match text(field(declaration, "purpose")?)? {
        "graph_case1a_forward_backward" => graph(inventory, declaration, input).map(Some),
        "optimizer_apply_kat" => optimizer(inventory, declaration, input).map(Some),
        _ => Ok(None),
    }
}

fn graph(
    inventory: &FixtureInventory,
    declaration: &ProtocolJsonValue,
    input: &ProtocolJsonValue,
) -> Result<NumericalMaterial, OperationFailure> {
    let references = array(field(input, "source_case_manifests")?)?;
    if references.len() != 1 {
        return Err(OperationFailure::io(
            "graph comparison manifest closure differs",
        ));
    }
    let manifest = json(inventory.reference_bytes(&references[0])?)?;
    let entries = array(field(field(declaration, "comparison")?, "comparisons")?)?;
    let mut material = NumericalMaterial {
        expected: Vec::new(),
        tolerances: Vec::new(),
    };
    for phase in ["forward", "backward"] {
        let expected =
            RetainedArtifact::load(inventory, &manifest, &format!("phase01_expected_{phase}"))?;
        let tolerance =
            RetainedArtifact::load(inventory, &manifest, &format!("phase01_{phase}_tolerance"))?;
        let phase_id = format!("canonical_{phase}_v1");
        let selected = entries
            .iter()
            .filter(|entry| {
                field(entry, "phase")
                    .and_then(text)
                    .is_ok_and(|value| value == phase_id)
            })
            .collect::<Vec<_>>();
        if selected.is_empty() {
            return Err(OperationFailure::io("graph comparison phase is absent"));
        }
        require_tolerance(
            &tolerance,
            &selected,
            &inventory.original_tolerance_decision,
        )?;
        for entry in selected {
            require_identity(field(entry, "expected_pack_identity")?, &expected, true)?;
        }
        material.expected.push(expected);
        material.tolerances.push(tolerance);
    }
    Ok(material)
}

fn optimizer(
    inventory: &FixtureInventory,
    declaration: &ProtocolJsonValue,
    input: &ProtocolJsonValue,
) -> Result<NumericalMaterial, OperationFailure> {
    let references = array(field(input, "source_case_manifests")?)?;
    let variants = array(field(field(declaration, "comparison")?, "variants")?)?;
    if references.len() != 2 || variants.len() != 2 {
        return Err(OperationFailure::io(
            "optimizer comparison variant closure differs",
        ));
    }
    let mut material = NumericalMaterial {
        expected: Vec::new(),
        tolerances: Vec::new(),
    };
    for (reference, variant) in references.iter().zip(variants) {
        if reference != field(variant, "source_case_manifest")? {
            return Err(OperationFailure::io(
                "optimizer comparison source manifest differs",
            ));
        }
        let manifest = json(inventory.reference_bytes(reference)?)?;
        for step in array(field(variant, "steps")?)? {
            optimizer_step(inventory, &manifest, step, &mut material)?;
        }
    }
    Ok(material)
}

fn optimizer_step(
    inventory: &FixtureInventory,
    manifest: &ProtocolJsonValue,
    step: &ProtocolJsonValue,
    material: &mut NumericalMaterial,
) -> Result<(), OperationFailure> {
    let index = text(field(step, "apply_index")?)?
        .parse::<u64>()
        .map_err(OperationFailure::io)?;
    let mut members = Vec::new();
    for role in [
        "parameters",
        "optimizer_state",
        "optimizer_state_tensorpack",
        "neuron_reset_ledger",
    ] {
        let source_role = format!("apply{index:02}_next_{role}");
        if artifact(manifest, &source_role)? != field(field(step, "expected_state")?, role)? {
            return Err(OperationFailure::io(
                "optimizer expected-state reference differs",
            ));
        }
        members.push(RetainedArtifact::load(inventory, manifest, &source_role)?);
    }
    let tolerance = RetainedArtifact::load(
        inventory,
        manifest,
        &format!("apply{index:02}_optimizer_tolerance"),
    )?;
    let mut entries = Vec::new();
    for group in array(field(step, "groups")?)? {
        let member = if text(field(group, "group")?)? == "master_parameters" {
            &members[0]
        } else {
            &members[2]
        };
        for entry in array(field(group, "comparisons")?)? {
            require_identity(field(entry, "expected_pack_identity")?, member, true)?;
            entries.push(entry);
        }
    }
    require_tolerance(&tolerance, &entries, &inventory.original_tolerance_decision)?;
    material.expected.extend(members);
    material.tolerances.push(tolerance);
    Ok(())
}

fn require_tolerance(
    tolerance: &RetainedArtifact,
    comparisons: &[&ProtocolJsonValue],
    original_decision: &ProtocolJsonValue,
) -> Result<(), OperationFailure> {
    for comparison in comparisons {
        require_identity(
            field(comparison, "tolerance_asset_identity")?,
            tolerance,
            false,
        )?;
        let decision = field(comparison, "tolerance_decision")?;
        if decision != original_decision {
            return Err(OperationFailure::io(
                "retained tolerance asset-generation decision binding differs",
            ));
        }
    }
    // Payload bytes remain raw authenticated evidence. The protocol parser intentionally cannot
    // parse TOL's wider binary64-number grammar. This declaration join does NOT parse/admit the
    // payload/schema/catalog, resolve open requirements or derive any numerical limit.
    Ok(())
}

fn require_identity(
    identity: &ProtocolJsonValue,
    artifact: &RetainedArtifact,
    media_type: bool,
) -> Result<(), OperationFailure> {
    let reference = artifact.reference();
    if text(field(identity, "contract_id")?)? != reference.contract_id()
        || text(field(identity, "byte_count")?)? != reference.byte_count()
        || text(field(identity, "sha256")?)? != reference.sha256()
        || (media_type && text(field(identity, "media_type")?)? != reference.media_type())
    {
        return Err(OperationFailure::io(
            "comparison content identity differs from retained bytes",
        ));
    }
    Ok(())
}

pub(super) fn require_observable_join(
    material: Option<&NumericalMaterial>,
    observation: &Observation,
) -> Result<(), OperationFailure> {
    match (material, observation) {
        (None, Observation::ExactBytes { .. }) => Ok(()),
        (Some(material), Observation::Graph(graph))
            if material.expected.len() == 2 && material.tolerances.len() == 2 =>
        {
            require_inventory(&material.expected[0].bytes, &graph.forward)?;
            require_inventory(&material.expected[1].bytes, &graph.backward)
        }
        (Some(material), Observation::Optimizer(applies)) => {
            require_optimizer_join(material, applies)
        }
        _ => Err(OperationFailure::io(
            "numerical comparison material closure differs",
        )),
    }
}

fn require_optimizer_join(
    material: &NumericalMaterial,
    applies: &[super::selftest_optimizer::OptimizerApplyExecution],
) -> Result<(), OperationFailure> {
    if material.expected.len() != 32 || material.tolerances.len() != 8 || applies.len() != 8 {
        return Err(OperationFailure::io(
            "optimizer comparison material closure differs",
        ));
    }
    for (index, apply) in applies.iter().enumerate() {
        for member in [0, 2] {
            let bytes = &apply.members[member];
            let records = selftest_case::records(bytes, &sha256_hex(bytes))?;
            require_inventory(&material.expected[4 * index + member].bytes, &records)?;
        }
    }
    Ok(())
}

fn require_inventory(expected: &[u8], observed: &[TensorRecord]) -> Result<(), OperationFailure> {
    let expected = selftest_case::records(expected, &sha256_hex(expected))?;
    let inventory = |records: &[TensorRecord]| {
        let mut values = records
            .iter()
            .map(|record| {
                (
                    record.name().as_str().to_owned(),
                    record.dimensions().to_vec(),
                    record.data_type().identifier(),
                )
            })
            .collect::<Vec<_>>();
        values.sort();
        values
    };
    if inventory(&expected) != inventory(observed) {
        return Err(OperationFailure::failed(
            "observed numerical tensor inventory differs",
        ));
    }
    Ok(())
}
