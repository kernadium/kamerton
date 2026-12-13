//! rust_burn's exact cached primitive outputs, derived from admitted model and batch extents.

use kamerton_configuration::ModelConfiguration;
use kamerton_contracts::v1::ElementDataType;

pub(super) struct Slot {
    pub(super) name: String,
    pub(super) dtype: ElementDataType,
    pub(super) shape: Vec<u64>,
}

pub(super) fn record_count(model: &ModelConfiguration) -> Option<usize> {
    // One source input + two input projection records; 22 per block; 11 final RMS +
    // two output projection records; optional five stored bias/head records.
    usize::try_from(model.block_count())
        .ok()?
        .checked_mul(22)?
        .checked_add(16)?
        .checked_add(if model.output_bias() { 5 } else { 0 })
}

pub(super) fn slots(model: &ModelConfiguration, batch: u64, storage: ElementDataType) -> Vec<Slot> {
    let width = model.model_width() as u64;
    let hidden = model.intermediate_width() as u64;
    let input = model.input_width() as u64;
    let output = model.output_width() as u64;
    let mut slots = vec![slot(
        "input_tensor",
        ElementDataType::BFloat16,
        vec![batch, input],
    )];
    project(&mut slots, "input_projection", batch, width, input);
    for block in 0..model.block_count() {
        let prefix = format!("blocks.{block:08}");
        normalization(&mut slots, &format!("{prefix}.normalization"), batch, width);
        for name in ["up_projection", "gate_projection"] {
            project(
                &mut slots,
                &format!("{prefix}.{name}"),
                batch,
                hidden,
                width,
            );
        }
        slots.push(slot(
            &format!("{prefix}.gated_activation"),
            ElementDataType::BFloat16,
            vec![batch, hidden],
        ));
        project(
            &mut slots,
            &format!("{prefix}.down_projection"),
            batch,
            width,
            hidden,
        );
        for name in [
            "wide_residual_stream",
            "wide_down_projection",
            "wide_residual_output",
        ] {
            slots.push(slot(
                &format!("{prefix}.{name}"),
                ElementDataType::Binary32,
                vec![batch, width],
            ));
        }
        slots.push(slot(
            &format!("{prefix}.next_residual_stream"),
            ElementDataType::BFloat16,
            vec![batch, width],
        ));
    }
    normalization(&mut slots, "final_normalization", batch, width);
    project(&mut slots, "output_projection", batch, output, width);
    if model.output_bias()
        && let Some(slot) = slots.last_mut()
    {
        slot.dtype = ElementDataType::Binary32;
    }
    if model.output_bias() {
        output_bias(&mut slots, batch, output);
    }
    for slot in &mut slots {
        if slot.dtype == ElementDataType::BFloat16 {
            slot.dtype = storage;
        }
    }
    slots
}

fn slot(name: &str, dtype: ElementDataType, shape: Vec<u64>) -> Slot {
    Slot {
        name: name.to_owned(),
        dtype,
        shape,
    }
}

fn project(slots: &mut Vec<Slot>, name: &str, batch: u64, rows: u64, columns: u64) {
    slots.push(slot(
        &format!("{name}.compute_weight"),
        ElementDataType::BFloat16,
        vec![rows, columns],
    ));
    slots.push(slot(name, ElementDataType::BFloat16, vec![batch, rows]));
}

fn normalization(slots: &mut Vec<Slot>, prefix: &str, batch: u64, width: u64) {
    for (name, dtype) in [
        ("compute_scale", ElementDataType::BFloat16),
        ("compute_scale_wide", ElementDataType::Binary32),
    ] {
        slots.push(slot(&format!("{prefix}.{name}"), dtype, vec![width]));
    }
    for name in ["wide_input", "squared", "scaled", "normalized_wide"] {
        slots.push(slot(
            &format!("{prefix}.{name}"),
            ElementDataType::Binary32,
            vec![batch, width],
        ));
    }
    for name in ["mean_square", "shifted", "root", "inverse_root_mean_square"] {
        slots.push(slot(
            &format!("{prefix}.{name}"),
            ElementDataType::Binary32,
            vec![batch, 1],
        ));
    }
    slots.push(slot(
        &format!("{prefix}.normalized"),
        ElementDataType::BFloat16,
        vec![batch, width],
    ));
}
fn output_bias(slots: &mut Vec<Slot>, batch: u64, output: u64) {
    for (name, dtype) in [
        ("compute_bias", ElementDataType::BFloat16),
        ("compute_bias_wide", ElementDataType::Binary32),
    ] {
        slots.push(slot(
            &format!("output_projection.{name}"),
            dtype,
            vec![output],
        ));
    }
    for name in ["wide_projection", "wide_prediction"] {
        slots.push(slot(
            &format!("output_projection.{name}"),
            ElementDataType::Binary32,
            vec![batch, output],
        ));
    }
    slots.push(slot(
        "output",
        ElementDataType::BFloat16,
        vec![batch, output],
    ));
}
