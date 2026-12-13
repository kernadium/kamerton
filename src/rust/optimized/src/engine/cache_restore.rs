//! Restores engine-owned typed stores without calculating any forward value.

use super::cache_codec::{RecordMap, take_stats, take_tensor};
use super::content_identity::ContentIdentity;
use super::graph_state::BlockState;
use super::{CacheAuthority, Engine, EngineError, ForwardState};

pub(super) fn restore(
    engine: &Engine,
    records: &mut RecordMap,
    authority: &CacheAuthority<'_>,
) -> Result<ForwardState, EngineError> {
    let model = engine.model();
    let rows = engine
        .configuration
        .workload_configuration()
        .ok_or(EngineError::Authority)?
        .batch_size() as usize;
    let width = model.model_width() as usize;
    let input = take_tensor(
        records,
        "input",
        rows,
        model.input_width() as usize,
        engine.profile,
    )?;
    let mut streams = vec![take_tensor(
        records,
        "input_projection",
        rows,
        width,
        engine.profile,
    )?];
    let mut blocks = Vec::new();
    for index in 0..model.block_count() as usize {
        let prefix = format!("blocks.{index:08}.");
        blocks.push(restore_block(engine, records, &prefix, rows)?);
        streams.push(take_tensor(
            records,
            &format!("{prefix}residual"),
            rows,
            width,
            engine.profile,
        )?);
    }
    Ok(ForwardState {
        projection_contraction_route: super::ProjectionContractionRoute::AscendingK,
        generation: engine.parameters.registry.generation_id().to_owned(),
        batch_identity: authority.batch_identity.to_owned(),
        input_identity: ContentIdentity {
            byte_count: authority
                .original_input
                .byte_count()
                .parse()
                .map_err(|_| EngineError::Authority)?,
            sha256: authority.original_input.sha256().to_owned(),
        },
        input,
        streams,
        blocks,
        final_normalized: take_tensor(records, "final.normalized", rows, width, engine.profile)?,
        final_mean_square: take_stats(records, "final.mean_square", rows, false)?,
        final_reciprocal: take_stats(records, "final.inverse_rms", rows, true)?,
        output: take_tensor(
            records,
            "output",
            rows,
            model.output_width() as usize,
            engine.profile,
        )?,
    })
}

fn restore_block(
    engine: &Engine,
    records: &mut RecordMap,
    prefix: &str,
    rows: usize,
) -> Result<BlockState, EngineError> {
    let width = engine.model().model_width() as usize;
    let projected = engine.model().intermediate_width() as usize;
    Ok(BlockState {
        normalized: take_tensor(
            records,
            &format!("{prefix}normalized"),
            rows,
            width,
            engine.profile,
        )?,
        mean_square: take_stats(records, &format!("{prefix}mean_square"), rows, false)?,
        reciprocal: take_stats(records, &format!("{prefix}inverse_rms"), rows, true)?,
        up: take_tensor(
            records,
            &format!("{prefix}up_projection"),
            rows,
            projected,
            engine.profile,
        )?,
        gate: take_tensor(
            records,
            &format!("{prefix}gate_projection"),
            rows,
            projected,
            engine.profile,
        )?,
        gated: take_tensor(
            records,
            &format!("{prefix}gated_activation"),
            rows,
            projected,
            engine.profile,
        )?,
        down: take_tensor(
            records,
            &format!("{prefix}down_projection"),
            rows,
            width,
            engine.profile,
        )?,
    })
}
