//! One fixed-shape prediction's private typed stores, never retained activation authority.

use super::super::{Engine, EngineError, LogicalTensor, forward, logical_tensor, normalization};

pub(super) struct PredictionWorkspace {
    stream_a: LogicalTensor,
    stream_b: LogicalTensor,
    normalized_or_down: LogicalTensor,
    up_or_gated: LogicalTensor,
    gate: LogicalTensor,
    pub(super) output: LogicalTensor,
    wide: Vec<f32>,
    statistics: normalization::ForwardStatistics,
}

impl PredictionWorkspace {
    pub(super) fn new(engine: &Engine) -> Result<Self, EngineError> {
        let rows = usize::try_from(
            engine
                .configuration
                .workload_configuration()
                .ok_or(EngineError::Shape)?
                .batch_size(),
        )
        .map_err(|_| EngineError::Shape)?;
        let model = engine.model();
        let width = model.model_width() as usize;
        let intermediate = model.intermediate_width() as usize;
        let output = model.output_width() as usize;
        let wide_count = rows
            .checked_mul(width.max(intermediate).max(output))
            .ok_or(EngineError::Shape)?;
        Ok(Self {
            stream_a: LogicalTensor::zeros(rows, width, engine.profile)?,
            stream_b: LogicalTensor::zeros(rows, width, engine.profile)?,
            normalized_or_down: LogicalTensor::zeros(rows, width, engine.profile)?,
            up_or_gated: LogicalTensor::zeros(rows, intermediate, engine.profile)?,
            gate: LogicalTensor::zeros(rows, intermediate, engine.profile)?,
            output: LogicalTensor::zeros(rows, output, engine.profile)?,
            wide: logical_tensor::allocate_values(wide_count, 0.0)?,
            statistics: normalization::ForwardStatistics::new(rows)?,
        })
    }

    pub(super) fn evaluate(
        engine: &Engine,
        input: &LogicalTensor,
        workspace: &mut Self,
    ) -> Result<(), EngineError> {
        let Self {
            stream_a,
            stream_b,
            normalized_or_down,
            up_or_gated,
            gate,
            output,
            wide,
            statistics,
        } = workspace;
        let stream_count = stream_a.shape().0 * stream_a.shape().1;
        forward::project_into(engine, input, 0, None, stream_a, &mut wide[..stream_count])?;
        for block in 0..engine.model().block_count() as usize {
            let (entering, next) = if block % 2 == 0 {
                (&*stream_a, &mut *stream_b)
            } else {
                (&*stream_b, &mut *stream_a)
            };
            forward::evaluate_block_into(
                engine,
                entering,
                block,
                statistics,
                forward::BlockDestinations {
                    normalized_or_down,
                    up_or_gated,
                    gate,
                    next,
                    wide,
                },
            )?;
        }
        let last = if engine.model().block_count() % 2 == 0 {
            &*stream_a
        } else {
            &*stream_b
        };
        forward::finish_into(
            engine,
            last,
            statistics,
            forward::HeadDestinations {
                normalized: normalized_or_down,
                output,
                wide,
            },
        )
    }

    #[cfg(test)]
    pub(super) fn backing_stores(&self) -> Vec<usize> {
        let mut pointers = [
            &self.stream_a,
            &self.stream_b,
            &self.normalized_or_down,
            &self.up_or_gated,
            &self.gate,
            &self.output,
        ]
        .map(LogicalTensor::backing_store)
        .to_vec();
        pointers.push(self.wide.as_ptr() as usize);
        pointers.extend(self.statistics.backing_stores());
        pointers
    }
}
