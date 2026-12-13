//! Test-support-only custody of operands/results already evaluated by the sole AdamW law.

use std::cell::RefCell;

/// One element's three divisions and square root, in the law's evaluation order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OptimizerElementaryObservation {
    /// Canonical parameter name supplied to the actual update.
    pub parameter_name: String,
    /// `(left/input, right/unused-zero, result)` binary32 bits for each existing operation.
    pub operation_bits: [[u32; 3]; 4],
}

std::thread_local! {
    static OBSERVATIONS: RefCell<Option<Vec<OptimizerElementaryObservation>>> = const {
        RefCell::new(None)
    };
}

struct ObservationScope;

impl Drop for ObservationScope {
    fn drop(&mut self) {
        OBSERVATIONS.with(|observations| {
            observations.borrow_mut().take();
        });
    }
}

/// Capture this thread's actual update observations without changing any evaluated value.
/// The scope clears on return or unwind; an inactive observer retains nothing.
///
/// # Errors
/// Refuses nested capture, preserving the outer observer's custody.
pub fn capture<T>(
    work: impl FnOnce() -> T,
) -> Result<(T, Vec<OptimizerElementaryObservation>), &'static str> {
    OBSERVATIONS.with(|observations| {
        let mut observations = observations.borrow_mut();
        if observations.is_some() {
            return Err("optimizer elementary observation is already active");
        }
        *observations = Some(Vec::new());
        Ok(())
    })?;
    let _scope = ObservationScope;
    let result = work();
    let observations = OBSERVATIONS
        .with(|observations| observations.borrow_mut().take())
        .ok_or("optimizer elementary observation scope is absent")?;
    Ok((result, observations))
}

pub(crate) fn record(parameter_name: &str, operations: [(f32, f32, f32); 4]) {
    OBSERVATIONS.with(|observations| {
        if let Some(observations) = observations.borrow_mut().as_mut() {
            observations.push(OptimizerElementaryObservation {
                parameter_name: parameter_name.to_owned(),
                operation_bits: operations.map(|(left, right, result)| {
                    [left.to_bits(), right.to_bits(), result.to_bits()]
                }),
            });
        }
    });
}

#[cfg(test)]
mod when_elementary_observations_are_captured_tests;
