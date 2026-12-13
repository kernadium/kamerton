//! Shared sign-selected sigmoid evaluation for SiLU forward and reverse operations.
//! GRAPH-001: sigmoid(value) = 1/(1+exp(-value)); the negative arm uses exp(value)/(1+exp(value)).

pub(in crate::kernels) fn stable_sigmoid(value: f32) -> f32 {
    let exponential = if value >= 0.0_f32 {
        (-value).exp()
    } else {
        value.exp()
    };
    if value >= 0.0_f32 {
        1.0_f32 / (1.0_f32 + exponential)
    } else {
        exponential / (1.0_f32 + exponential)
    }
}
