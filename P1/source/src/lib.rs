pub mod config;
pub mod data;
pub mod eval;
pub mod training;

pub use ::linalg as math_utils;
pub use ::neural_network;

#[cfg(feature = "asm-probe")]
pub use ::linalg::asm_probe;
