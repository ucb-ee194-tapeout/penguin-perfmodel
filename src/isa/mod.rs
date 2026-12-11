// Atlas ISA: the atlas-isa crate's operand types, encodings, and instruction table, plus the
// architectural state and each instruction's effect on it, which need libtorch
//

pub mod arch_state;
pub mod isa_definition;
pub mod numerics;
// pub mod operands;

pub use atlas_isa::*;
pub use atlas_isa::{encoding, footprint, instructions, operands};
