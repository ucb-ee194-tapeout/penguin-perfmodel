// numerics for all matvec computations. default is pytorch. RTL can be used (compile time) with --features rtl-numerics

pub mod rtl;
pub mod torch;

pub use rtl_math::Unary;

#[cfg(feature = "rtl-numerics")]
pub use rtl::*;
#[cfg(not(feature = "rtl-numerics"))]
pub use torch::*;
