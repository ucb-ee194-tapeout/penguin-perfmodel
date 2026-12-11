// torch arithmetic 
use tch::{Kind, Tensor};

use super::Unary;

pub const NAME: &str = "pytorch";

pub fn add(a: &Tensor, b: &Tensor) -> Tensor {
    a + b
}

pub fn sub(a: &Tensor, b: &Tensor) -> Tensor {
    a - b
}

pub fn mul(a: &Tensor, b: &Tensor) -> Tensor {
    a * b
}

pub fn minimum(a: &Tensor, b: &Tensor) -> Tensor {
    a.minimum(b)
}

pub fn maximum(a: &Tensor, b: &Tensor) -> Tensor {
    a.maximum(b)
}

pub fn unary(op: Unary, x: &Tensor) -> Tensor {
    match op {
        Unary::Rcp => x.reciprocal(),
        Unary::Exp => x.exp(),
        Unary::Exp2 => x.exp2(),
        Unary::Relu => x.relu(),
        Unary::Sin => x.sin(),
        Unary::Cos => x.cos(),
        Unary::Tanh => x.tanh(),
        Unary::Log2 => x.log2(),
        Unary::Sqrt => x.sqrt(),
        Unary::Square => x * x,
        Unary::Cube => x * x * x,
    }
}

// each row of a 2-D tensor summed: rows x 1
pub fn row_sum(x: &Tensor) -> Tensor {
    x.sum_dim_intlist(-1, true, None::<Kind>)
}

// each column summed: 1 x columns
pub fn column_sum(x: &Tensor) -> Tensor {
    x.sum_dim_intlist(0, true, None::<Kind>)
}

// the least value along "dim", which stays as a dimension of 1
pub fn amin(x: &Tensor, dim: i64) -> Tensor {
    x.amin(dim, true)
}

pub fn amax(x: &Tensor, dim: i64) -> Tensor {
    x.amax(dim, true)
}

fn exponent(scale: u32) -> i32 {
    (scale as i32 - 127).clamp(-128, 127)
}

// divided by the scale; saturates to 448, keeping subnormals
pub fn to_fp8(x: &Tensor, scale: u32) -> Tensor {
    let scaled = x.to_kind(Kind::Float) * 2f64.powi(-exponent(scale));
    scaled.clamp(-448.0, 448.0).to_kind(Kind::Float8e4m3fn)
}

pub fn from_fp8(x: &Tensor, scale: u32) -> Tensor {
    (x.to_kind(Kind::Float) * 2f64.powi(exponent(scale))).to_kind(Kind::BFloat16)
}

// multiplied by the scale, unlike to_fp8
pub fn acc_to_fp8(x: &Tensor, scale: u32) -> Tensor {
    let scaled = x.to_kind(Kind::Float) * 2f64.powi(exponent(scale));
    scaled.clamp(-448.0, 448.0).to_kind(Kind::Float8e4m3fn)
}

// c + a @ b, rounded to BF16 once
pub fn systolic_matmul(a: &Tensor, b: &Tensor, c: &Tensor) -> Tensor {
    let product = a.to_kind(Kind::Float).matmul(&b.to_kind(Kind::Float));
    (product + c.to_kind(Kind::Float)).to_kind(Kind::BFloat16)
}

// both arrays compute the same product; only the RTL's rounding tells them apart
pub fn inner_product_matmul(a: &Tensor, b: &Tensor, c: &Tensor) -> Tensor {
    systolic_matmul(a, b, c)
}
