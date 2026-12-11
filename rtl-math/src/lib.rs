// The Atlas RTL's arithmetic, bit for bit: the VPU's lane boxes and FP8 converters, and the MXUs'
// multiply-accumulates. Values are raw encodings, BF16 as u16 and E4M3 as u8; a scale is a raw
// 8-bit ERF value, the power of two 2^(scale - 127).
//
// A port of the Python model's rtl_math.py (npu_model/configs), which is checked against the
// RTL simulated with Verilator.

mod mxu;

pub use mxu::{inner_product_dot, systolic_dot};

// HardFloat's default NaN: positive, quiet, no input payload
const NAN: u16 = 0x7FC0;

// the lane boxes the RTL's tables give exhaustively
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unary {
    Rcp,
    Exp,
    Exp2,
    Relu,
    Sin,
    Cos,
    Tanh,
    Log2,
    Sqrt,
    Square,
    Cube,
}

// AddSubSumVec: an FP32 sum, truncated
pub fn add(a: u16, b: u16) -> u16 {
    truncate(f32(a) + f32(b))
}

pub fn sub(a: u16, b: u16) -> u16 {
    truncate(f32(a) - f32(b))
}

// MulRec: rounded to nearest even
pub fn mul(a: u16, b: u16) -> u16 {
    round(f32(a) * f32(b))
}

// the ordered-bit comparison: total, so it orders NaNs and signed zeros too
pub fn min(a: u16, b: u16) -> u16 {
    if order(a) < order(b) { a } else { b }
}

pub fn max(a: u16, b: u16) -> u16 {
    if order(a) > order(b) { a } else { b }
}

// the RTL's output for "x", from tables of every input (atlas.vector.NpuModelUnaryTableTest)
pub fn unary(op: Unary, x: u16) -> u16 {
    let table: &[u8; 2 << 16] = match op {
        Unary::Rcp => include_bytes!("tables/rcp.bin"),
        Unary::Exp => include_bytes!("tables/exp.bin"),
        Unary::Exp2 => include_bytes!("tables/exp2.bin"),
        Unary::Relu => include_bytes!("tables/relu.bin"),
        Unary::Sin => include_bytes!("tables/sin.bin"),
        Unary::Cos => include_bytes!("tables/cos.bin"),
        Unary::Tanh => include_bytes!("tables/tanh.bin"),
        Unary::Log2 => include_bytes!("tables/log.bin"),
        Unary::Sqrt => include_bytes!("tables/sqrt.bin"),
        Unary::Square => include_bytes!("tables/square.bin"),
        Unary::Cube => include_bytes!("tables/cube.bin"),
    };
    let i = 2 * usize::from(x);
    u16::from_le_bytes([table[i], table[i + 1]])
}

// SumRedu: a balanced FP32 tree over neighboring pairs, rounded to nearest even
pub fn row_sum(row: &[u16]) -> u16 {
    let mut sums: Vec<f32> = row.iter().map(|&x| f32(x)).collect();
    while sums.len() > 1 {
        sums = sums.chunks(2).map(|pair| sum(pair.iter().copied())).collect();
    }
    round(sum(sums.into_iter()))
}

// ColAddVec: an FP32 sum in order, truncated
pub fn column_sum(column: &[u16]) -> u16 {
    truncate(sum(column.iter().map(|&x| f32(x))))
}

// FP8Pack (vpack): divides by the scale, saturates to 448 and flushes subnormal results to +0
pub fn to_fp8(x: u16, scale: u8) -> u8 {
    pack(x, -exponent(scale), false)
}

// BF16ScaleToE4M3 (vmatpop): multiplies by the scale; unlike FP8Pack, a value rounding to 480
// encodes 0x7f
pub fn acc_to_fp8(x: u16, scale: u8) -> u8 {
    pack(x, exponent(scale), true)
}

// FP8Unpack: multiplies by the scale, flushing subnormal and NaN inputs to signed zero
pub fn from_fp8(x: u8, scale: u8) -> u16 {
    let (sign, exp, mant) = (u16::from(x >> 7) << 15, i32::from((x >> 3) & 15), u16::from(x & 7));
    let biased = exp - 7 + exponent(scale) + 127;
    if exp == 0 || (exp == 15 && mant == 7) || biased <= 0 {
        sign
    } else if biased >= 255 {
        sign | 0x7F7F
    } else {
        sign | (biased as u16) << 7 | mant << 4
    }
}

fn pack(x: u16, shift: i32, keep_480: bool) -> u8 {
    let (sign, exp, mant) = ((x >> 15) as u8, i32::from((x >> 7) & 0xFF), x & 0x7F);
    let saturated = sign << 7 | 0x7E;
    if exp == 0 || (exp == 255 && mant != 0) {
        return 0;
    }
    if exp == 255 {
        return saturated;
    }
    // four significand bits, rounded to nearest even
    let sig = 0x80 | mant;
    let up = sig & 8 != 0 && (sig & 7 != 0 || sig & 16 != 0);
    let (mut exp, mut rounded) = (exp - 127 + shift, (sig >> 4) + u16::from(up));
    if rounded == 16 {
        (exp, rounded) = (exp + 1, 8);
    }
    let frac = (rounded - 8) as u8 & 7;
    if exp > 8 || (!keep_480 && exp == 8 && frac == 7) {
        saturated
    } else if exp < -6 {
        0
    } else {
        sign << 7 | ((exp + 7) as u8) << 3 | frac
    }
}

// the power of two a scale encodes, as the converters clamp it
fn exponent(scale: u8) -> i32 {
    (i32::from(scale) - 127).clamp(-128, 127)
}

// in order, from the first value: no zero to start from, which would turn -0 into +0
fn sum(values: impl Iterator<Item = f32>) -> f32 {
    values.reduce(|a, b| a + b).unwrap_or(0.0)
}

fn f32(x: u16) -> f32 {
    f32::from_bits(u32::from(x) << 16)
}

// an FP32 result's top 16 bits; NaN is tested in FP32, where a payload in only the low bits would
// otherwise truncate to infinity
fn truncate(x: f32) -> u16 {
    if x.is_nan() { NAN } else { (x.to_bits() >> 16) as u16 }
}

fn round(x: f32) -> u16 {
    if x.is_nan() {
        return NAN;
    }
    let bits = x.to_bits();
    ((bits + 0x7FFF + (bits >> 16 & 1)) >> 16) as u16
}

// the encodings in numeric order, NaNs at the ends
fn order(x: u16) -> u16 {
    if x & 0x8000 != 0 { !x } else { x ^ 0x8000 }
}
