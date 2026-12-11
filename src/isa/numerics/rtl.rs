// RTL Arithmetic
use tch::{Kind, Tensor};

use super::Unary;

pub const NAME: &str = "rtl";

pub fn add(a: &Tensor, b: &Tensor) -> Tensor {
    zip(a, b, rtl_math::add)
}

pub fn sub(a: &Tensor, b: &Tensor) -> Tensor {
    zip(a, b, rtl_math::sub)
}

pub fn mul(a: &Tensor, b: &Tensor) -> Tensor {
    zip(a, b, rtl_math::mul)
}

pub fn minimum(a: &Tensor, b: &Tensor) -> Tensor {
    zip(a, b, rtl_math::min)
}

pub fn maximum(a: &Tensor, b: &Tensor) -> Tensor {
    zip(a, b, rtl_math::max)
}

pub fn unary(op: Unary, x: &Tensor) -> Tensor {
    bf16(bf16_bits(x).into_iter().map(|v| rtl_math::unary(op, v)).collect(), &x.size())
}

// each row of a 2-D tensor summed: rows x 1
pub fn row_sum(x: &Tensor) -> Tensor {
    reduce(x, -1, rtl_math::row_sum)
}

// each column summed: 1 x columns
pub fn column_sum(x: &Tensor) -> Tensor {
    reduce(x, 0, rtl_math::column_sum)
}

// the least value along "dim", which stays as a dimension of 1. The order is total, so the order
// values are compared in doesn't matter
pub fn amin(x: &Tensor, dim: i64) -> Tensor {
    reduce(x, dim, |values| values.iter().copied().reduce(rtl_math::min).expect("values"))
}

pub fn amax(x: &Tensor, dim: i64) -> Tensor {
    reduce(x, dim, |values| values.iter().copied().reduce(rtl_math::max).expect("values"))
}

pub fn to_fp8(x: &Tensor, scale: u32) -> Tensor {
    let scale = erf(scale);
    fp8(bf16_bits(x).into_iter().map(|v| rtl_math::to_fp8(v, scale)).collect(), &x.size())
}

pub fn from_fp8(x: &Tensor, scale: u32) -> Tensor {
    let scale = erf(scale);
    bf16(fp8_bits(x).into_iter().map(|v| rtl_math::from_fp8(v, scale)).collect(), &x.size())
}

pub fn acc_to_fp8(x: &Tensor, scale: u32) -> Tensor {
    let scale = erf(scale);
    fp8(bf16_bits(x).into_iter().map(|v| rtl_math::acc_to_fp8(v, scale)).collect(), &x.size())
}

pub fn systolic_matmul(a: &Tensor, b: &Tensor, c: &Tensor) -> Tensor {
    matmul(a, b, c, rtl_math::systolic_dot)
}

pub fn inner_product_matmul(a: &Tensor, b: &Tensor, c: &Tensor) -> Tensor {
    matmul(a, b, c, rtl_math::inner_product_dot)
}

// c + a @ b for FP8 a and b, an output at a time from row r of a and column j of b: row j of b's
// transpose, the weights as the buffer holds them
fn matmul(a: &Tensor, b: &Tensor, c: &Tensor, dot: fn(&[u8], &[u8], u16) -> u16) -> Tensor {
    let ((rows, k), (_, columns)) = (a.size2().expect("2-D"), b.size2().expect("2-D"));
    let (a, w, c) = (fp8_bits(a), fp8_bits(&b.transpose(0, 1)), bf16_bits(c));
    let (k, width) = (k as usize, columns as usize);
    let out = (0..c.len())
        .map(|i| dot(&a[i / width * k..][..k], &w[i % width * k..][..k], c[i]))
        .collect();
    bf16(out, &[rows, columns])
}

// each line of a 2-D tensor along "dim" reduced to one value, the dimension kept
fn reduce(x: &Tensor, dim: i64, line: impl Fn(&[u16]) -> u16) -> Tensor {
    if dim == 0 {
        return reduce(&x.transpose(0, 1), 1, line).transpose(0, 1);
    }
    let (rows, width) = x.size2().expect("2-D");
    bf16(bf16_bits(x).chunks(width as usize).map(line).collect(), &[rows, 1])
}

fn zip(a: &Tensor, b: &Tensor, op: fn(u16, u16) -> u16) -> Tensor {
    let bits = bf16_bits(a).into_iter().zip(bf16_bits(b)).map(|(a, b)| op(a, b)).collect();
    bf16(bits, &a.size())
}

// ERF values are 8 bits
fn erf(scale: u32) -> u8 {
    u8::try_from(scale).expect("an 8-bit scale")
}

// a tensor's BF16 bits, row-major
fn bf16_bits(x: &Tensor) -> Vec<u16> {
    let bits = x.to_kind(Kind::BFloat16).contiguous().view_dtype(Kind::Int16).flatten(0, -1);
    Vec::<i16>::try_from(bits).expect("BF16 bits").into_iter().map(|b| b as u16).collect()
}

// an FP8 tensor's bytes, row-major
fn fp8_bits(x: &Tensor) -> Vec<u8> {
    let bytes = x.contiguous().view_dtype(Kind::Uint8).flatten(0, -1);
    Vec::<u8>::try_from(bytes).expect("FP8 bytes")
}

fn bf16(bits: Vec<u16>, shape: &[i64]) -> Tensor {
    let bits: Vec<i16> = bits.into_iter().map(|b| b as i16).collect();
    Tensor::from_slice(&bits).view_dtype(Kind::BFloat16).reshape(shape)
}

fn fp8(bytes: Vec<u8>, shape: &[i64]) -> Tensor {
    Tensor::from_slice(&bytes).view_dtype(Kind::Float8e4m3fn).reshape(shape)
}
