// The two numerics backends agree wherever nothing rounds: small integers add, multiply, sum and
// convert exactly under both. That pins the RTL backend's layouts (which dimension reduces, which
// way a matmul's operands face) against torch's. rtl-math's own tests check its rounding.
use npu_model_rs::isa::numerics::{Unary, rtl, torch};
use tch::{Device, Kind, Tensor};

// rows x columns of integers in [-2, 2], in a pattern no transpose or reversal preserves
fn ints(rows: i64, columns: i64, seed: i64) -> Tensor {
    let i = Tensor::arange(rows * columns, (Kind::Int64, Device::Cpu));
    ((&i * 7 + i.square() * 3 + seed * 3).remainder(5) - 2).reshape([rows, columns])
}

fn bf16(rows: i64, columns: i64, seed: i64) -> Tensor {
    ints(rows, columns, seed).to_kind(Kind::BFloat16)
}

fn fp8(rows: i64, columns: i64, seed: i64) -> Tensor {
    ints(rows, columns, seed).to_kind(Kind::Float).to_kind(Kind::Float8e4m3fn)
}

// the same shape and the same bits
fn assert_same(what: &str, rtl: Tensor, torch: Tensor) {
    assert_eq!(rtl.size(), torch.size(), "{what}: shapes");
    let bits = |t: Tensor| {
        let bytes = t.contiguous().view_dtype(Kind::Uint8).flatten(0, -1);
        Vec::<u8>::try_from(bytes).unwrap()
    };
    assert_eq!(bits(rtl), bits(torch), "{what}: values");
}

#[test]
fn elementwise() {
    let (a, b) = (bf16(32, 32, 1), bf16(32, 32, 2));
    assert_same("add", rtl::add(&a, &b), torch::add(&a, &b));
    assert_same("sub", rtl::sub(&a, &b), torch::sub(&a, &b));
    assert_same("mul", rtl::mul(&a, &b), torch::mul(&a, &b));
    assert_same("minimum", rtl::minimum(&a, &b), torch::minimum(&a, &b));
    assert_same("maximum", rtl::maximum(&a, &b), torch::maximum(&a, &b));
    for op in [Unary::Relu, Unary::Square, Unary::Cube] {
        assert_same(&format!("{op:?}"), rtl::unary(op, &a), torch::unary(op, &a));
    }
}

#[test]
fn reductions() {
    // a tile for the row reductions, a register pair in row order for the column ones
    let (tile, rows) = (bf16(32, 32, 3), bf16(64, 16, 4));
    assert_same("row_sum", rtl::row_sum(&tile), torch::row_sum(&tile));
    assert_same("column_sum", rtl::column_sum(&rows), torch::column_sum(&rows));
    for dim in [-1, 0] {
        assert_same("amin", rtl::amin(&tile, dim), torch::amin(&tile, dim));
        assert_same("amax", rtl::amax(&rows, dim), torch::amax(&rows, dim));
    }
}

#[test]
fn fp8_conversions() {
    let (x, bytes) = (bf16(64, 16, 5), fp8(32, 32, 6));
    // scale 127 is 2^0, 128 is 2^1
    for scale in [127, 128] {
        assert_same("to_fp8", rtl::to_fp8(&x, scale), torch::to_fp8(&x, scale));
        assert_same("acc_to_fp8", rtl::acc_to_fp8(&x, scale), torch::acc_to_fp8(&x, scale));
        assert_same("from_fp8", rtl::from_fp8(&bytes, scale), torch::from_fp8(&bytes, scale));
    }
}

#[test]
fn matmuls() {
    // a @ b + c with b a transposed weight tile, as the ISA passes it
    let (a, w, c) = (fp8(32, 32, 7), fp8(32, 32, 8), bf16(32, 32, 9));
    let b = w.transpose(0, 1);
    let want = torch::systolic_matmul(&a, &b, &c);
    assert_same("systolic", rtl::systolic_matmul(&a, &b, &c), want.shallow_clone());
    assert_same("inner product", rtl::inner_product_matmul(&a, &b, &c), want);
}
