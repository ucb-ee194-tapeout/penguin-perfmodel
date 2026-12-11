// rtl-math against the Python model's RTL numerics and the RTL's own outputs; see
// scripts/gen_golden.py for the line format and where each case comes from.
use rtl_math::Unary;

const GOLDEN: &str = include_str!("data/golden.txt");

// the cases tagged "tag", as their fields after the tag
fn cases(tag: &'static str) -> impl Iterator<Item = Vec<&'static str>> {
    let cases = GOLDEN.lines().map(|line| line.split_whitespace().collect::<Vec<_>>());
    cases.filter(move |fields| fields[0] == tag).map(|fields| fields[1..].to_vec())
}

fn hex(field: &str) -> u16 {
    u16::from_str_radix(field, 16).unwrap()
}

fn byte(field: &str) -> u8 {
    u8::from_str_radix(field, 16).unwrap()
}

fn halves(field: &str) -> Vec<u16> {
    field.split(',').map(hex).collect()
}

fn bytes(field: &str) -> Vec<u8> {
    field.split(',').map(byte).collect()
}

// checks every case tagged "tag": "got" computes a case's result from its fields, all but the
// last, which is the expected result
fn check(tag: &'static str, got: impl Fn(&[&str]) -> u16) {
    let (mut count, mut wrong) = (0, Vec::new());
    for fields in cases(tag) {
        let (inputs, want) = fields.split_at(fields.len() - 1);
        let got = got(inputs);
        if got != hex(want[0]) {
            wrong.push(format!("{tag} {}: got {got:x}", fields.join(" ")));
        }
        count += 1;
    }
    assert!(count > 0, "no {tag} cases");
    let (n, wrong) = (wrong.len(), wrong.join("\n"));
    assert!(n == 0, "{n} of {count} {tag} cases wrong:\n{wrong}");
}

#[test]
fn mxu_arithmetic() {
    let dot = |f: fn(&[u8], &[u8], u16) -> u16| {
        move |x: &[&str]| f(&bytes(x[0]), &bytes(x[1]), hex(x[2]))
    };
    check("fma", |x| rtl_math::systolic_dot(&[byte(x[0])], &[byte(x[1])], hex(x[2])));
    check("sa", dot(rtl_math::systolic_dot));
    check("ipt", dot(rtl_math::inner_product_dot));
}

// Inner-product sums that cancel to fewer than eight bits, which INToRecFN normalizes: two 32-term
// passes of a SmolVLA qk matmul, as seen on penguin26 silicon and in RTL simulation (npu_model #84)
#[test]
fn inner_product_normalizes_short_sums() {
    let a46 = [
        219, 180, 224, 235, 100, 91, 110, 113, 241, 96, 200, 104, 68, 231, 240, 110, 225, 81, 234,
        233, 103, 105, 100, 222, 236, 229, 241, 109, 236, 97, 84, 104,
    ];
    let w46 = [
        93, 191, 104, 220, 112, 105, 219, 198, 236, 75, 95, 233, 222, 234, 236, 109, 105, 217, 91,
        108, 233, 110, 84, 227, 89, 241, 84, 49, 91, 81, 79, 178,
    ];
    let a47 = [
        213, 238, 234, 193, 228, 196, 218, 111, 230, 116, 109, 112, 233, 79, 102, 220, 101, 112,
        233, 178, 74, 76, 205, 233, 232, 91, 230, 104, 236, 220, 236, 102,
    ];
    let w47 = [
        93, 224, 225, 84, 234, 231, 240, 212, 229, 193, 114, 104, 218, 240, 96, 104, 223, 217, 82,
        83, 100, 220, 232, 106, 233, 227, 232, 225, 76, 234, 221, 235,
    ];
    // -48 anchor units (six bits), and +64 (seven)
    assert_eq!(rtl_math::inner_product_dot(&a46, &w46, 0xc717), 0xbdc0);
    assert_eq!(rtl_math::inner_product_dot(&a47, &w47, 0xc702), 0x3e00);
}

#[test]
fn fp8_converters() {
    check("pack", |x| u16::from(rtl_math::to_fp8(hex(x[0]), byte(x[1]))));
    check("quant", |x| u16::from(rtl_math::acc_to_fp8(hex(x[0]), byte(x[1]))));
    check("unpack", |x| rtl_math::from_fp8(byte(x[0]), byte(x[1])));
}

#[test]
fn vpu_arithmetic() {
    let binary = |f: fn(u16, u16) -> u16| move |x: &[&str]| f(hex(x[0]), hex(x[1]));
    check("add", binary(rtl_math::add));
    check("sub", binary(rtl_math::sub));
    check("mul", binary(rtl_math::mul));
    check("min", binary(rtl_math::min));
    check("max", binary(rtl_math::max));
    check("rowsum", |x| rtl_math::row_sum(&halves(x[0])));
    check("colsum", |x| rtl_math::column_sum(&halves(x[0])));
}

#[test]
fn unary_tables() {
    let op = |name: &str| match name {
        "rcp" => Unary::Rcp,
        "exp" => Unary::Exp,
        "exp2" => Unary::Exp2,
        "relu" => Unary::Relu,
        "sin" => Unary::Sin,
        "cos" => Unary::Cos,
        "tanh" => Unary::Tanh,
        "log2" => Unary::Log2,
        "sqrt" => Unary::Sqrt,
        "square" => Unary::Square,
        "cube" => Unary::Cube,
        _ => panic!("no unary op {name}"),
    };
    check("unary", |x| rtl_math::unary(op(x[0]), hex(x[1])));
}
