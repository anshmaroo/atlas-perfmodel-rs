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
    assert!(wrong.is_empty(), "{} of {count} {tag} cases wrong:\n{}", wrong.len(), wrong.join("\n"));
}

#[test]
fn mxu_arithmetic() {
    let dot = |f: fn(&[u8], &[u8], u16) -> u16| move |x: &[&str]| f(&bytes(x[0]), &bytes(x[1]), hex(x[2]));
    check("fma", |x| rtl_math::systolic_dot(&[byte(x[0])], &[byte(x[1])], hex(x[2])));
    check("sa", dot(rtl_math::systolic_dot));
    check("ipt", dot(rtl_math::inner_product_dot));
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
