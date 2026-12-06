//! A tuple accumulator (§04 "Folds and scans") lowers as the record accumulator with
//! the same items does: the carry is the same tensors, read by position.
use flatppl_stablehlo::{EmitOptions, Mode};

fn emit(source: &str) -> Result<String, String> {
    let mut module = flatppl_syntax::parse(source).expect("parse");
    let diagnostics = flatppl_infer::infer(&mut module);
    assert!(diagnostics.is_empty(), "{diagnostics:?}");
    let roots: Vec<_> = ["inputs", "outputs"].map(|name| module.intern(name)).into();
    let lowered = flatppl_determinizer::determinize_with_roots(
        &module,
        &flatppl_infer::ModuleBundle::new(),
        Some(&roots),
    )
    .expect("determinize");
    flatppl_stablehlo::emit(&lowered, Mode::LogDensity, &EmitOptions::default())
        .map_err(|error| error.to_string())
}

const HEAD: &str = "x = elementof(cartpow(reals, 3))\na = elementof(reals)\n";

#[test]
fn a_tuple_state_lowers_like_the_record_state() {
    let tuple = emit(&format!(
        "{HEAD}s = scan((acc, item, ctx) -> (get(acc, 1) + item * get(ctx, 1), \
         get(acc, 2) * get(ctx, 2)), (0.0, 1.0), x, (a, 2.0))\n\
         inputs = (x, a)\noutputs = sum(get(s, 1)) + sum(get(s, 2))\n"
    ))
    .expect("tuple state");
    let record = emit(&format!(
        "{HEAD}s = scan((acc, item, ctx) -> record(u = acc.u + item * get(ctx, 1), \
         v = acc.v * get(ctx, 2)), record(u = 0.0, v = 1.0), x, (a, 2.0))\n\
         inputs = (x, a)\noutputs = sum(s.u) + sum(s.v)\n"
    ))
    .expect("record state");
    assert_eq!(tuple, record);
}

#[test]
fn a_record_item_of_a_tuple_state_lowers() {
    let ir = emit(&format!(
        "{HEAD}s = scan((acc, item, p) -> (record(u = get(acc, 1).u + item), get(acc, 2) * p), \
         (record(u = 0.0), 1.0), x, a)\ninputs = (x, a)\noutputs = sum(get(s, 1).u) + sum(get(s, 2))\n"
    ))
    .expect("tuple with a record item");
    assert!(
        ir.contains("stablehlo.while") || ir.contains("stablehlo.multiply"),
        "{ir}"
    );
}

#[test]
fn a_tuple_state_of_a_scalar_and_a_static_vector_lowers() {
    let ir = emit(&format!(
        "{HEAD}s = scan((acc, item, p) -> (get(acc, 1) + item * p, get(acc, 2) .* p .+ item), \
         (0.0, [1.0, 2.0]), x, a)\ninputs = (x, a)\noutputs = sum(get(s, 1)) + sum(sum.(get(s, 2)))\n"
    ))
    .expect("scalar and vector items");
    assert!(ir.contains("func.func @logdensity"), "{ir}");
}

#[test]
fn a_tuple_inside_a_tuple_state_refuses() {
    let error = emit(&format!(
        "{HEAD}s = scan((acc, item, p) -> ((get(get(acc, 1), 1) + item, get(get(acc, 1), 2) * item), \
         get(acc, 2) + p), ((0.0, 1.0), 2.0), x, a)\ninputs = (x, a)\n\
         outputs = sum(get(get(s, 1), 1)) + sum(get(s, 2))\n"
    ))
    .expect_err("a nested tuple has no lowered form");
    assert!(error.contains("tuple"), "{error}");
}
