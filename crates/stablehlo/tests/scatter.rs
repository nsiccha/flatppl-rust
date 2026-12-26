//! §07 `scatter` / `scatter0` lower to one additive `stablehlo.scatter`.

use flatppl_stablehlo::{Dtype, EmitOptions, Mode};

fn emit(source: &str) -> Result<String, String> {
    let mut module = flatppl_syntax::parse(source).unwrap();
    let diagnostics = flatppl_infer::infer(&mut module);
    assert!(diagnostics.is_empty(), "{diagnostics:?}");
    let module = flatppl_determinizer::determinize(&module).unwrap();
    flatppl_stablehlo::emit(
        &module,
        Mode::LogDensity,
        &EmitOptions {
            dtype: Dtype::F64,
            restrict_enzyme_compatible: false,
            ..Default::default()
        },
    )
    .map_err(|e| e.to_string())
}

#[test]
fn every_selector_kind_lowers_to_one_scatter_add() {
    for (inputs, call, result) in [
        (
            "x = elementof(cartpow(complexes, 3))",
            "scatter(x, 4, [2, 4, 2])",
            "tensor<4xcomplex<f64>>",
        ),
        (
            "x = elementof(cartpow(reals, 3))",
            "scatter(x, 4, [2, 4, 2])",
            "tensor<4xf64>",
        ),
        (
            "x = elementof(cartpow(reals, 3))",
            "scatter0(x, 4, [1, 3, 1])",
            "tensor<4xf64>",
        ),
        (
            "x = elementof(cartpow(reals, 2))",
            "scatter(x, [2, 3], 2, [3, 1])",
            "tensor<2x3xf64>",
        ),
        (
            "x = elementof(cartpow(reals, [2, 2]))",
            "scatter(x, [2, 2], [2, 2], all)",
            "tensor<2x2xf64>",
        ),
    ] {
        let source = format!("{inputs}\ninputs = x\noutputs = {call}\n");
        let ir = emit(&source).unwrap_or_else(|e| panic!("`{call}`: {e}"));
        assert_eq!(
            ir.matches("\"stablehlo.scatter\"").count(),
            1,
            "`{call}`:\n{ir}"
        );
        assert!(ir.contains("stablehlo.add"), "`{call}`:\n{ir}");
        assert!(ir.contains(&format!("-> {result}")), "`{call}`:\n{ir}");
    }
}

/// One value at a fixed point is a select under a fixed mask.
#[test]
fn a_fixed_point_is_a_select_under_a_fixed_mask() {
    for (call, result, mask) in [
        (
            "scatter(x, 5, 3)",
            "tensor<5xf64>",
            "dense<[false, false, true, false, false]>",
        ),
        (
            "scatter(x, [1, 3], only, 2)",
            "tensor<1x3xf64>",
            "dense<[[false, true, false]]>",
        ),
        (
            "scatter0(v, [2, 3], all, 1)",
            "tensor<2x3xf64>",
            "dense<[[false, true, false], [false, true, false]]>",
        ),
    ] {
        let source = format!(
            "x = elementof(reals)\nv = elementof(cartpow(reals, 2))\ninputs = (x, v)\noutputs = {call}\n"
        );
        let ir = emit(&source).unwrap_or_else(|e| panic!("`{call}`: {e}"));
        assert!(!ir.contains("\"stablehlo.scatter\""), "`{call}`:\n{ir}");
        assert!(!ir.contains("stablehlo.iota"), "`{call}`:\n{ir}");
        assert!(ir.contains(mask), "`{call}`:\n{ir}");
        assert!(ir.contains("stablehlo.select"), "`{call}`:\n{ir}");
        assert!(ir.contains(&format!("-> {result}")), "`{call}`:\n{ir}");
    }
}

/// One value at a runtime point is a select under a coordinate mask.
#[test]
fn a_runtime_point_is_a_masked_select() {
    let source = "x = elementof(reals)\ni = elementof(integers)\n\
                  inputs = (x, i)\noutputs = scatter(x, 5, i)\n";
    let ir = emit(source).unwrap();
    assert!(!ir.contains("\"stablehlo.scatter\""), "{ir}");
    assert!(ir.contains("stablehlo.select"), "{ir}");
    assert!(ir.contains("stablehlo.iota"), "{ir}");
}

#[test]
fn a_runtime_index_is_checked() {
    let source = "x = elementof(cartpow(reals, 2))\ni = elementof(cartpow(integers, 2))\n\
                  inputs = (x, i)\noutputs = scatter(x, 4, i)\n";
    let ir = emit(source).unwrap();
    assert!(ir.contains("\"stablehlo.scatter\""), "{ir}");
    assert!(ir.contains("stablehlo.compare"), "{ir}");
}

#[test]
fn an_all_axis_is_an_update_window() {
    let source = "x = elementof(cartpow(reals, [3, 2]))\ni = elementof(cartpow(integers, 3))\n\
                  inputs = (x, i)\noutputs = scatter(x, [4, 2], i, all)\n";
    let ir = emit(source).unwrap();
    assert!(ir.contains("update_window_dims = [1]"), "{ir}");
    assert!(ir.contains("inserted_window_dims = [0]"), "{ir}");
    assert!(!ir.contains("tensor<3x2x2x"), "{ir}");
}

/// The word-masked quotient rows keep their fused one-update-per-pair form.
#[test]
fn masked_row_quotient_scatters_one_update_per_pair() {
    let source = "
matrix = external(cartpow(reals, [4, 3]))
docs = external(cartpow(integers, 6))
words = external(cartpow(integers, 6))
seed = external(cartpow(reals, 6))
row(i, m) = m[i, :]
source = row.(indicesof(zeros(4)), [matrix])
denominator = rowstack(source[docs])
word_match = addaxes(words, 0, 1) .== addaxes(indicesof(denominator[1]), 1, 0)
numerator = addaxes(seed, 0, 1)
weighted = ifelse.(word_match, ifelse.(iszero.(numerator), 0.0, numerator ./ denominator), 0.0)
updates = row.(indicesof(zeros(6)), [weighted])
out = scatter(rowstack(updates), [4, 3], docs, all)
inputs = (matrix, docs, words, seed)
outputs = out
";
    let ir = emit(source).unwrap();
    assert!(ir.contains("tensor<12xf64>"), "{ir}");
    assert!(!ir.contains("tensor<6x3x"), "{ir}");
}

/// Fixed values at fixed positions fold to the closed-form array.
#[test]
fn a_fixed_scatter_folds() {
    for (call, expected) in [
        (
            "scatter([1.0, 2.0, 3.0], 4, [2, 4, 2])",
            [0.0f64, 4.0, 0.0, 2.0],
        ),
        (
            "scatter0([7.0, 8.0], [1, 4], only, [3, 0])",
            [8.0, 0.0, 0.0, 7.0],
        ),
    ] {
        let source = format!("p = elementof(reals)\ninputs = p\noutputs = {call} .* p\n");
        let ir = emit(&source).unwrap();
        assert!(!ir.contains("\"stablehlo.scatter\""), "`{call}`:\n{ir}");
        let bits: String = expected
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .map(|b| format!("{b:02X}"))
            .collect();
        assert!(ir.contains(&bits), "`{call}`:\n{ir}");
    }
}

/// An index whose range is known needs no runtime check: here the ordered
/// whole axis, which also selects as `all` does.
#[test]
fn a_whole_ordered_axis_is_an_unchecked_window() {
    let source = "v = elementof(cartpow(reals, 3))\ninputs = v\n\
                  outputs = scatter(v, [2, 3], 2, indicesof(zeros(3)))\n";
    let ir = emit(source).unwrap();
    assert!(!ir.contains("\"stablehlo.scatter\""), "{ir}");
    assert!(
        ir.contains("dense<[[false, false, false], [true, true, true]]>"),
        "{ir}"
    );
    assert!(!ir.contains("-> (tensor<2x3xf64>, tensor<i64>)"), "{ir}");
}

/// A runtime index checked by `get` is not checked again by the `scatter` of its pullback.
#[test]
fn one_index_is_checked_once() {
    let source = "x = elementof(cartpow(reals, 4))\ni = elementof(cartpow(integers, 3))\n\
                  inputs = (x, i)\noutputs = (x[i], scatter(x[i], 4, i))\n";
    let ir = emit(source).unwrap();
    assert_eq!(ir.matches("stablehlo.compare GE").count(), 1, "{ir}");
    assert_eq!(ir.matches("stablehlo.compare LE").count(), 1, "{ir}");
}

/// A running maximum of in-range indices is in range, so its scatter needs no check.
#[test]
fn a_running_maximum_of_indices_is_in_range() {
    let source = "x = elementof(cartpow(reals, 4))\nb = elementof(cartpow(booleans, 4))\n\
                  inputs = (x, b)\n\
                  outputs = scatter(x, 4, cummax(ifelse.(b, indicesof(x), 1)))\n";
    let ir = emit(source).unwrap();
    assert!(ir.contains("\"stablehlo.scatter\""), "{ir}");
    assert!(!ir.contains("stablehlo.compare GE"), "{ir}");
}
