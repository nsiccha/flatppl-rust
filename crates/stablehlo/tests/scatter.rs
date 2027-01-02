//! §07 `scatter` / `scatter0` lower to one additive `stablehlo.scatter`.

use flatppl_stablehlo::{Dtype, EmitOptions, Mode, Target};

fn emit(source: &str) -> Result<String, String> {
    emit_for(source, Target::Cpu)
}

fn emit_for(source: &str, target: Target) -> Result<String, String> {
    let mut module = flatppl_syntax::parse(source).unwrap();
    let diagnostics = flatppl_infer::infer(&mut module);
    assert!(diagnostics.is_empty(), "{diagnostics:?}");
    let module = flatppl_determinizer::determinize(&module).unwrap();
    flatppl_stablehlo::emit(
        &module,
        Mode::LogDensity,
        &EmitOptions {
            dtype: Dtype::F64,
            target,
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

#[test]
fn a_scatter_keeps_its_local_add_when_neighbouring_expressions_pack() {
    let source = "x = elementof(cartpow(reals, 4))
        y = scatter([sin(x[1]), sin(x[2]), sin(x[3]), sin(x[4])], 4, [2, 4, 2, 1])
        inputs = x
        outputs = [exp(y[3]), exp(y[1]), exp(y[4]), exp(y[2])]";
    for target in [Target::Cpu, Target::Gpu] {
        let ir = emit_for(source, target).unwrap();
        assert_eq!(ir.matches("stablehlo.sine ").count(), 1, "{ir}");
        assert_eq!(ir.matches("stablehlo.exponential ").count(), 1, "{ir}");
        assert_eq!(ir.matches("\"stablehlo.scatter\"").count(), 1, "{ir}");
        assert!(ir.contains("stablehlo.add "), "{ir}");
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

#[test]
fn repeated_point_updates_share_one_literal_mask() {
    let source = "x = elementof(reals)\ny = elementof(reals)\ninputs = (x, y)\n\
                  outputs = scatter(x, 5, 3) .+ scatter(y, 5, 3)\n";
    for target in [Target::Cpu, Target::Gpu] {
        let ir = emit_for(source, target).unwrap();
        assert_eq!(
            ir.matches("dense<[false, false, true, false, false]>")
                .count(),
            1,
            "{ir}"
        );
        assert!(!ir.contains("stablehlo.iota"), "{ir}");
    }
}

#[test]
fn coincident_points_sum_the_scalars_before_applying_the_mask() {
    for (op, k, add) in [("scatter", 5, "+"), ("scatter0", 0, ".+")] {
        let source = format!(
            "x = elementof(reals)\ny = elementof(reals)\ninputs = (x, y)\n\
             outputs = {op}(x, 5, {k}) {add} {op}(y, 5, {k})\n"
        );
        for target in [Target::Cpu, Target::Gpu] {
            let ir = emit_for(&source, target).unwrap();
            assert_eq!(ir.matches("stablehlo.select").count(), 1, "{ir}");
            assert!(
                ir.lines()
                    .any(|line| line.contains("stablehlo.add") && line.ends_with("tensor<f64>")),
                "{ir}"
            );
        }
    }
}

fn point_updates(last: &str) -> String {
    let terms = (1..128)
        .map(|i| format!("scatter(x[{i}], 128, {i})"))
        .collect::<Vec<_>>()
        .join(" + ");
    format!(
        "x = elementof(cartpow(reals, 128))\ni = elementof(integers)\n\
             inputs = (x, i)\noutputs = {terms} + scatter0(x[128], 128, {last})\n"
    )
}

#[test]
fn sum_of_fixed_updates_keeps_repeated_additions_scalar_on_cpu() {
    let source = point_updates("1");
    let ir = emit(&source).unwrap();
    assert!(!ir.contains("stablehlo.iota"), "{ir}");
    // One scalar addition at cell 2 and one vector select to preserve signed zero.
    assert_eq!(ir.matches("stablehlo.add").count(), 1, "{ir}");
    assert_eq!(ir.matches("stablehlo.select").count(), 1, "{ir}");
    assert!(ir.contains("stablehlo.concatenate"), "{ir}");
}

#[test]
fn clustered_updates_need_only_one_output_mask() {
    let updates = |stride: usize| {
        let terms = (1..=96)
            .map(|i| format!("scatter(x[{i}], 128, {})", stride * ((i - 1) / 8) + 1))
            .collect::<Vec<_>>()
            .join(" + ");
        format!("x = elementof(cartpow(reals, 128))\ninputs = x\noutputs = {terms}\n")
    };
    for target in [Target::Cpu, Target::Gpu] {
        let ir = emit_for(&updates(1), target).unwrap();
        assert_eq!(ir.matches("stablehlo.select").count(), 1);
    }
    // On a single GPU lane, gaps between the groups favour separate masks.
    let sparse = emit_for(&updates(10), Target::Gpu).unwrap();
    assert!(sparse.matches("stablehlo.select").count() > 1);
}

#[test]
fn short_dense_updates_gather_direct_reads() {
    let terms = (1..=64)
        .map(|i| format!("scatter(x[{i}], 64, {})", (7 * i) % 64 + 1))
        .collect::<Vec<_>>()
        .join(" + ");
    let source = format!("x = elementof(cartpow(reals, 64))\ninputs = x\noutputs = {terms}\n");
    let ir = emit(&source).unwrap();
    assert!(ir.contains("\"stablehlo.gather\""));
    assert_eq!(ir.matches("stablehlo.select").count(), 1);
}

#[test]
fn dense_gpu_updates_gather_from_several_vectors() {
    let terms = (1..=64)
        .flat_map(|i| {
            [
                format!("scatter(a[{i}], 128, {})", 2 * i - 1),
                format!("scatter(b[{i}], 128, {})", 2 * i),
            ]
        })
        .collect::<Vec<_>>()
        .join(" + ");
    let source = format!(
        "x = elementof(cartpow(reals, 64))\na = sin.(x)\nb = exp.(x)\n\
        inputs = x\noutputs = {terms}\n"
    );
    let ir = emit_for(&source, Target::Gpu).unwrap();
    assert_eq!(ir.matches("\"stablehlo.gather\"").count(), 1);
    assert!(ir.contains("dense<[0, 64, 1, 65, 2, 66,"));
    assert_eq!(ir.matches("stablehlo.select").count(), 1);
}

#[test]
fn dense_updates_gather_a_shared_term_in_destination_order() {
    let terms = (1..=128)
        .map(|i| {
            format!(
                "scatter(x[{i}] + v[{}], 128, {})",
                (5 * i) % 128 + 1,
                (7 * i) % 128 + 1
            )
        })
        .collect::<Vec<_>>()
        .join(" + ");
    let source = format!(
        "x = elementof(cartpow(reals, 128))\nv = sin.(x)\n\
        inputs = x\noutputs = fill(0.0,128) + {terms}\n"
    );
    for target in [Target::Cpu, Target::Gpu] {
        let ir = emit_for(&source, target).unwrap();
        assert_eq!(ir.matches("stablehlo.add").count(), 1);
        assert!(ir.contains("\"stablehlo.gather\""));
        assert_eq!(ir.matches("stablehlo.select").count(), 1);
    }
}

#[test]
fn sum_with_a_runtime_position_keeps_its_mask() {
    let ir = emit(&point_updates("i")).unwrap();
    assert!(ir.contains("stablehlo.iota"), "{ir}");
    assert!(ir.contains("stablehlo.compare"), "{ir}");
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
fn repeated_axes_sum_updates_in_the_right_direction() {
    for (call, axis) in [
        ("scatter(x, 3, [1, 2, 3, 1, 2, 3])", 0),
        ("scatter0(x, 3, [0, 0, 1, 1, 2, 2])", 1),
    ] {
        let source = format!("x = elementof(cartpow(reals, 6))\ninputs = x\noutputs = {call}\n");
        let ir = emit(&source).unwrap();
        assert!(
            ir.contains(&format!("across dimensions = [{axis}]")),
            "{ir}"
        );
        assert!(!ir.contains("\"stablehlo.scatter\""), "{ir}");
        let gpu = emit_for(&source, Target::Gpu).unwrap();
        assert_eq!(gpu.contains("\"stablehlo.scatter\""), axis == 1, "{gpu}");
    }

    let irregular = emit("x = elementof(cartpow(reals, 6))\ninputs = x\noutputs = scatter(x, 3, [1, 2, 3, 1, 2, 2])\n").unwrap();
    assert!(irregular.contains("\"stablehlo.scatter\""), "{irregular}");
}

#[test]
fn repeated_runtime_indices_keep_the_check_and_scatter_the_sums() {
    let ir = emit(
        "x = elementof(cartpow(reals, 6))\ni = elementof(cartpow(integers, 3))\n\
                   inputs = (x, i)\noutputs = scatter(x, 4, i[[1, 2, 3, 1, 2, 3]])\n",
    )
    .unwrap();
    assert!(ir.contains("stablehlo.compare GE"), "{ir}");
    assert!(
        ir.contains("applies stablehlo.add across dimensions = [0]"),
        "{ir}"
    );
    assert!(
        ir.contains("tensor<3x1xi64>, tensor<3xf64>) -> tensor<4xf64>"),
        "{ir}"
    );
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

#[test]
fn large_fixed_scatter_and_cumulative_group_ids_fold() {
    let source = format!(
        "p = elementof(reals)\n\
         key = [{}1]\n\
         hits = scatter(fill(1, 4097), 3, key)\n\
         group = cumsum(ifelse.(hits .> 0, 1, 0))[key]\n\
         inputs = p\n\
         outputs = (scatter(fill(1, 4097), 2, group), p)\n",
        "1,3,".repeat(2048),
    );
    let ir = emit(&source).unwrap();
    assert!(ir.contains("dense<[2049, 2048]>"));
    assert!(!ir.contains("stablehlo.scatter"));
    assert!(!ir.contains("stablehlo.while"));
    assert!(!ir.contains("runtime_status"));
}

#[test]
fn repeated_integer_gathers_keep_one_copy_of_the_block() {
    let ir = emit(
        "p = elementof(reals)\ninputs = p\n\
         outputs = (cumsum([1, 2, 2])[[1, 2, 3, 1, 2, 3]], p)\n",
    )
    .unwrap();
    assert!(ir.contains("dense<[1, 3, 5]>"));
    assert!(ir.contains("stablehlo.broadcast_in_dim"));
}

#[test]
fn fixed_cumulative_indices_respect_lane_boundaries_and_selector_checks() {
    let ir = emit(
        "p = elementof(reals)\ninputs = p\n\
         outputs = (cumsum.([[1, 2, 4], [3, 4, 2]]), p)\n",
    )
    .unwrap();
    assert!(ir.contains("dense<[[1, 3, 7], [3, 7, 9]]>"));
    let invalid = |indices| {
        emit(&format!(
            "x = elementof(cartpow(reals, 3))\ninputs = x\noutputs = x[{indices}]\n"
        ))
        .unwrap_err()
    };
    assert_eq!(invalid("cumsum([1, 3])"), invalid("[1, 4]"));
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
