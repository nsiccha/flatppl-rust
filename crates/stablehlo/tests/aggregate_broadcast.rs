//! Aggregation contracts model axes, never the enclosing callable's batch axes.

fn emit(source: &str) -> String {
    emit_for(
        source,
        flatppl_stablehlo::Target::Cpu,
        flatppl_stablehlo::Dtype::F32,
    )
}

fn emit_for(
    source: &str,
    target: flatppl_stablehlo::Target,
    dtype: flatppl_stablehlo::Dtype,
) -> String {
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
    flatppl_stablehlo::emit(
        &lowered,
        flatppl_stablehlo::Mode::LogDensity,
        &flatppl_stablehlo::EmitOptions {
            restrict_enzyme_compatible: false,
            target,
            dtype,
            ..Default::default()
        },
    )
    .expect("aggregate inside a callable broadcast must emit")
}

#[test]
fn batched_aggregation_keeps_the_batch_and_output_axes() {
    let ir = emit(
        "flatppl_compat = \"0.1\"\n\
         matrices = elementof(cartpow(cartpow(reals, [2, 3]), 4))\n\
         columns(a) = aggregate(sum, [.j], a[.i, .j])\n\
         inputs = (matrices)\noutputs = columns.(matrices)\n",
    );
    assert!(ir.contains("-> tensor<4x3xf32>"), "{ir}");
    assert_eq!(ir.matches("stablehlo.reduce(").count(), 1, "{ir}");
    assert!(ir.contains("across dimensions = [2]"), "{ir}");
}

#[test]
fn independent_reductions_pack_without_reducing_the_batch_axis() {
    let ir = emit(
        r#"
flatppl_compat = "0.1"
a = elementof(cartpow(cartpow(reals, 4), 3))
b = elementof(cartpow(cartpow(reals, 4), 3))
mapped(x) = exp.(sin.(x) .+ cos.(x)) ./ (1.0 .+ exp.(-x))
combined(x, y) = sum(mapped(x)) + sum(mapped(y))
inputs = (a, b)
outputs = combined.(a, b)
"#,
    );
    assert_eq!(ir.matches("stablehlo.reduce(").count(), 1, "{ir}");
    assert!(ir.contains("across dimensions = [2]"), "{ir}");
    assert!(ir.contains("tensor<2x3x4xf32>"), "{ir}");
    assert!(ir.contains("-> tensor<3xf32>"), "{ir}");
}

#[test]
fn input_vector_uses_one_ordered_gather() {
    let ir = emit(
        r#"
points = elementof(cartpow(reals, [7, 2, 3]))
inputs = points
outputs = [points[4, :, :], points[1, :, :], points[4, :, :], points[2, :, :], points[1, :, :]]
"#,
    );
    assert_eq!(ir.matches("\"stablehlo.gather\"").count(), 1, "{ir}");
    assert!(!ir.contains("stablehlo.concatenate"), "{ir}");
    assert!(ir.contains("-> tensor<5x2x3xf32>"), "{ir}");
    assert!(ir.contains("dense<[3, 0, 3, 1, 0]>"), "{ir}");
}

#[test]
fn computed_vector_selections_keep_the_concat_boundary() {
    let ir = emit(
        r#"
points = elementof(cartpow(reals, [7, 2, 3]))
mapped = exp.(points)
inputs = points
outputs = [mapped[4, :, :], mapped[1, :, :], mapped[4, :, :]]
"#,
    );
    assert!(!ir.contains("\"stablehlo.gather\""), "{ir}");
    assert!(ir.contains("stablehlo.concatenate"), "{ir}");
    assert!(ir.contains("-> tensor<3x2x3xf32>"), "{ir}");
}

#[test]
fn long_permutations_of_computed_scalars_pack_as_one_gather() {
    let slices = (0..16)
        .map(|i| format!("y[{}]", (i * 7) % 13 + 1))
        .collect::<Vec<_>>()
        .join(", ");
    let ir = emit(&format!(
        "x = elementof(cartpow(reals, 13))\ny = exp.(x)\n\
        inputs = x\noutputs = [{slices}]\n"
    ));
    assert_eq!(ir.matches("\"stablehlo.gather\"").count(), 1);
    assert!(
        ir.contains("dense<[0, 7, 1, 8, 2, 9, 3, 10, 4, 11, 5, 12, 6, 0, 7, 1]>"),
        "{ir}"
    );
}

#[test]
fn batched_input_vector_uses_one_ordered_gather() {
    let ir = emit(
        r#"
select(x) = [x[4], x[1], x[4], x[2], x[1]]
mapped(x) = select.(x)
points = elementof(cartpow(cartpow(cartpow(reals, 7), 3), 2))
inputs = points
outputs = mapped.(points)
"#,
    );
    assert_eq!(ir.matches("\"stablehlo.gather\"").count(), 1, "{ir}");
    assert!(!ir.contains("stablehlo.concatenate"), "{ir}");
    assert!(ir.contains("-> tensor<2x3x5xf32>"), "{ir}");
}

#[test]
fn batched_input_cat_uses_one_ordered_gather() {
    let ir = emit(
        r#"
pick(x) = cat([x[4, :, :]], [x[1, :, :]], [x[4, :, :]], [x[2, :, :]], [x[1, :, :]])
mapped(x) = pick.(x)
points = elementof(cartpow(cartpow(cartpow(reals, [7, 2, 3]), 3), 2))
inputs = points
outputs = mapped.(points)
"#,
    );
    assert_eq!(ir.matches("\"stablehlo.gather\"").count(), 1, "{ir}");
    assert!(!ir.contains("stablehlo.concatenate"), "{ir}");
    assert!(ir.contains("-> tensor<2x3x5x2x3xf32>"), "{ir}");
}

#[test]
fn input_cat_keeps_existing_gather_boundaries() {
    // A one-element selection lowers to a slice and adds no gather.
    for (selection, gathers) in [("x[[3]]", 2), ("x[[1, 4]]", 2)] {
        let ir = emit(&format!(
            r#"
pick(x) = cat([x[4]], [x[1]], {selection}, [x[2]], [x[1]])
points = elementof(cartpow(cartpow(reals, 7), 3))
inputs = points
outputs = pick.(points)
"#,
        ));
        assert_eq!(ir.matches("\"stablehlo.gather\"").count(), gathers, "{ir}");
        assert_eq!(ir.matches("stablehlo.concatenate").count(), 1, "{ir}");
    }
}

#[test]
fn regular_selections_keep_horizontal_packing_boundaries() {
    let ir = emit(
        r#"
mapped(x) = exp.(sin.(x) .+ cos.(x)) ./ (1.0 .+ exp.(-x))
pick(x) = sum(mapped(x[[1, 2, 3]]) .+ mapped(x[[4, 5, 6]]))
points = elementof(cartpow(cartpow(reals, 7), 3))
inputs = points
outputs = pick.(points)
"#,
    );
    assert_eq!(ir.matches("stablehlo.sine ").count(), 2, "{ir}");
}

#[test]
fn shared_singleton_gathers_form_an_input_packet() {
    let ir = emit(
        r#"
mapped(x) = exp.(x) .* sin.(x) .+ cos.(x)
points = elementof(cartpow(reals, [3, 7]))
a = points[:, [5]]
b = points[:, [1]]
c = points[:, [7]]
d = points[:, [3]]
e = points[:, [6]]
inputs = points
outputs = (a, b, c, d, e, mapped(a), mapped(b), mapped(c), mapped(d), mapped(e))
"#,
    );
    assert!(!ir.contains("stablehlo.concatenate"), "{ir}");
    assert!(!ir.contains("stablehlo.transpose"), "{ir}");
    assert_eq!(ir.matches("stablehlo.exponential").count(), 1, "{ir}");
}

#[test]
fn large_static_input_selections_do_not_truncate_to_i32() {
    for expression in ["[x[2147483649], x[1]]", "cat([x[2147483649]], [x[1]])"] {
        let ir = emit(&format!(
            r#"
select(x) = {expression}
points = elementof(cartpow(cartpow(reals, 2147483649), 2))
inputs = points
outputs = select.(points)
"#,
        ));
        assert!(ir.contains("[0:2, 2147483648:2147483649]"), "{ir}");
        assert!(!ir.contains("\"stablehlo.gather\""), "{ir}");
    }
}

#[test]
fn independent_sums_share_a_reducer_before_dependent_uses() {
    let ir = emit(
        r#"
flatppl_compat = "0.1"
x = elementof(cartpow(reals, 128))
a = sum(exp.(x))
b = sum(x .* x)
c = sum(sin.(x .+ a))
inputs = x
outputs = (a, c, b)
"#,
    );
    assert_eq!(ir.matches("\"stablehlo.reduce\"").count(), 1, "{ir}");
    assert_eq!(ir.matches("stablehlo.reduce(").count(), 1, "{ir}");
    assert!(ir.contains("-> (tensor<f32>, tensor<f32>)"), "{ir}");
    assert!(
        ir.find("\"stablehlo.reduce\"") < ir.find("stablehlo.sine"),
        "{ir}"
    );
}

#[test]
fn float32_gather_sum_stays_separate_from_the_index_check() {
    let ir = emit(
        "t = [0.125, 0.25, 0.5, 1.0]\ni = external(cartpow(integers, 1024))\n\
        inputs = i\noutputs = sum(get0(t, i))",
    );
    assert!(ir.contains("\"stablehlo.gather\""), "{ir}");
    assert_eq!(ir.matches("stablehlo.reduce(").count(), 2, "{ir}");
}

#[test]
fn mixed_reductions_keep_their_operators_and_support_predicate() {
    let ir = emit(
        "x = elementof(cartpow(reals, 128))\nv = x .* x\ninputs = x\n\
         outputs = (sum(v), minimum(v), maximum(v), lall(x .>= 0.0))",
    );
    assert_eq!(ir.matches("\"stablehlo.reduce\"").count(), 1, "{ir}");
    assert!(!ir.contains("stablehlo.reduce("), "{ir}");
    for (j, op) in ["add", "minimum", "maximum", "and"].iter().enumerate() {
        let ty = if j == 3 { "i1" } else { "f32" };
        assert!(
            ir.contains(&format!("stablehlo.{op} %a{j}, %b{j} : tensor<{ty}>")),
            "{ir}"
        );
    }
}

#[test]
fn adding_an_extremum_does_not_split_an_existing_sum_group() {
    for last in ["sum(exp.(x))", "minimum(x)"] {
        let ir = emit(&format!(
            "x = elementof(cartpow(reals, 128))\ninputs = x\n\
             outputs = (sum(x), sum(x .* x), sum(sin.(x)), sum(cos.(x)), {last})"
        ));
        assert_eq!(ir.matches("\"stablehlo.reduce\"").count(), 1, "{ir}");
        assert!(!ir.contains("stablehlo.reduce("), "{ir}");
    }
}

#[test]
fn support_reduction_pairs_respect_target_and_dependency_limits() {
    use flatppl_stablehlo::{Dtype, Target};
    let fused = |target, n, terms| {
        let source = format!(
            "x = elementof(cartpow(reals, {n}))\nok = lany(x .> 0.0)\ninputs = x\n\
             outputs = ifelse(ok, sum({terms}), -1.0)"
        );
        emit_for(&source, target, Dtype::F64).contains("\"stablehlo.reduce\"")
    };
    assert!(fused(Target::Cpu, 128, "x .* x"));
    assert!(!fused(Target::Cpu, 2049, "x .* x"));
    assert!(!fused(Target::Gpu, 128, "x .* x"));
    assert!(!fused(Target::Gpu, 256, "x .* x"));
    assert!(!fused(Target::Gpu, 256, "x"));
    assert!(!fused(Target::Cpu, 128, "log.(ifelse.(ok, x, 1.0))"));
}

#[test]
fn products_share_a_reducer_only_with_equal_widths() {
    let ir = emit(
        r#"
flatppl_compat = "0.1"
x = elementof(cartpow(reals, 128))
y = elementof(cartpow(reals, 64))
inputs = (x, y)
outputs = (sum(x .* x), sum(y .* y), prod(sin.(x)))
"#,
    );
    assert_eq!(ir.matches("\"stablehlo.reduce\"").count(), 1, "{ir}");
    assert!(ir.contains("stablehlo.multiply %a1, %b1"), "{ir}");
    assert_eq!(ir.matches("stablehlo.reduce(").count(), 1, "{ir}");
    assert!(
        ir.contains("(tensor<64xf32>, tensor<f32>) -> tensor<f32>"),
        "{ir}"
    );
}

#[test]
fn fused_mask_counts_and_products_keep_integer_arithmetic() {
    let ir = emit(
        "x = elementof(cartpow(reals, 128))\nv = x .> 0.0\ninputs = x\n\
                   outputs = (sum(v), prod(v), lall(v))",
    );
    assert!(ir.contains("stablehlo.add %a0, %b0 : tensor<i32>"), "{ir}");
    assert!(
        ir.contains("stablehlo.multiply %a1, %b1 : tensor<i32>"),
        "{ir}"
    );
    assert!(ir.contains("stablehlo.and %a2, %b2 : tensor<i1>"), "{ir}");
}

#[test]
fn guarded_logs_check_each_lane_before_the_map() {
    let source = "x = elementof(cartpow(reals, 128))\nok = lall(x .> 0.0)\n\
                  inputs = x\noutputs = sum(log.(ifelse.(ok, x, 1.0)))";
    let ir = emit(source);
    let guard = ir.find("stablehlo.select ").unwrap();
    let log = ir.find("stablehlo.log ").unwrap();
    let reduce = ir
        .find("\"stablehlo.reduce\"")
        .unwrap_or_else(|| panic!("{ir}"));
    assert!(guard < log && log < reduce, "{ir}");
    assert!(ir[reduce..].contains("stablehlo.select "), "{ir}");
    assert!(emit(&source.replace("x .> 0.0", "0.0 .< x")).contains("\"stablehlo.reduce\""));
    // Keep an unsafe domain, a non-neutral fallback and a different operand separate.
    for fallback in [
        source.replace("> 0.0", "> -1.0"),
        source.replace("x, 1.0", "x, 2.0"),
        source.replace("ok, x,", "ok, -x,"),
    ] {
        assert!(
            !emit(&fallback).contains("\"stablehlo.reduce\""),
            "{fallback}"
        );
    }
}

#[test]
fn logsumexp_shares_one_pass_only_for_bounded_or_shifted_terms() {
    for (terms, maxima) in [
        ("sin.(x)", 0),
        ("x .- maximum(x)", 1),
        ("x .- minimum(x)", 1),
        ("x", 1),
    ] {
        let ir = emit(&format!(
            "x = elementof(cartpow(reals, 128))\nv = {terms}\ninputs = x\noutputs = (logsumexp(v), sum(v))"
        ));
        assert_eq!(ir.matches("stablehlo.maximum").count(), maxima, "{ir}");
        assert_eq!(
            ir.contains("stablehlo.add %a1, %b1") && ir.contains("stablehlo.add %a0, %b0"),
            matches!(terms, "sin.(x)" | "x .- maximum(x)"),
            "{ir}"
        );
    }
}

#[test]
fn unequal_segment_sums_share_one_reduction() {
    let ir = emit(
        r#"
flatppl_compat = "0.1"
planes(a) = aggregate(sum, [.k, .j], a[.i, .j, .k])
sums(x) = [planes(x[[1, 3, 1], :, :]), planes(x[[7, 2], :, :]), planes(x[[4], :, :])]
points = elementof(cartpow(cartpow(reals, [7, 2, 3]), 3))
inputs = points
outputs = sums.(points)
"#,
    );
    assert_eq!(ir.matches("stablehlo.reduce(").count(), 1, "{ir}");
    assert_eq!(ir.matches("\"stablehlo.gather\"").count(), 1, "{ir}");
}

#[test]
fn sequential_segments_keep_padding_as_a_tensor_view() {
    let ir = emit(
        r#"
flatppl_compat = "0.1"
planes(a) = aggregate(sum, [.k, .j], a[.i, .j, .k])
sums(x) = [planes(x[[1, 2, 3], :, :]), planes(x[[4, 5, 6], :, :]), planes(x[[7, 8], :, :])]
points = elementof(cartpow(cartpow(reals, [8, 2, 3]), 2))
inputs = points
outputs = sums.(points)
"#,
    );
    assert_eq!(ir.matches("stablehlo.reduce(").count(), 1, "{ir}");
    assert!(!ir.contains("\"stablehlo.gather\""), "{ir}");
    assert!(ir.contains("dims = [1, 0, 2, 3, 4]"), "{ir}");
    assert!(ir.contains("tensor<3x2x3x2x3xf32>"), "{ir}");
    assert!(ir.contains("across dimensions = [2]"), "{ir}");
}

#[test]
fn computed_selection_sums_and_products_keep_distinct_identities() {
    let ir = emit(
        r#"
segments(x) = [prod([x[1], x[3], x[1]]), prod([x[7], x[2]]),
               sum([x[4], x[5]]), sum([x[6], x[2], x[6]])]
mapped(x) = segments(-x)
points = elementof(cartpow(cartpow(reals, 7), 3))
inputs = points
outputs = mapped.(points)
"#,
    );
    assert_eq!(ir.matches("applies stablehlo.add").count(), 1, "{ir}");
    assert_eq!(ir.matches("applies stablehlo.multiply").count(), 1, "{ir}");
    assert_eq!(ir.matches("stablehlo.slice").count(), 4, "{ir}");
}

#[test]
fn mixed_source_products_share_one_reduction() {
    let ir = emit(
        r#"
segments(x, y, z) = [prod(cat([z[7]], [y[2]], [x[2]])), prod([x[1], z[3], x[1]]),
                     prod([z[6], z[2], z[6]])]
mapped(p) = segments(-p[[1, 2, 3, 4, 5, 6, 7]], 2 * p[[1, 2, 3, 4, 5, 6, 7, 8]], 3 * p)
points = elementof(cartpow(cartpow(reals, 9), 3))
inputs = points
outputs = mapped.(points)
"#,
    );
    assert_eq!(ir.matches("applies stablehlo.multiply").count(), 1, "{ir}");
}

#[test]
fn reductions_keep_their_order_around_a_scatter_region() {
    let ir = emit(
        "x = elementof(cartpow(reals, 32))\ni = elementof(cartpow(integers, 32))\n\
         inputs = (x, i)\noutputs = (sum(x), scatter(x, 32, i), prod(x))",
    );
    assert!(ir.contains("\"stablehlo.scatter\""), "{ir}");
    assert!(!ir.contains("\"stablehlo.reduce\""), "{ir}");
}

#[test]
fn segment_packing_keeps_variadic_reductions_on_both_sides() {
    // All six reductions have width 32. Only the middle pair packs as segments.
    let indices = |first| {
        (first..=64)
            .step_by(2)
            .map(|i| i.to_string())
            .collect::<Vec<_>>()
            .join(",")
    };
    let ir = emit(&format!(
        "x = elementof(cartpow(reals, 32))\ny = elementof(cartpow(reals, 64))\n\
         z = y .+ sum(x)\nv = x .+ sum(z[[{}]])\ninputs = (x, y)\n\
         outputs = (prod(x), sum(v), sum(z[[{}]]), prod(v))",
        indices(1),
        indices(2),
    ));
    let stages = ir.split("\"stablehlo.reduce\"").collect::<Vec<_>>();
    assert_eq!(stages.len(), 3, "{ir}");
    assert_eq!(ir.matches("stablehlo.reduce(").count(), 1, "{ir}");
    assert!(stages[1].contains("stablehlo.reduce("), "{ir}");
}

#[test]
fn dependent_segment_source_stays_after_its_reduction() {
    let ir = emit(
        r#"
p = elementof(cartpow(reals, 7))
a = prod(p[[1, 3, 1]])
b = a * p
inputs = p
outputs = (a, prod([p[7], b[2]]))
"#,
    );
    assert_eq!(ir.matches("applies stablehlo.multiply").count(), 2, "{ir}");
}

#[test]
fn segment_packing_retains_dynamic_shared_splat_and_overpadded_selections() {
    for (outputs, count) in [
        ("(sum(x[index]), sum(x[[2, 3]]))", 2),
        ("(sum(selected), sum(x[[2, 3]]), selected)", 2),
        ("(sum(x[fill(1, 3)]), sum(x[[2, 3]]))", 2),
        (
            "(sum(x[[1]]), sum(x[[2, 3]]), sum(x[[1, 2, 3, 4, 5, 6, 7]]))",
            3,
        ),
        (
            "(sum(x[[1, 3]]), sum(x[[2, 4]]), sum([x[1], y[2], x[3], y[4], x[5], y[6], x[7], y[1], x[2], y[3]]))",
            2,
        ),
    ] {
        let ir = emit(&format!(
            "x = elementof(cartpow(reals, 7))\n\
             index = elementof(cartpow(posintegers, 3))\n\
             selected = x[[1, 4, 1]]\n\
             y = -x\n\
             inputs = (x, index)\noutputs = {outputs}\n"
        ));
        assert_eq!(ir.matches("applies stablehlo.add").count(), count, "{ir}");
    }
}

#[test]
fn ragged_segment_sums_pack_by_width_class_on_cpu_f32() {
    use flatppl_stablehlo::{Dtype, Target};
    // Five sums of runs from one source of `size` elements reread 5 * size.
    let runs = |lengths: &[usize], size: usize, target, dtype| {
        let mut start = 1;
        let sums = lengths
            .iter()
            .map(|&length| {
                let rows = (start..start + length)
                    .map(|i| i.to_string())
                    .collect::<Vec<_>>();
                start += length;
                format!("sum(x[[{}]])", rows.join(", "))
            })
            .collect::<Vec<_>>();
        emit_for(
            &format!(
                "x = elementof(cartpow(reals, {size}))\ninputs = x\noutputs = ({})\n",
                sums.join(", ")
            ),
            target,
            dtype,
        )
    };
    let reductions = |ir: &str| ir.matches("stablehlo.reduce(").count();
    let ragged = [29, 2, 3, 1, 2];
    // Padding to 29 rows would quadruple the live rows. On CPU in f32 with
    // 10,000 reread elements the long run keeps its own reduction and the
    // short runs stack as padded slices.
    let split = runs(&ragged, 2000, Target::Cpu, Dtype::F32);
    assert_eq!(reductions(&split), 2, "{split}");
    assert!(!split.contains("\"stablehlo.gather\""), "{split}");
    // Below the work bound, in f64 and on GPU each run keeps its reduction.
    for (size, target, dtype) in [
        (1999, Target::Cpu, Dtype::F32),
        (2000, Target::Cpu, Dtype::F64),
        (2000, Target::Gpu, Dtype::F32),
    ] {
        let unsplit = runs(&ragged, size, target, dtype);
        assert_eq!(reductions(&unsplit), 5, "{unsplit}");
    }
    // Within the padding bound both targets keep one reduction. CPU gathers
    // the contiguous runs; GPU stacks them as padded slices.
    for (target, gathered) in [(Target::Cpu, true), (Target::Gpu, false)] {
        let packed = runs(&[2, 3, 1, 2], 40, target, Dtype::F32);
        assert_eq!(reductions(&packed), 1, "{packed}");
        assert_eq!(
            packed.contains("\"stablehlo.gather\""),
            gathered,
            "{packed}"
        );
    }
    // Runs that skip rows keep the gather on GPU too.
    let gapped = emit_for(
        "x = elementof(cartpow(reals, 9))\ninputs = x\n\
         outputs = (sum(x[[1, 3]]), sum(x[[4, 5, 7]]), sum(x[[8]]))\n",
        Target::Gpu,
        Dtype::F32,
    );
    assert_eq!(reductions(&gapped), 1, "{gapped}");
    assert!(gapped.contains("\"stablehlo.gather\""), "{gapped}");
}

#[test]
fn sliced_consumers_pack_within_each_source_tensor() {
    let ir = emit(
        r#"
flatppl_compat = "0.1"
x = elementof(cartpow(reals, 4))
y = elementof(cartpow(reals, 5))
a = exp.(x)
b = exp.(y)
f(z) = ((z * z + 1.0) * z + 2.0) * z + 3.0
inputs = (x, y)
outputs = (f(a[1]) + f(a[2]) + f(a[3]) + f(a[4]), f(b[1]) + f(b[2]) + f(b[3]) + f(b[4]))
"#,
    );
    let multiplies: Vec<_> = ir
        .lines()
        .filter(|line| line.contains("stablehlo.multiply"))
        .collect();
    assert_eq!(multiplies.len(), 6, "{ir}");
    assert!(
        multiplies
            .iter()
            .all(|line| line.ends_with("tensor<4xf32>")),
        "{ir}"
    );
}

#[test]
fn singleton_broadcasts_share_irregular_gathers() {
    let source = r#"
score(t) = sum(
    2.0 * [t[26]] * exp(t[1]) * exp(t[3])
  + 3.0 * [t[26]] * exp(t[3]) * exp(t[8])
  + 4.0 * [t[26]] * exp(t[7]) * exp(t[11])
  + 5.0 * [t[26]] * exp(t[10]) * exp(t[13])
  + 6.0 * [t[26]] * exp(t[17]) * exp(t[10])
  + 7.0 * [t[26]] * exp(t[20]) * exp(t[3])
  + 8.0 * [t[26]] * exp(t[22]) * exp(t[24])
  + 9.0 * [t[26]] * exp(t[25]) * exp(t[23])
)
points = elementof(cartpow(cartpow(reals, 26), 3))
inputs = points
outputs = score.(points)
"#;
    let ir = emit(source);
    // One gather selects exponential inputs. The second shares both irregular
    // selections, including repeated and out-of-order lanes, before broadcasting.
    assert_eq!(ir.matches("\"stablehlo.gather\"").count(), 2, "{ir}");
    // Arithmetic consumers do not meet the view-only profitability condition.
    let scalar = emit(&source.replace("[t[26]]", "t[26]"));
    assert_eq!(
        scalar.matches("\"stablehlo.gather\"").count(),
        3,
        "{scalar}"
    );
}

#[test]
fn singleton_broadcasts_share_short_selections() {
    let source = r#"
score(t) = sum(
    2.0 * [t[12]] * exp(t[1]) * exp(t[3])
  + 3.0 * [t[12]] * exp(t[3]) * exp(t[8])
  + 4.0 * [t[12]] * exp(t[7]) * exp(t[11])
)
points = elementof(cartpow(cartpow(reals, 12), 3))
inputs = points
outputs = score.(points)
"#;
    let ir = emit(source);
    assert_eq!(ir.matches("\"stablehlo.gather\"").count(), 2, "{ir}");
    let scalar = emit(&source.replace("[t[12]]", "t[12]"));
    assert_eq!(
        scalar.matches("\"stablehlo.gather\"").count(),
        1,
        "{scalar}"
    );
}

#[test]
fn short_selection_sharing_keeps_large_static_indices() {
    let source = r#"
score(t) = sum(
    2.0 * [t[2]] * t[2147483649] * t[3]
  + 3.0 * [t[2]] * t[3] * t[8]
  + 4.0 * [t[2]] * t[7] * t[11]
)
points = elementof(cartpow(cartpow(reals, 2147483649), 3))
inputs = points
outputs = score.(points)
"#;
    let small = emit(&source.replace("2147483649", "12"));
    assert_eq!(small.matches("\"stablehlo.gather\"").count(), 1, "{small}");
    let ir = emit(source);
    assert!(ir.contains("2147483648:2147483649"), "{ir}");
    assert!(!ir.contains("\"stablehlo.gather\""), "{ir}");
}

#[test]
fn nested_batched_variance_keeps_fixed_selectors_and_captured_operands() {
    let ir = emit(
        "flatppl_compat = \"0.1\"\n\
         matrices = elementof(cartpow(cartpow(cartpow(reals, [2, 3]), 4), 5))\n\
         weights = external(cartpow(reals, 3))\n\
         variance(a) = aggregate(var, [], a[2, .j] * weights[.j])\n\
         group(xs) = variance.(xs)\n\
         inputs = (matrices, weights)\noutputs = group.(matrices)\n",
    );
    assert!(ir.contains("-> tensor<5x4xf32>"), "{ir}");
    assert_eq!(ir.matches("stablehlo.reduce(").count(), 2, "{ir}");
}

#[test]
fn stack_constructors_change_cell_axes_not_batch_axes() {
    for (constructor, expected) in [("rowstack", "4x2x3"), ("colstack", "4x3x2")] {
        let ir = emit(&format!(
            "flatppl_compat = \"0.1\"\n\
             rows = elementof(cartpow(cartpow(reals, 3), 4))\n\
             stack(x) = {constructor}([x, x .+ 1.0])\n\
             inputs = (rows)\noutputs = stack.(rows)\n"
        ));
        assert!(ir.contains(&format!("-> tensor<{expected}xf32>")), "{ir}");
    }
}

#[test]
fn addaxes_inserts_leading_axes_after_the_batch_prefix() {
    let ir = emit(
        "flatppl_compat = \"0.1\"\n\
         rows = elementof(cartpow(cartpow(reals, 3), 4))\n\
         as_row(x) = addaxes(x, 1, 0)\n\
         inputs = (rows)\noutputs = as_row.(rows)\n",
    );
    assert!(ir.contains("-> tensor<4x1x3xf32>"), "{ir}");
}

#[test]
fn a_shared_invariant_broadcast_keeps_each_callers_batch_shape() {
    let ir = emit(
        r#"
x = elementof(reals)
a = external(reals)
rates = broadcast(z -> exp(z), [x, x + 1.0])
L = likelihoodof(functionof(Normal(rates[1] + rates[2], 1.0)), 0.0)
f = t -> logdensityof(L, record(x = a)) + t
o1 = broadcast(f, [1.0, 2.0, 3.0])
o2 = broadcast(f, [1.0, 2.0, 3.0, 4.0])
inputs = a
outputs = (o1, o2)
"#,
    );
    assert!(ir.contains("-> (tensor<3xf32>, tensor<4xf32>)"), "{ir}");
}
