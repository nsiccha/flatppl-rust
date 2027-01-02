use flatppl_stablehlo::{Dtype, EmitOptions, Mode};

fn emit(source: &str, dtype: Dtype) -> String {
    let mut module = flatppl_syntax::parse(source).unwrap();
    let diagnostics = flatppl_infer::infer(&mut module);
    assert!(diagnostics.is_empty(), "{diagnostics:?}");
    let module = flatppl_determinizer::determinize(&module).unwrap();
    flatppl_stablehlo::emit(
        &module,
        Mode::LogDensity,
        &EmitOptions {
            dtype,
            ..Default::default()
        },
    )
    .unwrap()
}

fn assert_fixed_values(ir: &str, values: &[f64], dtype: Dtype) {
    use std::fmt::Write;
    let mut bits = String::new();
    for &value in values {
        let bytes = match dtype {
            Dtype::F32 => (value as f32).to_le_bytes().to_vec(),
            Dtype::F64 => value.to_le_bytes().to_vec(),
        };
        for byte in bytes {
            write!(bits, "{byte:02X}").unwrap();
        }
    }
    assert!(ir.contains(&format!("dense<\"0x{bits}\">")), "{ir}");
    assert!(!ir.contains("stablehlo.gather"), "{ir}");
}

#[test]
fn a_missing_indicator_index_scores_zero_without_an_index_error() {
    let source = "x=elementof(cartpow(reals,16))\nj=elementof(integers)\n\
                  inputs=(x,j)\noutputs=sum(ifelse.(indicesof(x) .== j,x,0.0))";
    for dtype in [Dtype::F32, Dtype::F64] {
        let ir = emit(source, dtype);
        assert!(
            ir.contains("stablehlo.gather") && !ir.contains("runtime_status"),
            "{ir}"
        );
        let outside = emit(
            "x=[1.0,2.0]\noutputs=sum(ifelse.(indicesof(x) .== 3,x,0.0))",
            dtype,
        );
        assert!(!outside.contains("runtime_status"), "{outside}");
        assert!(
            outside.contains("dense<0.0>") && !outside.contains("stablehlo.gather"),
            "{outside}"
        );
    }
}

#[test]
fn clipping_before_an_overflow_does_not_prove_a_gather_in_bounds() {
    // At j = i32::MAX, adding one wraps before the upper clip.
    let source = "x=elementof(cartpow(reals,16))\nj=elementof(integers)\n\
                  inputs=(x,j)\noutputs=x[min(max(j,0)+1,16)]";
    assert!(emit(source, Dtype::F32).contains("runtime_status"));
}

#[test]
fn builtin_broadcast_indexes_each_held_vector_cell() {
    for (head, indices) in [("get", "[1,2,1,2,3,1]"), ("get0", "[0,1,0,1,2,0]")] {
        for dtype in [Dtype::F32, Dtype::F64] {
            let source = format!(
                "mu=[10.0,20.0,30.0,40.0]\np=elementof(reals)\ninputs=p\noutputs={head}.([mu],{indices})"
            );
            assert_fixed_values(
                &emit(&source, dtype),
                &[10., 20., 10., 20., 30., 10.],
                dtype,
            );
            let live = source.replace("inputs=p", "inputs=mu");
            let ir = emit(&live, dtype);
            assert!(ir.contains("stablehlo.gather"), "{ir}");
            let ty = match dtype {
                Dtype::F32 => "tensor<6xf32>",
                Dtype::F64 => "tensor<6xf64>",
            };
            assert!(ir.contains(ty), "{ir}");
            let paired = format!(
                "p=elementof(reals)\ninputs=p\noutputs={head}.([[10.0,20.0],[30.0,40.0]],{})",
                if head == "get" { "[2,1]" } else { "[1,0]" }
            );
            assert_fixed_values(&emit(&paired, dtype), &[20., 30.], dtype);
        }
    }
}

#[test]
fn concatenated_fills_repeat_adjacent_elements_by_block() {
    let source = "x = elementof(cartpow(reals, 5))\ninputs = x\n\
        y = exp.(x)\noutputs = cat(fill(y[2], 7), fill(y[3], 7), fill(y[4], 7))";
    for dtype in [Dtype::F32, Dtype::F64] {
        let ir = emit(source, dtype);
        assert!(ir.contains("tensor<3x7xf"), "{ir}");
        assert!(!ir.contains("stablehlo.concatenate"), "{ir}");
    }

    for mixed in [
        source.replace("y[3]", "x[3]"),
        source.replace("y[3]", "y[4]"),
        source.replace("y[3], 7", "y[3], 2"),
    ] {
        assert!(emit(&mixed, Dtype::F64).contains("stablehlo.concatenate"));
    }
}

#[test]
fn repeated_fixed_values_share_an_expensive_map_and_keep_the_output_shape() {
    let source = "x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]\n\
        d = (addaxes(x, 0, 1) .- addaxes(x, 1, 0)).^2\n\
        p = elementof(reals)\ninputs = p\noutputs = exp.(d ./ p)";
    let ir = emit(source, Dtype::F64);
    assert!(
        ir.lines()
            .any(|l| l.contains("stablehlo.exponential") && l.ends_with("tensor<8xf64>"))
    );
    assert!(ir.contains("stablehlo.optimization_barrier"));
    assert!(ir.contains("dense<[0, 1, 2, 3, 4, 5, 6, 7, 1, 0, 1, 2"));
    assert!(ir.contains("-> tensor<8x8xf64>"));

    let live = source.replace("inputs = p", "inputs = (p, x)");
    assert!(!emit(&live, Dtype::F64).contains("stablehlo.gather"));
    assert!(!emit(source, Dtype::F32).contains("stablehlo.gather"));
}

#[test]
fn repeated_design_rows_share_the_logistic_but_live_rows_do_not() {
    let source = format!(
        "x = [{}1.0]\nb = elementof(cartpow(reals, 1))\na = elementof(reals)\n\
         inputs = (a,b)\noutputs = invlogit.(a .+ colstack([x]) * b)",
        "1.0, 3.0, 2.0, ".repeat(21)
    );
    let live = source.replace("inputs = (a,b)", "inputs = (a,b,x)");
    for (model, rows) in [(&source, 3), (&live, 64)] {
        let ir = emit(model, Dtype::F64);
        assert!(
            ir.lines().any(|line| line.contains("stablehlo.logistic")
                && line.ends_with(&format!("tensor<{rows}xf64>"))),
            "{ir}"
        );
    }
}

#[test]
fn sharing_a_map_preserves_signed_zero_and_operand_order() {
    let source = format!(
        "x = [{}1.0]\np = elementof(reals)\ninputs = p\noutputs = sin.(p .- x)",
        "0.0, -0.0, 3.0, 1.0, ".repeat(16)
    );
    let ir = emit(&source, Dtype::F64);
    assert!(ir.contains("dense<[0, 1, 2, 3, 0, 1, 2, 3"));
    assert!(
        ir.lines()
            .any(|l| l.contains("stablehlo.sine") && l.ends_with("tensor<4xf64>"))
    );
}

#[test]
fn lag_matrix_is_fixed_before_backend_compilation() {
    let source = "y = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0]\n\
        times = indicesof(zeros(4)) .+ 3\n\
        lagged(t) = y[t .- indicesof(zeros(3))]\n\
        X = rowstack(lagged.(times))\n\
        p = elementof(cartpow(reals, 3))\ninputs = p\noutputs = X * p";
    for dtype in [Dtype::F32, Dtype::F64] {
        assert_fixed_values(
            &emit(source, dtype),
            &[30., 20., 10., 40., 30., 20., 50., 40., 30., 60., 50., 40.],
            dtype,
        );
    }
}

#[test]
fn fixed_indices_stay_known_across_broadcast_cells() {
    let source = "xs = [1, 3, 1, 1]\nbins = indicesof(ones(3))\n\
        count(k) = sum(ifelse.(xs .== k, 1, 0))\n\
        p = elementof(reals)\ninputs = p\noutputs = real.(count.(bins))";
    for dtype in [Dtype::F32, Dtype::F64] {
        assert_fixed_values(&emit(source, dtype), &[3., 0., 1.], dtype);
        for input in ["xs", "bins"] {
            let live = source.replace("inputs = p", &format!("inputs = {input}"));
            let ir = emit(&live, dtype);
            assert!(ir.contains("stablehlo.reduce"), "{ir}");
        }
    }
}

#[test]
fn fixed_selection_preserves_nested_cells_and_repeated_indices() {
    for (expression, expected) in [
        ("pick.([3, 1, 3])", vec![50., 60., 10., 20., 50., 60.]),
        (
            "pick.([[3, 1], [2, 2]])",
            vec![50., 60., 10., 20., 30., 40., 30., 40.],
        ),
        (
            "pick0.([[2, 0], [1, 1]])",
            vec![50., 60., 10., 20., 30., 40., 30., 40.],
        ),
    ] {
        let source = format!(
            "xs = [[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]]\n\
            pick(i) = xs[i]\npick0(i) = get0(xs, i)\n\
            p = elementof(reals)\ninputs = p\noutputs = {expression}"
        );
        assert_fixed_values(&emit(&source, Dtype::F32), &expected, Dtype::F32);
    }
}

#[test]
fn fixed_selection_uses_each_callable_batchs_source_cells() {
    let ir = emit(
        "xs = [[[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]],\n\
               [[70.0, 80.0], [90.0, 100.0], [110.0, 120.0]]]\n\
        pick(x, i) = x[i]\np = elementof(reals)\ninputs = p\n\
        outputs = pick.(xs, [[3, 1], [2, 2]])",
        Dtype::F32,
    );
    assert_fixed_values(&ir, &[50., 60., 10., 20., 90., 100., 90., 100.], Dtype::F32);
    assert!(ir.contains("tensor<2x2x2xf32>"), "{ir}");
}

#[test]
fn query_inputs_remain_live_when_the_source_binding_is_fixed() {
    for inputs in ["xs", "indices", "(xs, indices)"] {
        let source = format!(
            "xs = [10.0, 20.0, 30.0]\nindices = [3, 1, 3]\n\
            pick(i) = xs[i]\ninputs = {inputs}\noutputs = pick.(indices)"
        );
        let ir = emit(&source, Dtype::F32);
        let gather = ir
            .lines()
            .find(|line| line.contains("stablehlo.gather"))
            .unwrap();
        assert!(gather.contains("tensor<3xf32>"), "{ir}");
        assert!(!ir.contains("0x0000F041000020410000F041"), "{ir}");
    }
}

#[test]
fn fixed_gather_materialization_is_bounded_by_result_size() {
    for n in [4096, 4097] {
        let source = format!(
            "xs = [1.0, 2.0]\nindices = fill(2, {n})\n\
            pick(i) = xs[i]\np = elementof(reals)\n\
            inputs = p\noutputs = pick.(indices)"
        );
        let ir = emit(&source, Dtype::F32);
        if n == 4096 {
            assert_fixed_values(&ir, &vec![2.; n], Dtype::F32);
        } else {
            assert!(ir.contains("stablehlo.gather"), "{ir}");
            assert!(ir.contains("tensor<4097xf32>"), "{ir}");
        }
    }
}

#[test]
fn integer_arithmetic_overflow_keeps_runtime_lowering() {
    let ir = emit(
        "shift(t) = t .+ [2147483647, 1]\n\
        p = elementof(reals)\ninputs = p\noutputs = shift.([1, 2])",
        Dtype::F32,
    );
    assert!(ir.contains("stablehlo.add"), "{ir}");
    assert!(ir.contains("tensor<2x2xi32>"), "{ir}");
}
