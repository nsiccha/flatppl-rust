use flatppl_stablehlo::{Dtype, EmitOptions, Mode};

fn emit(source: &str, dtype: Dtype) -> Result<String, flatppl_stablehlo::EmitError> {
    let mut module = flatppl_syntax::parse(source).unwrap();
    let diagnostics = flatppl_infer::infer(&mut module);
    assert!(diagnostics.is_empty(), "{diagnostics:?}");
    flatppl_stablehlo::emit(
        &module,
        Mode::LogDensity,
        &EmitOptions {
            dtype,
            ..EmitOptions::default()
        },
    )
}

#[test]
fn dropped_vector_cell_must_fit_the_backend_integer_width() {
    let query = "dummy = external(reals)\ninputs = dummy\noutputs = get([1, 2147483648], 1)";
    let error = emit(query, Dtype::F32).unwrap_err();
    assert!(error.to_string().contains("2147483648 is outside i32"));
    let f64 = emit(query, Dtype::F64).unwrap();
    assert!(f64.contains("tensor<i64>"));
    assert!(!f64.contains("2147483648"));
}

#[test]
fn demand_drops_unused_abi_reads_and_real_permutations() {
    let scalars =
        "x = external(reals)\ny = external(reals)\ninputs = (x, y)\noutputs = get([x, y], 1)";
    for (dtype, suffix) in [(Dtype::F32, "f32"), (Dtype::F64, "f64")] {
        let direct = emit(scalars, dtype).unwrap();
        assert!(direct.contains(&format!("%arg1: tensor<{suffix}>")));
        assert!(direct.contains("return %arg0"));
        for op in ["transpose", "adjoint"] {
            let source = format!(
                "x = external(cartpow(reals, [2, 3]))\ny = external(cartpow(reals, [3, 2]))\n\
                 inputs = (x, y)\n_payload = [x, {op}(y)]\noutputs = sum(get(_payload, 1))"
            );
            let hlo = emit(&source, dtype).unwrap();
            assert!(hlo.contains(&format!("%arg1: tensor<3x2x{suffix}>")));
            for dead in ["transpose", "reshape", "concatenate", "slice"] {
                assert!(!hlo.contains(&format!("stablehlo.{dead}")), "{hlo}");
            }
        }
    }
}

#[test]
fn demand_keeps_arithmetic_on_unused_runtime_inputs() {
    let query =
        "x = external(reals)\ny = external(reals)\ninputs = (x, y)\noutputs = get([x, exp(y)], 1)";
    let hlo = emit(query, Dtype::F64).unwrap();
    assert!(hlo.contains("stablehlo.exponential"), "{hlo}");
}

#[test]
fn fixed_sizes_resolve_during_direct_flatpdl_emission() {
    let query = |size| {
        format!("x = external(cartpow(reals, 4))\nn = {size}\ninputs = x\noutputs = tile(x, n)")
    };
    for size in ["[1]", "1 + 0", "1", "lengthof(x)"] {
        assert!(emit(&query(size), Dtype::F64).is_ok(), "{size}");
    }
    let zero = emit(&query("0"), Dtype::F64).unwrap_err().to_string();
    assert!(
        zero.contains("written `tile` size must be positive"),
        "{zero}"
    );
    let cached = query("[0]").replace("outputs = tile(x, n)", "outputs = (n, tile(x, n))");
    let zero = emit(&cached, Dtype::F64).unwrap_err().to_string();
    assert!(
        zero.contains("written `tile` size must be positive"),
        "{zero}"
    );
    for source in ["external(posintegers)", "4", "[4]"] {
        let query = format!(
            "x = external(cartpow(reals, 4))\nn = {source}\ninputs = (x, n)\noutputs = tile(x, n)"
        );
        let error = emit(&query, Dtype::F64).unwrap_err().to_string();
        assert!(error.contains("statically known integer size"), "{error}");
    }

    let split = "x = external(cartpow(reals, 4))\nn = [2]\ninputs = x\noutputs = joinblocks(splitblocks(x, n))";
    let by_name = emit(split, Dtype::F64).unwrap();
    assert!(by_name.contains("-> tensor<4xf64>"), "{by_name}");
    let literal = split.replace("splitblocks(x, n)", "splitblocks(x, 2)");
    assert!(emit(&literal, Dtype::F64).unwrap().contains("return %arg0"));
}

#[test]
fn input_lengths_and_literals_emit_the_same_banded_matrix() {
    for n in [3, 5] {
        for input in ["x", "t"] {
            let query = format!(
                "v = external(cartpow(reals, 2))\nx = external(cartpow(reals, {n}))\nt = table(y = x)\ninputs = (v, {input})\noutputs = bandedmat(v, lengthof({input}))"
            );
            let literal = query.replace(&format!("lengthof({input})"), &n.to_string());
            assert_eq!(
                emit(&query, Dtype::F64).unwrap(),
                emit(&literal, Dtype::F64).unwrap()
            );
        }
    }
}

#[test]
fn shape_literals_keep_their_width_in_f32_modules() {
    for size in ["2147483648", "[2147483648]", "lengthof(y)"] {
        let query = format!(
            "x = external(cartpow(reals, 1))\ny = external(cartpow(reals, 2147483648))\ninputs = (x, y)\noutputs = tile(x, {size})"
        );
        let hlo = emit(&query, Dtype::F32).unwrap();
        assert!(hlo.contains("-> tensor<2147483648xf32>"), "{hlo}");
    }
}

#[test]
fn folded_point_counts_include_only_the_finite_grid() {
    for (head, length) in [("linspace", 4), ("extlinspace", 6)] {
        let query = format!(
            "x = external(cartpow(reals, 3))\nn = lengthof(x) + 1\ninputs = x\noutputs = {head}(0.0, 1.0, n)"
        );
        let hlo = emit(&query, Dtype::F64).unwrap();
        assert!(hlo.contains(&format!("-> tensor<{length}xf64>")), "{hlo}");
    }
}

#[test]
fn derived_zero_sizes_emit_empty_arrays() {
    for (output, shape) in [
        ("zeros(n)", "0"),
        ("ones([2, n])", "2x0"),
        ("eye(n)", "0x0"),
        ("tile(x, n)", "0"),
        ("bandedmat(x, n)", "0x3"),
        ("linspace(0.0, 1.0, n)", "0"),
        ("extlinspace(0.0, 1.0, n)", "2"),
    ] {
        let query = format!(
            "x = external(cartpow(reals, 4))\nn = lengthof(x) - lengthof(x)\ninputs = x\noutputs = {output}"
        );
        let hlo = emit(&query, Dtype::F64).unwrap();
        assert!(hlo.contains(&format!("-> tensor<{shape}xf64>")), "{hlo}");
    }
}

#[test]
fn empty_scan_survives_demand_pruning() {
    // Selecting x drops the other vector cell and triggers shape inference
    // on the rewritten query, including the unrelated scan.
    let query = "x = external(reals)\ny = external(reals)\nstep(s, t) = s + t\n\
                 n = lengthof([1, 2]) - 2\ninputs = (x, y)\n\
                 outputs = sum(scan(step, x, zeros(n))) + get([x, y], 1)";
    let hlo = emit(query, Dtype::F64).unwrap();
    assert!(!hlo.contains("stablehlo.concatenate"), "{hlo}");
    assert!(!hlo.contains("stablehlo.while"), "{hlo}");
}

#[test]
fn an_input_overrides_its_computed_zero_size() {
    // A promoted input replaces its definition (§13), even if another
    // dimension in the same query resolves to zero at compile time.
    let query = "x = external(cartpow(reals, 4))\nn = lengthof(x) - 4\n\
                 inputs = (x, n)\noutputs = (ones(lengthof(x) - 4), sum(zeros(n)))";
    let error = emit(query, Dtype::F64).unwrap_err();
    assert!(
        error.msg.contains("zeros requires a static size"),
        "{error}"
    );
}
