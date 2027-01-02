//! Numeric multi-axis subset selection keeps array axes and callable batches.

fn emit(source: &str) -> Result<String, flatppl_stablehlo::EmitError> {
    emit_with(source, false)
}

fn emit_with(
    source: &str,
    restrict_enzyme_compatible: bool,
) -> Result<String, flatppl_stablehlo::EmitError> {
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
            restrict_enzyme_compatible,
            ..Default::default()
        },
    )
}

#[test]
fn row_index_vector_and_all_select_matrix_rows_in_order() {
    let ir = emit(
        "flatppl_compat = \"0.1\"\n\
         matrix = elementof(cartpow(reals, [4, 3]))\n\
         selected = get(matrix, [3, 1, 3], all)\n\
         inputs = (matrix)\noutputs = (selected)\n",
    )
    .expect("matrix subset selection must emit");

    assert!(ir.contains("-> tensor<3x3xf32>"), "{ir}");
    assert_eq!(ir.matches("\"stablehlo.gather\"").count(), 1, "{ir}");
    assert!(ir.contains("dense<[2, 0, 2]> : tensor<3xi32>"), "{ir}");
    assert!(
        ir.contains("offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0]"),
        "{ir}"
    );
    assert!(ir.contains("slice_sizes = array<i64: 1, 3>"), "{ir}");
}

#[test]
fn selecting_outer_grid_axes_retains_matrix_cells() {
    let source = "grid=external(cartpow(cartpow(reals,[2,2]),[3,2]))\nindex=external(integers)\ninputs=(grid,index)\noutputs=get(grid,all,1)";
    let selected = emit(source).expect("outer selections preserve the event matrix");
    assert!(selected.contains("-> tensor<3x2x2xf32>"), "{selected}");
    let selected = emit(&source.replace("get(grid,all,1)", "get(grid,index,1)"))
        .expect("a dynamic outer index selects one whole matrix");
    assert!(selected.contains("tensor<2x2xf32>"), "{selected}");
}

#[test]
fn rowstack_binding_is_indexed_as_a_flat_matrix() {
    let ir = emit(
        "flatppl_compat = \"0.1\"\n\
         first = elementof(cartpow(reals, 3))\n\
         second = elementof(cartpow(reals, 3))\n\
         shifts = rowstack([first, second, first, second])\n\
         selected = get(shifts, [3, 1, 3], all)\n\
         inputs = (first, second)\noutputs = (selected)\n",
    )
    .expect("rowstack establishes one flat matrix cell");

    assert!(ir.contains("-> tensor<3x3xf32>"), "{ir}");
    assert_eq!(ir.matches("\"stablehlo.gather\"").count(), 1, "{ir}");
}

#[test]
fn matrix_selection_flows_through_batched_aggregation() {
    let ir = emit(
        "flatppl_compat = \"0.1\"\n\
         matrices = elementof(cartpow(cartpow(reals, [4, 3]), 2))\n\
         columns(matrix) = aggregate(sum, [.col], get(matrix, [3, 1, 3], all)[.row, .col])\n\
         inputs = (matrices)\noutputs = columns.(matrices)\n",
    )
    .expect("selection inside a callable aggregation must emit");

    assert!(ir.contains("-> tensor<2x3xf32>"), "{ir}");
    assert_eq!(ir.matches("\"stablehlo.gather\"").count(), 1, "{ir}");
    assert!(
        ir.contains("offset_dims = [0, 2], collapsed_slice_dims = [1], start_index_map = [1]"),
        "{ir}"
    );
    assert!(ir.contains("slice_sizes = array<i64: 2, 1, 3>"), "{ir}");
    assert!(ir.contains("across dimensions = [2]"), "{ir}");
}

#[test]
fn mapped_indices_stay_separate_when_their_flat_offset_would_overflow() {
    let ir = emit(
        "matrix = external(cartpow(reals, [50000, 50000]))\n\
         indices = external(cartpow(integers, 3))\n\
         read(i) = matrix[i, i]\n\
         inputs = (matrix, indices)\noutputs = read.(indices)\n",
    )
    .expect("each coordinate fits in i32");
    assert!(!ir.contains("tensor<2500000000xf32>"), "{ir}");
    assert_eq!(ir.matches("\"stablehlo.gather\"").count(), 2, "{ir}");
}

#[test]
fn vector_selector_can_replace_a_later_axis() {
    let ir = emit(
        "flatppl_compat = \"0.1\"\n\
         matrix = elementof(cartpow(reals, [4, 3]))\n\
         selected = get(matrix, all, [3, 1])\n\
         inputs = (matrix)\noutputs = (selected)\n",
    )
    .expect("column subset selection must emit");

    assert!(ir.contains("-> tensor<4x2xf32>"), "{ir}");
    assert!(
        ir.contains("offset_dims = [0], collapsed_slice_dims = [1], start_index_map = [1]"),
        "{ir}"
    );
    assert!(ir.contains("slice_sizes = array<i64: 4, 1>"), "{ir}");
}

#[test]
fn regular_selection_uses_a_slice_with_exact_last_element() {
    let source = "matrices = elementof(cartpow(cartpow(reals, [4, 7]), 2))\n\
         pick(matrix) = get(matrix, all, [1, 4])\n\
         inputs = matrices\noutputs = pick.(matrices)\n";
    let ir = emit(source).expect("regular column selection must emit");

    assert_eq!(ir.matches("stablehlo.slice").count(), 1, "{ir}");
    assert!(ir.contains("[0:2, 0:4, 0:4:3]"), "{ir}");
    assert!(ir.contains("-> tensor<2x4x2xf32>"), "{ir}");
    assert!(!ir.contains("\"stablehlo.gather\""), "{ir}");

    let irregular = emit(&source.replace("[1, 4]", "[1, 3, 6]")).unwrap();
    assert_eq!(
        irregular.matches("\"stablehlo.gather\"").count(),
        1,
        "{irregular}"
    );
    assert!(!irregular.contains("stablehlo.slice"), "{irregular}");
}

#[test]
fn single_row_selection_is_a_slice_in_both_modes() {
    let source = "matrices = elementof(cartpow(cartpow(reals, [5, 3]), 2))\n\
         pick(matrix) = get(matrix, [4], all)\n\
         inputs = matrices\noutputs = pick.(matrices)\n";
    for restricted in [false, true] {
        let ir = emit_with(source, restricted).expect("single row selection must emit");
        assert!(ir.contains("[0:2, 3:4, 0:3]"), "{ir}");
        assert!(ir.contains("-> tensor<2x1x3xf32>"), "{ir}");
        assert!(!ir.contains("\"stablehlo.gather\""), "{ir}");
    }
}

#[test]
fn repeated_contiguous_selection_broadcasts_whole_blocks() {
    let source = "matrices = elementof(cartpow(cartpow(reals, [5, 3]), 2))\n\
         pick(matrix) = get(matrix, [2, 3, 2, 3], all)\n\
         inputs = matrices\noutputs = pick.(matrices)\n";
    let ir = emit(source).expect("repeated row selection must emit");

    assert!(ir.contains("[0:2, 1:3, 0:3]"), "{ir}");
    assert!(ir.contains("dims = [0, 2, 3]"), "{ir}");
    assert!(ir.contains("-> tensor<2x2x2x3xf32>"), "{ir}");
    assert!(ir.contains("-> tensor<2x4x3xf32>"), "{ir}");
    assert!(!ir.contains("\"stablehlo.gather\""), "{ir}");

    let irregular = emit(&source.replace("[2, 3, 2, 3]", "[2, 3, 2, 4]")).unwrap();
    assert_eq!(
        irregular.matches("\"stablehlo.gather\"").count(),
        1,
        "{irregular}"
    );
}

#[test]
fn literal_only_and_all_slice_and_collapse_axes() {
    let ir = emit(
        "flatppl_compat = \"0.1\"\n\
         tensor = elementof(cartpow(reals, [2, 1, 3]))\n\
         selected = get(tensor, 2, only, all)\n\
         inputs = (tensor)\noutputs = (selected)\n",
    )
    .expect("literal/only/all selection must emit");

    assert!(ir.contains("stablehlo.slice %arg0 [1:2, 0:1, 0:3]"), "{ir}");
    assert!(ir.contains("-> tensor<3xf32>"), "{ir}");
    assert!(!ir.contains("\"stablehlo.gather\""), "{ir}");
}

#[test]
fn independent_vector_selectors_form_a_cartesian_selection() {
    let base = "matrix = elementof(cartpow(reals, [4, 3]))
inputs = matrix
";
    let implicit = emit(&format!(
        "{base}outputs = get(matrix, [3, 1, 3])
"
    ))
    .unwrap();
    let explicit = emit(&format!(
        "{base}outputs = get(matrix, [3, 1, 3], all)
"
    ))
    .unwrap();
    assert_eq!(implicit, explicit);

    let selected = emit(&format!(
        "{base}outputs = get(matrix, [3, 1, 3], [3, 1, 1, 2])
"
    ))
    .expect("row and column selectors take their Cartesian product");
    assert!(selected.contains("-> tensor<3x4xf32>"), "{selected}");
    assert_eq!(
        selected.matches(r#""stablehlo.gather""#).count(),
        2,
        "{selected}"
    );
}

#[test]
fn unsupported_advanced_selectors_refuse() {
    let non_numeric = emit(
        "flatppl_compat = \"0.1\"\n\
         matrix = elementof(cartpow(booleans, [4, 3]))\n\
         selected = get(matrix, [1, 2], all)\n\
         inputs = (matrix)\noutputs = (selected)\n",
    )
    .expect_err("multi-axis selection from a Boolean array is not lowered");
    assert!(
        non_numeric
            .msg
            .contains("from a Boolean array is not implemented")
            && non_numeric.msg.contains("§07 `get` allows it"),
        "{}",
        non_numeric.msg
    );

    let nested = emit(
        "flatppl_compat = \"0.1\"\n\
         a = elementof(cartpow(reals, 3))\n\
         nested = [a, a]\n\
         selected = get(nested, [1, 2], all)\n\
         inputs = (a)\noutputs = (selected)\n",
    )
    .expect_err("nested array cells are not flat matrices");
    assert!(nested.msg.contains("too many selectors"));

    let batch_varying = emit(
        "flatppl_compat = \"0.1\"\n\
         matrices = elementof(cartpow(cartpow(reals, [4, 3]), 2))\n\
         indices = [[1, 2], [2, 1]]\n\
         pick(matrix, rows) = get(matrix, rows, all)\n\
         inputs = (matrices)\noutputs = pick.(matrices, indices)\n",
    )
    .expect_err("each query point cannot carry a different index vector");
    assert!(
        batch_varying
            .msg
            .contains("one shared rank-1 integer vector")
    );
}

#[test]
fn aggregate_counts_ordered_thresholds_without_a_comparison_matrix() {
    let source = "e = linspace(-2.0, 3.0, 81)[indicesof(zeros(80))]\n\
                  f(x) = aggregate(sum, [.i], e[.j] <= x[.i])\n\
                  x = external(cartpow(cartpow(reals, 128), 2))\ninputs = x\noutputs = f.(x)";
    let ir = emit(source).unwrap();
    assert!(
        ir.contains("tensor<2x128xi32>") && !ir.contains("128x80x"),
        "{ir}"
    );
    let single = source
        .replace("cartpow(cartpow(reals, 128), 2)", "cartpow(reals, 128)")
        .replace("f.(x)", "f(x)");
    let ir = emit(&single).unwrap();
    assert!(
        ir.contains("stablehlo.while") && !ir.contains("128x80x"),
        "{ir}"
    );
    for fallback in [
        source.replace("inputs = x", "inputs = (e, x)"),
        source.replace("linspace(-2.0, 3.0, 81)", "cat(ones(40), zeros(41))"),
    ] {
        assert!(emit(&fallback).unwrap().contains("128x80x"));
    }
}

#[test]
fn threshold_counts_keep_ties_at_the_comparison_precision() {
    for (predicate, ints, reals) in [
        (
            "e[.j] <= x[.i]",
            "[0, 512, 1025, 1025]",
            "[0, 1025, 1025, 1025]",
        ),
        ("x[.i] > e[.j]", "[0, 0, 512, 1025]", "[0, 0, 0, 1025]"),
        (
            "x[.i] <= e[.j]",
            "[1025, 1025, 513, 0]",
            "[1025, 1025, 1025, 0]",
        ),
        ("e[.j] > x[.i]", "[1025, 513, 0, 0]", "[1025, 0, 0, 0]"),
    ] {
        let query = format!(
            "e = cat(fill(16777216,512),fill(16777217,513))\n\
            x = [16777215,16777216,16777217,16777218]\n\
            outputs = aggregate(sum, [.i], {predicate})"
        );
        let ir = emit(&query).unwrap();
        assert!(ir.contains(ints), "{ir}");
        // The two consecutive integer thresholds round to one f32 value.
        let ir = emit(&query.replace("x = [", "x = 1.0 .* [")).unwrap();
        assert!(ir.contains(reals), "{ir}");
    }
}

#[test]
fn aggregate_of_position_matched_update_rows_lowers_to_scatter() {
    let source = "x = external(cartpow(reals, [4, 2]))\n\
                  row = external(cartpow(integers, 3))\n\
                  updates = external(cartpow(reals, [3, 2]))\n\
                  inputs = (x, row, updates)\n\
                  d = aggregate(sum, [.r, .c], ifelse(indicesof(x)[1][.r] == row[.i], updates[.i, .c], 0.0))\n\
                  outputs = d\n";
    let ir = emit(source).unwrap();
    assert!(ir.contains(r#""stablehlo.scatter""#), "{ir}");
    assert!(ir.contains("update_window_dims = [1]"), "{ir}");
    assert!(!ir.contains("tensor<4x2x3x"), "{ir}");

    let nonzero = emit(&source.replace(", 0.0))", ", -1.0))")).unwrap();
    assert!(!nonzero.contains(r#""stablehlo.scatter""#), "{nonzero}");
    assert!(nonzero.contains("stablehlo.reduce"), "{nonzero}");
}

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
out = aggregate(sum, [.doc, .word], ifelse(indicesof(matrix)[1][.doc] == docs[.item], rowstack(updates)[.item, .word], 0.0))
inputs = (matrix, docs, words, seed)
outputs = out
";
    let ir = emit(source).unwrap();
    assert!(ir.contains(r#""stablehlo.scatter""#), "{ir}");
    assert!(ir.contains("tensor<12xf32>"), "{ir}");
    assert!(!ir.contains("tensor<6x3x"), "{ir}");

    let unmasked = emit(&source.replace(
        "numerator ./ denominator), 0.0)",
        "numerator ./ denominator), 1.0)",
    ))
    .unwrap();
    assert!(unmasked.contains("tensor<6x3x"), "{unmasked}");
}

#[test]
fn paired_reads_of_a_product_contract_only_the_requested_rows_and_columns() {
    let source = "a=external(cartpow(reals,[24,3]))
b=external(cartpow(reals,[3,32]))
rows=[1,3,1,5]
cols=[2,1,2,6]
inputs=(a,b)
outputs=get0.(fill(a*b,4),rows,cols)
";
    for get in ["get0.", "get."] {
        let selected = emit(&source.replace("get0.", get)).unwrap();
        assert!(selected.contains("tensor<4x3xf32>, tensor<4x3xf32>) -> tensor<4xf32>"));
        assert!(selected.contains("precision = [HIGHEST, HIGHEST]"));
    }
    let live = emit(&source.replace("inputs=(a,b)", "inputs=(a,b,cols)")).unwrap();
    assert!(!live.contains("\"stablehlo.case\""));
    let checked = source
        .replace("inputs=(a,b)", "i=external(integers)\ninputs=(a,b,i)")
        .replace("a*b", "a*get0(fill(b,2),i)");
    let checked = emit(&checked).unwrap();
    assert!(checked.contains("flatppl.runtime_status"));
    assert!(!checked.contains("\"stablehlo.case\""));
    for outputs in ["(p,picks)", "(picks,p)"] {
        let shared = source.replace(
            "outputs=get0.(fill(a*b,4),rows,cols)",
            &format!("p=a*b\npicks=get0.(fill(p,4),rows,cols)\noutputs={outputs}"),
        );
        let inline = if outputs == "(p,picks)" {
            "(a*b,picks)"
        } else {
            "(picks,a*b)"
        };
        let written_twice = shared.replace(outputs, inline);
        for query in [shared, written_twice] {
            let ir = emit(&query).unwrap();
            assert_eq!(ir.matches("stablehlo.dot_general").count(), 1, "{ir}");
            assert!(!ir.contains("\"stablehlo.case\""));
        }
    }
    let dense =
        emit(&source.replace("get0.(fill(a*b,4),rows,cols)", "get0(a*b,rows,cols)")).unwrap();
    assert!(dense.contains("-> tensor<4x4xf32>"), "{dense}");
    assert!(!dense.contains("\"stablehlo.case\""));
}
