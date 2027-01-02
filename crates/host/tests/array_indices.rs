use flatppl_host::{BatchSpec, Context, EmitOptions};

#[test]
fn mapped_indices_reuse_a_single_fixed_table() -> Result<(), Box<dyn std::error::Error>> {
    let query = Context::default().parse(
        "i=external(integers)\nt=[0.1,0.2,0.3,0.4]\ninputs=i\noutputs=log(t[i])",
        None,
        None,
    )?;
    let options = EmitOptions::default();
    let batch = BatchSpec {
        shape: vec![32],
        input_axes: vec![vec![Some(0)]],
    };
    let once = flatppl_host::RulePolicy::default().with_evaluations(1);
    let scalar = query.compile_with_rules(&options, &once)?;
    assert!(scalar.stablehlo.contains("stablehlo.log "));
    let mapped = query.compile_batched_with_rules(&options, &batch, &once)?;
    assert!(
        !mapped.stablehlo.contains("stablehlo.log "),
        "{}",
        mapped.stablehlo
    );
    let live = query.compile_batched_with_rules(&options, &batch, &once.with_table_budget(0))?;
    assert!(live.stablehlo.contains("stablehlo.log "));
    Ok(())
}

#[test]
fn onehot_has_a_static_length_with_a_runtime_index() -> Result<(), Box<dyn std::error::Error>> {
    let query = Context::default().parse(
        "k = external(integers)\ninputs = k\noutputs = onehot(k, 3)",
        None,
        None,
    )?;
    let exported = query.compile(&EmitOptions::default())?;
    let schema = serde_json::to_value(exported)?;
    assert_eq!(schema["output"]["shape"], serde_json::json!([3]));
    Ok(())
}

#[test]
fn an_extremum_of_a_static_length_sizes_an_index_range() -> Result<(), Box<dyn std::error::Error>> {
    // Leading ranges `1:min(k, n)` of a runtime vector of 5 cells, read inside a function.
    for (size, len) in [
        ("min(2, lengthof(p))", 2),
        ("min(7, lengthof(p))", 5),
        ("max(2, lengthof(p) - 1)", 4),
    ] {
        let query = Context::default().parse(
            &format!(
                "x = elementof(cartpow(reals, 5))\n\
                 leading(p) = p[indicesof(zeros({size}))]\n\
                 inputs = x\noutputs = leading(x)"
            ),
            None,
            None,
        )?;
        let exported = query.compile(&EmitOptions::default())?;
        let schema = serde_json::to_value(exported)?;
        assert_eq!(
            schema["output"]["shape"],
            serde_json::json!([len]),
            "{size}"
        );
    }
    Ok(())
}

#[test]
fn index_vectors_construct_a_batched_lag_matrix() -> Result<(), Box<dyn std::error::Error>> {
    let query = Context::default().parse(
        "y = external(cartpow(reals, 5))\n\
         times = indicesof(zeros(3)) .+ 2\n\
         lagged(t) = y[t .- indicesof(zeros(2))]\n\
         X = rowstack(lagged.(times))\n\
         inputs = y\noutputs = X",
        None,
        None,
    )?;
    let options = EmitOptions::default();
    query.compile(&options)?;
    query.compile_batched(
        &options,
        &BatchSpec {
            shape: vec![2],
            input_axes: vec![vec![Some(0)]],
        },
    )?;
    Ok(())
}

#[test]
fn index_axes_preserve_array_nesting_and_table_rows() -> Result<(), Box<dyn std::error::Error>> {
    let query = Context::default().parse(
        "matrix = zeros([2, 3])\n\
         nested = [[1, 2, 3], [4, 5, 6]]\n\
         rows = table(x = [1, 2, 3, 4])\n\
         outputs = record(axes = indicesof(matrix), zero_axes = indicesof0(matrix),\n\
           outer = indicesof(nested), rows = indicesof0(rows),\n\
           cells = indicesof0.(nested))",
        None,
        None,
    )?;
    query.compile(&EmitOptions::default())?;
    Ok(())
}

#[test]
fn lookup_reuse_counts_only_axes_of_its_indices() -> Result<(), Box<dyn std::error::Error>> {
    let query = Context::default().parse(
        "i=external(integers)\nj=external(integers)\n\
         t=[0.1,0.2,0.3,0.4]\ns=rowstack([[0.5,0.6],[0.7,0.8]])\n\
         inputs=(i,j)\noutputs=(log(t[i]),log(s[i,j]))",
        None,
        None,
    )?;
    let once = flatppl_host::RulePolicy::default().with_evaluations(1);
    let mut batch = BatchSpec {
        shape: vec![3, 3],
        input_axes: vec![vec![Some(0), None], vec![Some(0), None]],
    };
    let options = EmitOptions::default();
    let zipped = query.compile_batched_with_rules(&options, &batch, &once)?;
    assert_eq!(zipped.stablehlo.matches("stablehlo.log ").count(), 2);
    // Only the matrix now has nine reads. The vector still has three.
    batch.input_axes[1] = vec![None, Some(0)];
    let ir = query
        .compile_batched_with_rules(&options, &batch, &once)?
        .stablehlo;
    assert_eq!(ir.matches("stablehlo.log ").count(), 1, "{ir}");
    assert!(
        ir.lines()
            .any(|line| line.contains("stablehlo.log ") && line.ends_with("tensor<3xf32>")),
        "{ir}"
    );
    Ok(())
}
