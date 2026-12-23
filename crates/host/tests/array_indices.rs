use flatppl_host::{BatchSpec, Context, EmitOptions};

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
