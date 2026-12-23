//! An element read of a statically indexed slice reads the vector directly.

fn outputs(source: &str) -> String {
    let mut module = flatppl_syntax::parse(source).unwrap();
    let _ = flatppl_infer::infer(&mut module);
    let lowered = flatppl_determinizer::determinize(&module).expect("must lower");
    let text = flatppl_syntax::print(&lowered);
    text.lines()
        .find(|line| line.starts_with("outputs = "))
        .unwrap_or_else(|| panic!("{text}"))
        .to_string()
}

#[test]
fn a_literal_index_vector_composes() {
    let line = outputs(
        "x = elementof(cartpow(reals, 5))\ninputs = x\n\
         outputs = get(get0(x, [4, 1, 2]), 1) * get0(get(x, [5, 3]), 1)\n",
    );
    assert_eq!(line, "outputs = get0(x, 4) * x[3]");
}

#[test]
fn a_leading_index_range_composes() {
    let line = outputs(
        "x = elementof(cartpow(reals, 5))\ninputs = x\n\
         outputs = get(get0(x, indicesof0(zeros(3))), 2) * get0(get(x, indicesof(x)), 4)\n",
    );
    assert_eq!(line, "outputs = get0(x, 1) * x[5]");
}
