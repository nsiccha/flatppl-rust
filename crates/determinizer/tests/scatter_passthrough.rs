//! `scatter` / `scatter0` are deterministic §07 heads, so determinization carries
//! them through by name and type inside a density query.

fn pdl(src: &str) -> String {
    let mut m = flatppl_syntax::parse(src).unwrap();
    let diags = flatppl_infer::infer(&mut m);
    assert!(diags.is_empty(), "infer diagnostics: {diags:?}");
    let out = flatppl_determinizer::determinize(&m).expect("must lower, not refuse");
    flatppl_flatpir::write(&out)
}

#[test]
fn scatter_survives_determinization() {
    for (head, selectors) in [("scatter", "[2, 4, 2]"), ("scatter0", "[1, 3, 1]")] {
        let src = format!(
            "v = elementof(cartpow(reals, [3]))
z = {head}(v, 4, {selectors})
lp = logdensityof(lawof(record(y = draw(MvNormal(mu = z, cov = eye(4))))), record(y = [0.0, 1.0, 0.0, 2.0]))
"
        );
        let out = pdl(&src);
        assert!(
            out.contains(&format!("({head} ")),
            "`{head}` must survive determinization:\n{out}"
        );
    }
}
