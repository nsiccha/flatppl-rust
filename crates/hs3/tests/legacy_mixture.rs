//! Mixture weights refer to component probabilities within the observable range.
use flatppl_syntax::{Syntax, print_with};

#[test]
fn normalizes_mixture_leaves_on_their_own_observable_ranges() {
    let source = r#"{
        "metadata": {"hs3_version":"0.2"},
        "distributions": [
            {"name":"mix","type":"mixture_dist","summands":["signal","background"],"coefficients":[0.4]},
            {"name":"signal","type":"product_dist","factors":["gx","gy"]},
            {"name":"background","type":"product_dist","factors":["gx","ey"]},
            {"name":"gx","type":"gaussian_dist","x":"x","mean":0,"sigma":1},
            {"name":"gy","type":"normal_dist","x":"y","mean":2,"sigma":3},
            {"name":"ey","type":"exponential_dist","x":"y","c":"slope"}
        ],
        "parameter_points":[{"name":"p","entries":[{"name":"slope","value":-0.1}]}],
        "domains":[{"name":"default_domain","type":"product_domain","axes":[
            {"name":"x","min":-2,"max":2},{"name":"y","min":1,"max":5}
        ]}]
    }"#;
    let module = flatppl_hs3::read_hs3(source).unwrap();
    let text = print_with(&module, Syntax::Minimal);
    for expected in [
        "gx = normalize(truncate(Normal(mu = 0.0, sigma = 1.0), interval(-2.0, 2.0)))",
        "ey = normalize(logweighted(functionof(neg(mul(_parameters_, _y_)), y = _y_, parameters = _parameters_), Lebesgue(interval(1.0, 5.0)), slope))",
        "gy = normalize(truncate(Normal(mu = 2.0, sigma = 3.0), interval(1.0, 5.0)))",
    ] {
        assert!(text.contains(expected), "{text}");
    }
}
