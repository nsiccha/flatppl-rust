use flatppl_hs3::read_hs3;
use flatppl_syntax::{Syntax, print_with};
use serde_json::{Value, json};

fn model(mut density: Value, functions: Vec<Value>) -> String {
    density["name"] = json!("signal");
    json!({
        "metadata":{"hs3_version":"0.3"},
        "distributions":[density], "functions":functions,
        "data":[{"name":"events","type":"unbinned","axes":[{"name":"x","min":0,"max":4}],"entries":[[1.2]]}],
        "domains":[{"name":"parameters","type":"product_domain","axes":[{"name":"peak","min":0.2,"max":2}]}],
        "parameter_points":[{"name":"initial","parameters":[{"name":"peak","value":1}]}],
        "likelihoods":[{"name":"L","distributions":["signal"],"data":["events"]}],
        "analyses":[{"name":"fit","likelihood":"L","domains":["parameters"],"parameters_of_interest":["peak"],"init":"initial"}]
    }).to_string()
}

#[test]
fn signed_crystal_ball_and_multichannel_resonance() {
    for dist in [
        json!({"type":"crystalball_dist","m":"x","m0":"peak","sigma":0.5,"alpha":-1.3,"n":0.75}),
        json!({"type":"relativistic_breit_wigner_dist","mass":"x","resonance":"peak","channels":[{"Gamma":0.2},{"Gamma":0.1,"m1":1.8,"m2":0.2,"l":2}]}),
    ] {
        let module = read_hs3(&model(dist, vec![])).unwrap();
        let text = print_with(&module, Syntax::Minimal);
        assert!(text.contains("normalize(") && text.contains("functionof("));
    }
}

#[test]
fn generic_conditionals_and_precise_equality_lower_in_version_03() {
    let source = model(
        json!({"type":"normal_dist","mean":"location","x":"x","sigma":1}),
        vec![
            json!({"type":"generic","name":"location","expression":"ifelse(ceil(peak) === floor(2.0) || peak != 0.1, peak, 0.0)"}),
        ],
    );
    let module = read_hs3(&source).unwrap();
    let text = print_with(&module, Syntax::Minimal);
    assert!(text.contains("ifelse(") && text.contains("ceil(") && text.contains("floor("));
}

#[test]
fn rejects_old_fields_and_invalid_channel_parameters() {
    for dist in [
        json!({"type":"poisson_dist","x":"x","mean":"peak","integer":false}),
        json!({"type":"landau_dist","x":"x","mean":"peak","sigma":1}),
        json!({"type":"crystalball_dist","m":"x","m0":"peak","sigma":1,"alpha_L":1,"alpha_R":1,"n_L":2,"n_R":2}),
        json!({"type":"relativistic_breit_wigner_dist","mass":"x","resonance":"peak","channels":[{"Gamma":0}]}),
    ] {
        assert!(read_hs3(&model(dist, vec![])).is_err());
    }
}

#[test]
fn variate_dependent_scale_is_inside_the_density_callback() {
    let source = model(
        json!({"type":"normal_dist","mean":"peak","x":"x","sigma":"scale"}),
        vec![json!({"type":"generic","name":"scale","expression":"1+x"})],
    );
    let module = read_hs3(&source).unwrap();
    let text = print_with(&module, Syntax::Minimal);
    let binding = text
        .lines()
        .find(|line| line.starts_with("signal ="))
        .unwrap();
    assert!(binding.contains("logweighted(functionof("), "{binding}");
    assert!(!binding.contains("Normal("), "{binding}");
}

#[test]
fn calculus_and_legacy_generic_keep_their_named_bindings() {
    let doc = json!({
        "metadata":{"hs3_version":"0.2"},
        "distributions":[{"name":"g","type":"gaussian_dist","x":"x","mean":0,"sigma":1}],
        "functions":[
            {"name":"poly","type":"generic","expression":"x*x*x"},
            {"name":"dg","type":"derivative","x":"x","function":"g","order":1,"eps":0.001},
            {"name":"ig","type":"integral","integrand":"g","variables":["x"],"domain":"sub","normalization":["x"]},
            {"name":"ip","type":"integral","integrand":"poly","variables":["x"],"domain":"sub"}
        ],
        "domains":[{"name":"default_domain","axes":[{"name":"x","min":-2,"max":2}]},
                   {"name":"sub","axes":[{"name":"x","min":0,"max":2}]}]
    });
    let module = read_hs3(&doc.to_string()).unwrap();
    let text = print_with(&module, Syntax::Minimal);
    assert!(
        text.contains("dg = functionof(")
            && text.contains("ig = divide(")
            && text.contains("ip = mul("),
        "{text}"
    );
    let mut invalid = doc;
    invalid["functions"][1]["order"] = json!(4);
    assert!(read_hs3(&invalid.to_string()).is_err());
}

#[test]
fn legacy_conditional_product_uses_one_record_and_one_normalization() {
    let doc = json!({
        "metadata":{"hs3_version":"0.2"},
        "functions":[{"name":"line","type":"polynomial","x":"y","coefficients":[1.0,0.5]}],
        "domains":[{"name":"default_domain","axes":[{"name":"x","min":-2,"max":2},{"name":"y","min":-2,"max":2}]}],
        "distributions":[
            {"name":"model","type":"product_dist","factors":["gy","gx"]},
            {"name":"gx","type":"gaussian_dist","x":"x","mean":"line","sigma":0.5},
            {"name":"gy","type":"gaussian_dist","x":"y","mean":0.0,"sigma":1.0}
        ],
        "data":[{"name":"data","type":"unbinned","axes":[{"name":"y","min":-2,"max":2},{"name":"x","min":-2,"max":2}],"entries":[[0.0,0.5]]}]
    });
    let module = read_hs3(&doc.to_string()).unwrap();
    let text = print_with(&module, Syntax::Minimal);
    let row = text.lines().find(|l| l.starts_with("model = ")).unwrap();
    assert!(
        row.starts_with("model = normalize(logweighted(")
            && row.matches("logdensityof(").count() == 2,
        "{row}"
    );
    assert!(
        row.contains("cartprod(y = interval(") && row.contains("x = interval("),
        "{row}"
    );
}
