use flatppl_hs3::{Hs3Mode, check_hs3, read_hs3_with};
use flatppl_syntax::{Syntax, print_with};
use serde_json::{Value, json};

#[test]
fn conditional_events_share_one_kernel_with_aligned_data_columns() {
    let source = json!({
        "metadata":{"hs3_version":"0.3"},
        "functions":[{"name":"location","type":"generic","expression":"offset+slope*y"}],
        "distributions":[{"name":"g","type":"normal_dist","mean":"location","sigma":0.8,"x":"x"}],
        "data":[{"name":"events","type":"unbinned","axes":[{"name":"y"},{"name":"x","min":-2,"max":2}],
                 "entries":[[-0.2,0.3],[0.5,1.3],[0.4,-0.8]]}],
        "likelihoods":[{"name":"L","distributions":["g"],"data":["events"]}]
    });
    let text = print_with(
        &read_hs3_with(&source.to_string(), Hs3Mode::Strict)
            .unwrap()
            .module,
        Syntax::Minimal,
    );
    assert_eq!(text.matches("likelihoodof(").count(), 1, "{text}");
    assert!(
        text.contains("broadcast(") && text.contains("y = y"),
        "{text}"
    );
}

#[test]
fn empty_selections_do_not_create_empty_flatppl_constructors() {
    let doc = json!({
        "metadata":{"hs3_version":"0.3"},
        "domains":[{"name":"no_params","type":"product_domain","axes":[]}],
        "parameter_points":[{"name":"empty_point","parameters":[]}],
        "distributions":[{"name":"g","type":"gaussian_dist","x":"x","mean":0,"sigma":1}],
        "likelihoods":[{"name":"L","distributions":["g"],"data":[0]}],
        "analyses":[{"name":"A","likelihood":"L","domains":["no_params"],"init":"empty_point"}]
    });
    let m = read_hs3_with(&doc.to_string(), Hs3Mode::Strict)
        .unwrap()
        .module;
    let text = print_with(&m, Syntax::Minimal);
    assert!(text.contains("likelihoodof("));
    assert!(!text.contains("cartprod()") && !text.contains("record()"));
}

fn two_analyses() -> Value {
    json!({
        "metadata": {"hs3_version":"0.3"},
        "distributions": [{"name":"g","type":"gaussian_dist","x":"x","mean":"mean","sigma":"width"}],
        "domains": [
            {"name":"narrow","type":"product_domain","axes":[{"name":"mean"},{"name":"width","value":1}]},
            {"name":"wide","type":"product_domain","axes":[{"name":"mean"},{"name":"width","value":3}]}
        ],
        "likelihoods":[{"name":"L","distributions":["g"],"data":[0]}],
        "analyses":[{"name":"fit1","likelihood":"L","domains":["narrow"]},
                    {"name":"fit2","likelihood":"L","domains":["wide"]}]
    })
}

#[test]
fn analyses_select_their_own_fixed_values() {
    let source = two_analyses().to_string();
    let m = read_hs3_with(&source, Hs3Mode::Strict).unwrap().module;
    let rhs = |name| {
        m.bindings()
            .find(|(_, b)| m.resolve(b.name) == name)
            .unwrap()
            .1
            .rhs
    };
    assert_eq!(rhs("L"), rhs("fit1"));
    assert_ne!(rhs("fit1"), rhs("fit2"));
    let text = print_with(&m, Syntax::Minimal);
    assert!(!text.contains("standard_module"), "{text}");
    assert!(text.contains("mean = elementof(reals)"), "{text}");
}

#[test]
fn observable_label_can_match_the_dataset_name() {
    let mut doc = two_analyses();
    doc["data"] = json!([{"name":"x","type":"point","value":2,"axes":[{"name":"x"}]}]);
    doc["likelihoods"][0]["data"] = json!(["x"]);
    let m = read_hs3_with(&doc.to_string(), Hs3Mode::Strict)
        .unwrap()
        .module;
    let text = print_with(&m, Syntax::Minimal);
    assert!(text.contains("x = 2.0"), "{text}");
    assert_eq!(
        m.bindings()
            .filter(|(_, b)| m.resolve(b.name) == "x")
            .count(),
        1
    );
}

#[test]
fn pure_model_analysis_declares_its_unpaired_variate() {
    let mut doc = two_analyses();
    doc["likelihoods"][0]["data"] = Value::Null;
    let err = check_hs3(&doc.to_string()).unwrap_err().to_string();
    assert!(
        err.contains("domain or a constant parameter point for `x`"),
        "{err}"
    );
    for domain in doc["domains"].as_array_mut().unwrap() {
        domain["axes"]
            .as_array_mut()
            .unwrap()
            .push(json!({"name":"x"}));
    }
    let m = read_hs3_with(&doc.to_string(), Hs3Mode::Strict)
        .unwrap()
        .module;
    let text = print_with(&m, Syntax::Minimal);
    assert!(!text.contains("likelihoodof("), "{text}");
}
