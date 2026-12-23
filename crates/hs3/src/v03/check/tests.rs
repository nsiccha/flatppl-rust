use super::*;
use serde_json::json;

#[test]
fn reports_independent_errors_at_their_document_paths() {
    let v = json!({"metadata":{"hs3_version":"0.3"},"distributions":[
            {"name":"PI","type":"gaussian_dist","x":"x","mean":{}},
            {"name":"dupe","type":"poisson_dist","x":"y","mean":1}],
            "functions":[{"name":"dupe","type":"generic","expression":"x +"}],
            "likelihoods":[{"name":"l","distributions":["absent"],"data":[null,0]}]});
    let ds = validate(&v).0;
    let paths: BTreeSet<_> = ds.iter().map(|d| d.path.as_str()).collect();
    for path in [
        "/distributions/0/name",
        "/distributions/0/mean",
        "/distributions/0/sigma",
        "/functions/0/name",
        "/functions/0/expression",
        "/likelihoods/0/distributions/0",
        "/likelihoods/0/data",
        "/likelihoods/0/data/0",
    ] {
        assert!(paths.contains(path), "missing {path}: {paths:?}");
    }
}

#[test]
fn rejects_unknown_components_at_their_json_pointers() {
    let v = json!({"metadata":{"hs3_version":"0.3"},"distributons":[], "misc":{"anything":true},
            "distributions":[{"name":"normal","type":"gaussian_dist","x":"x","mean":0,"sigma":1,"sigm/a":2}]});
    let ds = validate(&v).0;
    let paths: BTreeSet<_> = ds.iter().map(|d| d.path.as_str()).collect();
    assert_eq!(
        paths,
        BTreeSet::from(["/distributons", "/distributions/0/sigm~1a"])
    );
}

#[test]
fn check_pairings_without_an_analysis() {
    let mut v = json!({"metadata":{"hs3_version":"0.3"},
            "domains":[{"name":"domain","type":"product_domain","axes":[{"name":"region","categories":["a","b"]}]}],
            "distributions":[
                {"type":"gaussian_dist","name":"g","x":"x","mean":0,"sigma":1},
                {"type":"array_dist","name":"arr","component_type":"gaussian_dist","default_parameters":{"mean":0,"sigma":1},"components":[{"x":"x"},{"x":"y"}]},
                {"type":"histfactory_dist","name":"shape","axes":[{"name":"x","nbins":2,"min":0,"max":2}],"samples":[{"data":{"contents":[1,2]},"modifiers":[]}]},
                {"type":"bincounts_extended_dist","name":"h","rate":5,"dist":"shape"},
                {"type":"combined_dist","name":"combo","columns":["region"],"components":[{"key":["a"],"dist":"g"}]}],
            "data":[{"name":"events","type":"unbinned","axes":[{"name":"z"}],"entries":[[1]]},
                {"name":"partial","type":"unbinned","axes":[{"name":"x"}],"entries":[[1]]},
                {"name":"bins","type":"binned","axes":[{"name":"x","edges":[0,0.5,2]}],"contents":[1,2]},
                {"name":"grouped","type":"combined","columns":["region"],"components":[{"key":["b"],"dataset":"partial"}]}],
            "likelihoods":[{"name":"fit","distributions":["g","arr","h","combo"],"data":["events","partial","bins","grouped"]}]});
    let crate::Error::Validation(ds) = crate::check_hs3(&v.to_string()).unwrap_err() else {
        panic!()
    };
    let paths: BTreeSet<_> = ds.iter().map(|d| d.path.as_str()).collect();
    assert_eq!(
        paths,
        BTreeSet::from([
            "/likelihoods/0/data/0",
            "/likelihoods/0/data/1",
            "/likelihoods/0/data/2",
            "/likelihoods/0/data/3"
        ])
    );
    v["data"][0]["axes"][0]["name"] = json!("x");
    v["data"][1]["axes"] = json!([{"name":"y"},{"name":"x"},{"name":"extra"}]);
    v["data"][1]["entries"] = json!([[2, 1, 0]]);
    v["data"][2]["axes"][0]["edges"] = json!([0, 1, 2]);
    v["data"][3]["components"][0]["key"] = json!(["a"]);
    crate::check_hs3(&v.to_string()).unwrap();
}

#[test]
fn checks_valid_documents_independently_of_lowering_and_analysis_names() {
    let v = json!({"metadata":{"hs3_version":"0.3"},
            "functions":[{"name":"resolution","type":"truth_model_function","x":"t"}],
            "distributions":[{"name":"decay","type":"decay_dist","resolutionModel":"resolution","t":"t","tau":1,"decayType":0}],
            "data":[{"name":"measurement","type":"point","value":2,"uncertainty":0.1}],
            "likelihoods":[{"name":"fit","distributions":["decay"],"data":["measurement"]}],
            "analyses":[{"name":"fit","likelihood":"fit","domains":[]}]});
    assert!(validate(&v).0.is_empty());
}

#[test]
fn constraint_terms_are_required_once_in_each_likelihood() {
    let mut v = json!({"metadata":{"hs3_version":"0.3"},"distributions":[
            {"type":"histfactory_dist","name":"h","axes":[{"name":"x","edges":[0,1]}],"samples":[{"data":{"contents":[3]},"modifiers":[{"type":"normfactor","parameters":["mu"],"constraints":["aux"]}]}]},
            {"type":"gaussian_dist","name":"aux","x":"z","mean":"mu","sigma":1}],
            "likelihoods":[{"name":"fit","distributions":["h"],"data":null,"aux_distributions":["aux"]}]});
    assert!(crate::check_hs3(&v.to_string()).is_ok());
    for listed in [json!([]), json!(["aux", "aux"])] {
        v["likelihoods"][0]["aux_distributions"] = listed;
        assert!(crate::check_hs3(&v.to_string()).is_err());
    }
}

#[test]
fn dependent_product_factors_fail_preflight() {
    let doc = serde_json::json!({
        "metadata":{"hs3_version":"0.3"},
        "functions":[{"name":"location","type":"sum","summands":["y",1]}],
        "distributions":[
            {"name":"px","type":"gaussian_dist","x":"x","mean":"location","sigma":1},
            {"name":"py","type":"gaussian_dist","x":"y","mean":0,"sigma":1},
            {"name":"p","type":"product_dist","factors":["px","py"]}
        ]
    });
    let message = crate::check_hs3(&doc.to_string()).unwrap_err().to_string();
    assert!(
        message.contains("/distributions/2") && message.contains("variate `y`"),
        "{message}"
    );
}

#[test]
fn combined_union_checks_components_without_observed_data() {
    let mut v = json!({"metadata":{"hs3_version":"0.3"},
            "domains":[{"name":"domain","type":"product_domain","axes":[{"name":"regions","categories":["a","b"]}]}],
            "distributions":[{"name":"first","type":"gaussian_dist","x":"x","mean":0,"sigma":1},
                {"name":"second","type":"gaussian_dist","x":"x","mean":0.0,"sigma":1.0},
                {"name":"union","type":"combined_dist","columns":["regions"],"components":[{"key":["a"],"dist":"first"},{"key":["b"],"dist":"second"}]}]});
    assert!(crate::check_hs3(&v.to_string()).is_ok());
    v["distributions"][1]["type"] = json!("normal_dist");
    assert!(crate::check_hs3(&v.to_string()).is_err());
}

#[test]
fn combined_templates_compare_both_axes_and_sample_contents() {
    let mut doc = json!({
        "metadata":{"hs3_version":"0.3"},
        "domains":[{"name":"domain","type":"product_domain","axes":[{"name":"region","categories":["a","b"]}]}],
        "distributions":[
            {"type":"histfactory_dist","name":"p","axes":[{"name":"x","edges":[0,1]}],"samples":[{"data":{"contents":[1]},"modifiers":[]}]},
            {"type":"histfactory_dist","name":"q","axes":[{"name":"x","edges":[0,1]}],"samples":[{"data":{"contents":[2]},"modifiers":[]}]},
            {"type":"combined_dist","name":"both","columns":["region"],"components":[{"key":["a"],"dist":"p"},{"key":["b"],"dist":"q"}]}],
        "data":[
            {"type":"binned","name":"one","axes":[{"name":"x","edges":[0,1]}],"contents":[1]},
            {"type":"binned","name":"two","axes":[{"name":"x","edges":[0,1]}],"contents":[2]},
            {"type":"combined","name":"bins","columns":["region"],"components":[{"key":["a"],"dataset":"one"},{"key":["b"],"dataset":"two"}]}],
        "likelihoods":[{"name":"fit","distributions":["both"],"data":["bins"]}]
    });
    crate::check_hs3(&doc.to_string()).unwrap();
    doc["distributions"][1]["samples"][0]["data"]["contents"][0] = json!(1.0);
    let error = crate::check_hs3(&doc.to_string()).unwrap_err();
    assert!(
        error.to_string().contains("different observations"),
        "{error}"
    );
    doc["distributions"][1]["axes"][0]["name"] = json!("y");
    doc["data"][1]["axes"][0]["name"] = json!("y");
    crate::check_hs3(&doc.to_string()).unwrap();
}

#[test]
fn rejects_cycles_through_generic_expressions() {
    let v = json!({"metadata":{"hs3_version":"0.3"},
            "functions":[{"name":"p","type":"generic","expression":"q+1"},{"name":"q","type":"sum","summands":["p",2]}]});
    assert!(
        validate(&v)
            .0
            .iter()
            .any(|d| d.path == "/functions/1/summands/0")
    );
}
