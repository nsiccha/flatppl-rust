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
        text.contains("broadcast(") && text.contains("get(events, \"y\")"),
        "{text}"
    );
}

#[test]
fn root_gaussian_roles_belong_to_the_paired_observation() {
    let mut doc = json!({
        "metadata":{"hs3_version":"0.3","packages":[{"name":"ROOT","version":"6.42.00"}]},
        "distributions":[{"name":"g","type":"normal_dist","x":"reading","mean":"signal","sigma":1}],
        "data":[{"name":"known","type":"point","axes":[{"name":"signal","min":-2,"max":2}],"value":1},
                {"name":"observed","type":"point","axes":[{"name":"reading","min":0,"max":5}],"value":2}],
        "likelihoods":[{"name":"A","distributions":["g"],"data":["known"]},
                       {"name":"B","distributions":["g"],"data":["observed"]}],
        "domains":[{"name":"free","type":"product_domain","axes":[{"name":"reading"}]}],
        "analyses":[{"name":"fit","likelihood":"A","domains":["free"],"parameters_of_interest":["reading"]}]
    });
    let text = doc.to_string();
    assert!(check_hs3(&text).is_err());
    let converted = read_hs3_with(&text, Hs3Mode::RootCompatible).unwrap();
    assert_eq!(converted.warnings.len(), 1);
    assert_eq!(converted.warnings[0].path, "/likelihoods/0/data/0");
    let source = print_with(&converted.module, Syntax::Minimal);
    assert!(
        source.contains(
            "reading = normalize(truncate(Normal(mu = signal, sigma = 1.0), interval(0.0, 5.0)))"
        ),
        "{source}"
    );
    assert!(
        source.contains("record(mu = reading, sigma = 1.0), known"),
        "{source}"
    );
    assert!(
        source.contains("record(mu = signal, sigma = 1.0), observed"),
        "{source}"
    );

    doc["metadata"]["packages"] = json!([]);
    assert!(read_hs3_with(&doc.to_string(), Hs3Mode::RootCompatible).is_err());
}

#[test]
fn root_legacy_response_uses_the_same_pairing_rules() {
    let mut doc = json!({
        "metadata":{"hs3_version":"0.2","packages":[{"name":"ROOT","version":"6.41.01"}]},
        "distributions":[{"name":"g","type":"gaussian_dist","x":"a","mean":"b","sigma":1}],
        "parameter_points":[{"name":"default_values","parameters":[{"name":"a","value":2,"min":0,"max":3}]}],
        "data":[{"name":"events","type":"unbinned","axes":[{"name":"b","value":1,"min":0,"max":3}],"entries":[[1],[2]]}],
        "likelihoods":[{"name":"L","distributions":["g"],"data":["events"]}]
    });
    let converted = read_hs3_with(&doc.to_string(), Hs3Mode::RootCompatible).unwrap();
    let source = print_with(&converted.module, Syntax::Minimal);
    assert!(source.contains("a = a)"), "{source}");
    assert!(source.contains("get(events, \"b\")"), "{source}");

    doc["distributions"][0]["sigma"] = json!("b");
    let error = read_hs3_with(&doc.to_string(), Hs3Mode::RootCompatible)
        .err()
        .unwrap();
    assert!(
        error
            .to_string()
            .contains("width depends on the observed mean")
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
fn joint_observations_share_one_parameter_boundary() {
    let mut doc = two_analyses();
    doc["likelihoods"][0]["distributions"] = json!(["g", "g"]);
    doc["likelihoods"][0]["data"] = json!([0, 1]);
    let m = read_hs3_with(&doc.to_string(), Hs3Mode::Strict)
        .unwrap()
        .module;
    let text = print_with(&m, Syntax::Minimal);
    // Two distinct widths, each used by both observations.
    assert_eq!(text.matches("functionof(").count(), 2, "{text}");
    assert_eq!(
        text.matches("term_1 = 0.0, term_2 = 1.0").count(),
        2,
        "{text}"
    );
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
    assert_ne!(rhs("fit1"), rhs("fit2"));
    let text = print_with(&m, Syntax::Minimal);
    assert!(text.contains("fit1 = L\n"), "{text}");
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

#[test]
fn bounded_continued_poisson_uses_the_integer_mass() {
    let doc = json!({
        "metadata":{"hs3_version":"0.3"},
        "distributions":[{"name":"counts","type":"poisson_continuous_dist","x":"x","mean":"rate"}],
        "data":[{"name":"events","type":"unbinned","axes":[{"name":"x","min":1.2,"max":5.7}],
                 "entries":[[2.5]]}],
        "likelihoods":[{"name":"L","distributions":["counts"],"data":["events"]}]
    });
    let imported = read_hs3_with(&doc.to_string(), Hs3Mode::Strict).unwrap();
    let text = print_with(&imported.module, Syntax::Minimal);
    // Integers 2 through 5 give Q(6, rate) - Q(2, rate).
    assert!(
        text.contains("gammaincc(6.0, rate)") && text.contains("gammaincc(2.0, rate)"),
        "{text}"
    );
    assert!(!text.contains("totalmass("));
}

#[test]
fn only_root_compatibility_clips_a_shifted_shape_before_scaling() {
    let sample = json!({"data":{"contents":[1]},"modifiers":[
        {"type":"histosys","parameters":["a"],"data":{"lo":{"contents":[0]},"hi":{"contents":[2]}},
         "interpolation":{"type":"add","in":"poly1","out":null}},
        {"type":"normfactor","parameters":["mu"]}]});
    for samples in [json!([sample]), json!([sample, sample])] {
        let mut doc = json!({"metadata":{"hs3_version":"0.3","packages":[{"name":"ROOT","version":"6.42.00"}]},
            "distributions":[{"name":"channel","type":"histfactory_dist",
            "axes":[{"name":"x","min":0,"max":1,"nbins":1}],"samples":samples}]});
        let clips = |doc: &Value, mode| {
            let result = read_hs3_with(&doc.to_string(), mode).unwrap();
            print_with(&result.module, Syntax::Minimal).contains("broadcast(max,")
        };
        assert!(clips(&doc, Hs3Mode::RootCompatible));
        assert!(!clips(&doc, Hs3Mode::Strict));
        doc["metadata"] = json!({"hs3_version":"0.3"});
        assert!(!clips(&doc, Hs3Mode::RootCompatible));
    }
}

#[test]
fn root_can_label_both_parts_of_one_correlated_systematic() {
    let mut doc = json!({
        "metadata":{"hs3_version":"0.3"},
        "distributions":[{"name":"channel","type":"histfactory_dist",
            "axes":[{"name":"x","min":0,"max":1,"nbins":1}],
            "samples":[{"data":{"contents":[5]},"modifiers":[
                {"type":"normsys","name":"a","parameters":["a"],"data":{"lo":0.8,"hi":1.2},
                 "interpolation":{"type":"mult","in":"poly6","out":"exp"}},
                {"type":"histosys","name":"a","parameters":["a"],"data":{"lo":{"contents":[4]},"hi":{"contents":[8]}},
                 "interpolation":{"type":"add","in":"poly6","out":"poly1"}}]}]}]
    });
    let text = doc.to_string();
    assert!(check_hs3(&text).is_err());
    let export = read_hs3_with(&text, Hs3Mode::RootCompatible).unwrap();
    assert_eq!(export.warnings.len(), 1);
    let code = print_with(&export.module, Syntax::Minimal);
    assert!(
        code.contains("interp_poly6_exp") && code.contains("interp_poly6_lin"),
        "{code}"
    );
    assert_eq!(code.matches("a = elementof(").count(), 1);
    let mods = doc["distributions"][0]["samples"][0]["modifiers"]
        .as_array_mut()
        .unwrap();
    mods.push(mods[0].clone());
    assert!(read_hs3_with(&doc.to_string(), Hs3Mode::RootCompatible).is_err());
    doc["distributions"][0]["samples"][0]["modifiers"][1]["parameters"][0] = json!("b");
    doc["distributions"][0]["samples"][0]["modifiers"]
        .as_array_mut()
        .unwrap()
        .pop();
    assert!(read_hs3_with(&doc.to_string(), Hs3Mode::RootCompatible).is_err());
}

#[test]
fn standalone_root_models_use_only_unambiguous_event_axes() {
    let mut doc = json!({
        "metadata":{"hs3_version":"0.3","packages":[{"name":"ROOT","version":"6.42.00"}]},
        "distributions":[
            {"name":"polyshape","type":"polynomial_dist","coefficients":[1],"x":"x"},
            {"name":"shape","type":"generic_dist","expression":"1+abs(x*alpha)"}
        ],
        "domains":[{"name":"default_domain","type":"product_domain","axes":[
            {"name":"x","min":-2,"max":2,"nbins":100},{"name":"alpha","min":0,"max":10}]}],
        "data":[
            {"name":"one","type":"unbinned","axes":[{"name":"x","min":-2,"max":2}],"entries":[[1]]},
            {"name":"two","type":"unbinned","axes":[{"name":"x","min":-2,"max":2}],"entries":[[0]]}
        ]
    });
    let convert = |d: &Value| read_hs3_with(&d.to_string(), Hs3Mode::RootCompatible);
    assert!(read_hs3_with(&doc.to_string(), Hs3Mode::Strict).is_err());
    let result = convert(&doc).unwrap();
    assert_eq!(result.warnings.len(), 1);
    let text = print_with(&result.module, Syntax::Minimal);
    assert!(text.contains("alpha = elementof(reals)"), "{text}");
    assert!(text.contains("shape = joint(x = normalize("), "{text}");
    assert!(text.contains("Lebesgue(interval(-2.0, 2.0))"), "{text}");
    assert!(!text.contains("likelihoodof("));
    doc["data"][1]["axes"][0]["max"] = json!(3);
    assert!(convert(&doc).is_err());
    doc["data"].as_array_mut().unwrap().pop();
    doc["domains"][0]["axes"][0]["min"] = json!(-3);
    assert!(convert(&doc).is_err());
    doc["domains"][0]["axes"][0]["min"] = json!(-2);
    doc["metadata"]["packages"] = json!([]);
    assert!(convert(&doc).is_err());
}
