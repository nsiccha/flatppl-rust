//! Keep independent normalization effects on one tensor interpolation axis.

#[test]
fn repeated_pyhf_modifiers_keep_the_last_sample_local_payload() {
    let mut doc = serde_json::json!({
        "channels": [{"name": "c", "samples": [
            {"name": "s", "data": [10.0], "modifiers": [
                {"name": "alpha", "type": "normsys", "data": {"lo": 0.8, "hi": 1.2}},
                {"name": "alpha", "type": "histosys", "data": {"lo_data": [8.0, 6.0], "hi_data": [12.0, 14.0]}},
                {"name": "alpha", "type": "normsys", "data": {"lo": 0.7, "hi": 1.3}},
                {"name": "alpha", "type": "histosys", "data": {"lo_data": [8.0], "hi_data": [12.0]}}
            ]},
            {"name": "other", "data": [20.0], "modifiers": [
                {"name": "alpha", "type": "normsys", "data": {"lo": 0.9, "hi": 1.1}}
            ]}
        ]}],
        "observations": [{"name": "c", "data": [30.0]}],
        "measurements": [{"name": "m", "config": {"poi": "alpha"}}]
    });
    let emit = |doc: &serde_json::Value| {
        let module = flatppl_pyhf::read_pyhf(&doc.to_string()).unwrap();
        flatppl_syntax::print_with(&module, flatppl_syntax::Syntax::Minimal)
    };
    let repeated = emit(&doc);
    let modifiers = doc["channels"][0]["samples"][0]["modifiers"]
        .as_array_mut()
        .unwrap();
    modifiers[1] = modifiers.pop().unwrap();
    modifiers[0] = modifiers.pop().unwrap();
    assert_eq!(repeated, emit(&doc));
}

#[test]
fn long_scalar_products_keep_per_bin_factors_separate() {
    let sample = |name: &str, count: usize| {
        let mut modifiers: Vec<_> = (0..count)
            .map(|i| serde_json::json!({"name": format!("f{i}"), "type": "normfactor", "data": null}))
            .collect();
        modifiers.push(serde_json::json!({"name": "gamma", "type": "shapefactor", "data": null}));
        modifiers.push(serde_json::json!({"name": "last", "type": "normfactor", "data": null}));
        serde_json::json!({"name": name, "data": [10.0, 20.0], "modifiers": modifiers})
    };
    let doc = serde_json::json!({
        "channels": [{"name": "c", "samples": [sample("short", 95), sample("long", 96)]}],
        "observations": [{"name": "c", "data": [20.0, 40.0]}],
        "measurements": [{"name": "m", "config": {"poi": "f0"}}]
    });
    let module = flatppl_pyhf::read_pyhf(&doc.to_string()).unwrap();
    let text = flatppl_syntax::print_with(&module, flatppl_syntax::Syntax::Minimal);
    // Each run of scalars between per-bin factors folds into one row, so the
    // rows keep the chain's order. A run of 96 reduces with `prod`.
    let short = (1..95).fold("f0".to_owned(), |acc, i| format!("mul({acc}, f{i})"));
    let long = (0..96)
        .map(|i| format!("f{i}"))
        .collect::<Vec<_>>()
        .join(", ");
    assert!(
        text.contains(&format!(
            "c_factors = array(cat(fill({short}, 2), gamma, fill(last, 2), \
         fill(prod([{long}]), 2), gamma, fill(last, 2)), [2, 3, 2], [1, 2, 3])"
        )),
        "{text}"
    );
    assert_eq!(text.matches("prod(").count(), 1, "{text}");
}

#[test]
fn normsys_interpolation_reuses_factors_across_samples_and_channels() {
    let mut doc: serde_json::Value = serde_json::from_str(
        r#"{
          "channels": [{"name": "c", "samples": [
            {"name": "signal", "data": [10.0, 20.0], "modifiers": [
              {"name": "mu", "type": "normfactor", "data": null},
              {"name": "shared", "type": "normsys", "data": {"lo": 0.8, "hi": 1.3}}
            ]},
            {"name": "background", "data": [30.0, 40.0], "modifiers": [
              {"name": "shared", "type": "normsys", "data": {"lo": 0.9, "hi": 1.1}},
              {"name": "other", "type": "normsys", "data": {"lo": 0.8, "hi": 1.3}}
            ]}
          ]}],
          "observations": [{"name": "c", "data": [42.0, 58.0]}],
          "measurements": [{"name": "m", "config": {"poi": "mu"}}]
        }"#,
    )
    .unwrap();
    let mut repeated = doc["channels"][0]["samples"][0].clone();
    repeated["name"] = "other_signal".into();
    doc["channels"][0]["samples"]
        .as_array_mut()
        .unwrap()
        .push(repeated);
    let mut distinct = doc["channels"][0]["samples"][0].clone();
    distinct["name"] = "other_response".into();
    distinct["modifiers"][1]["data"]["hi"] = 1.1.into();
    doc["channels"][0]["samples"]
        .as_array_mut()
        .unwrap()
        .push(distinct);
    let mut channel = doc["channels"][0].clone();
    channel["name"] = "d".into();
    doc["channels"].as_array_mut().unwrap().push(channel);
    doc["observations"]
        .as_array_mut()
        .unwrap()
        .push(serde_json::json!({"name": "d", "data": [51.0, 79.0]}));
    let module = flatppl_hs3::read(&doc.to_string()).unwrap();
    let text = flatppl_syntax::print_with(&module, flatppl_syntax::Syntax::Minimal);
    // Scalar calls clone the degree-six interpolation body for every effect.
    // The published nuisance identities and per-sample responses remain distinct.
    assert_eq!(
        text.matches("pyhf_helpers.normsys_factor").count(),
        1,
        "{text}"
    );
    // The four unique factors differ in parameter, low, or high. Only exact
    // repeats share a lane; three distinct factors have a low endpoint of 0.8.
    assert_eq!(text.matches("0.8").count(), 3, "{text}");
}

#[test]
fn a_product_can_mix_linear_and_exponential_interpolation() {
    let modifiers: Vec<_> = ["lin", "lin", "log", "log"]
        .iter()
        .enumerate()
        .map(|(i, kind)| {
            serde_json::json!({"parameter":format!("p{i}"),"type":"normsys",
            "interpolation":kind,"data":{"lo":0.5,"hi":4}})
        })
        .collect();
    let doc = serde_json::json!({
        "metadata":{"hs3_version":"0.2"},
        "distributions":[{"name":"ch","type":"histfactory_dist",
            "samples":[{"name":"s","data":{"contents":[10]},"modifiers":modifiers}]}],
        "data":[{"name":"obs","type":"binned","contents":[20]}],
        "likelihoods":[{"name":"main","distributions":["ch"],"data":["obs"]}]
    });
    let module = flatppl_hs3::read_hs3(&doc.to_string()).unwrap();
    let text = flatppl_syntax::print_with(&module, flatppl_syntax::Syntax::Minimal);
    for (kind, params) in [("pwlin", "p0, p1"), ("pwexp", "p2, p3")] {
        assert!(
            text.contains(&format!(
                "broadcast(hepphys.interp_{kind}, [0.5, 0.5], 1.0, [4.0, 4.0], [{params}])"
            )),
            "{text}"
        );
    }
}

#[test]
fn singleton_factors_keep_native_interpolation_kinds() {
    let channel = |name, interpolation| {
        serde_json::json!({
            "name": name, "type": "histfactory_dist",
            "samples": [{"name": "s", "data": {"contents": [10.0]},
                "modifiers": [{"parameter": "alpha", "type": "normsys",
                    "interpolation": interpolation, "data": {"lo": 0.8, "hi": 1.3}}]}]
        })
    };
    let doc = serde_json::json!({
        "metadata": {"hs3_version":"0.2"},
        "distributions": [channel("a", "lin"), channel("b", "log"), channel("c", "lin")],
        "data": [{"name": "observed", "type": "binned", "contents": [12.0]}],
        "likelihoods": [{"name": "main", "distributions": ["a", "b", "c"],
            "data": ["observed", "observed", "observed"]}]
    });
    let module = flatppl_hs3::read_hs3(&doc.to_string()).unwrap();
    let text = flatppl_syntax::print_with(&module, flatppl_syntax::Syntax::Minimal);
    assert_eq!(
        text.matches("hepphys.interp_pwlin(0.8, 1.0, 1.3, alpha)")
            .count(),
        2,
        "{text}"
    );
    assert_eq!(
        text.matches("hepphys.interp_pwexp(0.8, 1.0, 1.3, alpha)")
            .count(),
        1,
        "{text}"
    );
    assert_eq!(
        text.matches("alpha_constraint_likelihood =").count(),
        1,
        "{text}"
    );
}

#[test]
fn scalar_runs_multiply_rows_of_one_lane_tensor() {
    let normsys = |name: &str, lo: f64, hi: f64| serde_json::json!({"name": name, "type": "normsys", "data": {"lo": lo, "hi": hi}});
    let doc = serde_json::json!({
        "channels": [
            {"name": "c", "samples": [
                {"name": "signal", "data": [10.0, 20.0], "modifiers": [
                    normsys("a", 0.9, 1.1),
                    {"name": "mu", "type": "normfactor", "data": null},
                    normsys("b", 0.8, 1.2),
                    {"name": "g", "type": "shapefactor", "data": null},
                    normsys("c", 0.7, 1.3)
                ]},
                {"name": "background", "data": [30.0, 40.0], "modifiers": [
                    normsys("a", 0.9, 1.1), normsys("c", 0.7, 1.3)
                ]},
                {"name": "other", "data": [1.0, 2.0], "modifiers": [
                    normsys("c", 0.7, 1.3), normsys("b", 0.8, 1.2), normsys("a", 0.9, 1.1)
                ]}
            ]},
            {"name": "d", "samples": [
                {"name": "signal", "data": [5.0], "modifiers": [
                    normsys("a", 0.9, 1.1), normsys("c", 0.7, 1.3),
                    normsys("e", 0.6, 1.4), normsys("f", 0.5, 1.5)
                ]}
            ]}
        ],
        "observations": [{"name": "c", "data": [42.0, 58.0]}, {"name": "d", "data": [6.0]}],
        "measurements": [{"name": "m", "config": {"poi": "mu"}}]
    });
    let module = flatppl_pyhf::read_pyhf(&doc.to_string()).unwrap();
    let text = flatppl_syntax::print_with(&module, flatppl_syntax::Syntax::Minimal);
    for line in [
        // Each run owns a contiguous row, including a single factor.
        // Unit padding uses the row's own parameter.
        "normsys_interp_poly6_exp_lanes = broadcast(pyhf_helpers.normsys_factor, \
         [0.9, 0.7, 0.6, 0.5, 0.7, 0.8, 0.9, 1.0, 0.9, 0.8, 0.9, 0.7, 0.7, 1.0], \
         [1.1, 1.3, 1.4, 1.5, 1.3, 1.2, 1.1, 1.0, 1.1, 1.2, 1.1, 1.3, 1.3, 1.0], \
         [a, c, e, f, c, b, a, c, a, b, a, c, c, c])",
        // Each width class reshapes one slice of the lanes and multiplies
        // each row. A class can span several channels.
        "normsys_interp_poly6_exp_products_4 = aggregate(prod, [.row], \
         get(array(get(normsys_interp_poly6_exp_lanes, [1, 2, 3, 4, 5, 6, 7, 8]), \
         [2, 4], [1, 2]), .row, .col))",
        "normsys_interp_poly6_exp_products_2 = aggregate(prod, [.row], \
         get(array(get(normsys_interp_poly6_exp_lanes, [9, 10, 11, 12, 13, 14]), \
         [3, 2], [1, 2]), .row, .col))",
        // Run products keep the order in which channels requested them.
        "normsys_interp_poly6_exp_products = [get(normsys_interp_poly6_exp_products_2, 1), \
         get(normsys_interp_poly6_exp_products_2, 2), get(normsys_interp_poly6_exp_products_2, 3), \
         get(normsys_interp_poly6_exp_products_4, 2), get(normsys_interp_poly6_exp_products_4, 1)]",
        // A per-bin factor still splits the run. The channel sums all
        // rows in sample order.
        "c_factors = array(cat(fill(mul(get(normsys_interp_poly6_exp_products, 1), mu), 2), g, \
         fill(get(normsys_interp_poly6_exp_products, 3), 2)), [1, 3, 2], [1, 2, 3])",
        "c_factors_2 = array(cat(fill(get(normsys_interp_poly6_exp_products, 2), 2), \
         fill(get(normsys_interp_poly6_exp_products, 4), 2)), [2, 1, 2], [1, 2, 3])",
        "c_expected = pyhf_helpers.expected_counts(rowstack([get(c_yields, 1, all), \
         get(c_yields_2, 1, all), get(c_yields_2, 2, all)]))",
        "d_factors = array(cat(fill(get(normsys_interp_poly6_exp_products, 5), 1)), [1, 1, 1], [1, 2, 3])",
    ] {
        assert!(text.contains(line), "missing `{line}` in:\n{text}");
    }
    // No per-channel factor vector is bound once runs read the lane tensor.
    assert!(!text.contains("_normsys_interp_poly6_exp ="), "{text}");
}

#[test]
fn a_lone_run_keeps_its_own_width() {
    let normsys = |name: &str, lo: f64, hi: f64| serde_json::json!({"name": name, "type": "normsys", "data": {"lo": lo, "hi": hi}});
    let doc = serde_json::json!({
        "channels": [{"name": "c", "samples": [{"name": "s", "data": [10.0], "modifiers": [
            normsys("a", 0.9, 1.1), normsys("b", 0.8, 1.2), normsys("c", 0.7, 1.3),
            normsys("d", 0.6, 1.4), normsys("e", 0.5, 1.5),
            {"name": "mu", "type": "normfactor", "data": null}
        ]}]}],
        "observations": [{"name": "c", "data": [11.0]}],
        "measurements": [{"name": "m", "config": {"poi": "mu"}}]
    });
    let module = flatppl_pyhf::read_pyhf(&doc.to_string()).unwrap();
    let text = flatppl_syntax::print_with(&module, flatppl_syntax::Syntax::Minimal);
    // Padding a lone row to a tree width would repeat its parameter in alpha.
    assert!(
        text.contains(
            "normsys_interp_poly6_exp_lanes = broadcast(pyhf_helpers.normsys_factor, \
             [0.9, 0.8, 0.7, 0.6, 0.5], [1.1, 1.2, 1.3, 1.4, 1.5], [a, b, c, d, e])"
        ),
        "{text}"
    );
}

#[test]
fn a_width_class_pads_short_samples_within_the_padding_bound() {
    let sample = |name: &str, per_bin: bool| {
        let mut modifiers = vec![
            serde_json::json!({"name": format!("n_{name}"), "type": "normfactor", "data": null}),
        ];
        if per_bin {
            modifiers.push(serde_json::json!({"name": "g", "type": "shapefactor", "data": null}));
        }
        serde_json::json!({"name": name, "data": [1.0, 2.0], "modifiers": modifiers})
    };
    let samples: Vec<_> = (0..8).map(|i| sample(&format!("s{i}"), i < 7)).collect();
    let doc = serde_json::json!({
        "channels": [{"name": "c", "samples": samples}],
        "observations": [{"name": "c", "data": [8.0, 16.0]}],
        "measurements": [{"name": "m", "config": {"poi": "n_s0"}}]
    });
    let module = flatppl_pyhf::read_pyhf(&doc.to_string()).unwrap();
    let text = flatppl_syntax::print_with(&module, flatppl_syntax::Syntax::Minimal);
    // One unit row in 16 stays under the bound, so all samples share a call.
    assert_eq!(
        text.matches("pyhf_helpers.sample_yields(").count(),
        1,
        "{text}"
    );
    assert!(
        text.contains("fill(n_s7, 2), fill(1.0, 2)), [8, 2, 2], [1, 2, 3])"),
        "{text}"
    );
}
