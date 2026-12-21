//! Supports and coordinates whose interval endpoints come from fixed data.

use std::path::PathBuf;

use flatppl_host::{Constant, Context, EmitOptions, LoadedModule};
use serde_json::{Value, json};

type Result<T = ()> = std::result::Result<T, Box<dyn std::error::Error>>;

struct Directory(PathBuf);

impl Directory {
    fn new(name: &str, files: &[(&str, &str)]) -> Result<Self> {
        let path = std::env::temp_dir().join(format!(
            "flatppl-host-supports-{name}-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&path)?;
        for (file, text) in files {
            std::fs::write(path.join(file), text)?;
        }
        Ok(Self(path))
    }

    fn model(&self) -> String {
        self.0.join("main.flatppl").to_string_lossy().into_owned()
    }
}

impl Drop for Directory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A named posterior over a Normal prior truncated to `set`.
fn posterior(data: &str, set: &str) -> String {
    format!(
        "{data}\nm ~ normalize(truncate(Normal(0.0, 2.0), {set}))\ny ~ Normal(m, 1.0)\n\
         Pi_prior = lawof(record(m = m))\nK = kernelof(record(y = y), m = m)\n\
         L = likelihoodof(K, record(y = 0.3))\nPi_post = bayesupdate(L, Pi_prior)"
    )
}

fn domain(module: &LoadedModule, name: &str) -> Value {
    let binding = module.bindings().into_iter().find(|b| b.name == name);
    serde_json::to_value(binding.unwrap().domain).unwrap()
}

fn record(set: Value) -> Value {
    json!({"set": "record", "fields": [{"name": "m", "set": set}]})
}

fn window() -> Value {
    record(json!({"set": "interval", "lo": 1.0, "hi": 2.5}))
}

fn limits() -> Constant {
    Constant::Record(vec![
        ("lo".into(), Constant::Real(1.0)),
        ("hi".into(), Constant::Real(2.5)),
    ])
}

#[test]
fn loaded_endpoints_bound_a_named_posterior() -> Result {
    let dir = Directory::new(
        "loaded",
        &[
            ("data.json", r#"{"lo": 1.0, "hi": 2.5, "half": 1.25}"#),
            ("left.json", "1.0"),
            ("right.json", "2.5"),
            ("ends.json", "[1.0, 2.5]"),
        ],
    )?;
    let data = "data = load_data(\"data.json\", cartprod(lo = reals, hi = reals, half = reals))";
    for (declarations, set) in [
        (data.to_string(), "interval(data.lo, data.hi)"),
        (
            format!("{data}\nleft = data.lo\nright = data.hi"),
            "interval(left, right)",
        ),
        (
            "left = load_data(\"left.json\", reals)\nright = load_data(\"right.json\", reals)"
                .into(),
            "interval(left, right)",
        ),
        (
            "ends = load_data(\"ends.json\", cartpow(reals, 2))".into(),
            "interval(ends[1], ends[2])",
        ),
        (
            data.to_string(),
            "interval(data.half - 0.25, 2.0 * data.half)",
        ),
    ] {
        let mut context = Context::default();
        let source = posterior(&declarations, set);
        let module = context.parse(&source, None, Some(&dir.model()))?;
        for name in ["Pi_prior", "Pi_post"] {
            assert_eq!(domain(&module, name), window(), "{name}: {source}");
        }
        // The likelihood interface reports the bound value's support too.
        let likelihood = module.bindings().into_iter().find(|b| b.name == "L");
        assert_eq!(
            serde_json::to_value(likelihood.unwrap().inputs)?,
            json!([{"name": "m", "domain": {"set": "interval", "lo": 1.0, "hi": 2.5}}])
        );
    }
    Ok(())
}

#[test]
fn bound_records_give_the_same_support_as_bound_scalars() -> Result {
    let mut context = Context::default();
    let scalars = context.parse(
        &posterior(
            "lo = external(reals)\nhi = external(reals)",
            "interval(lo, hi)",
        ),
        None,
        None,
    )?;
    let scalars = context.set(
        &scalars,
        &[
            ("lo".into(), Constant::Real(1.0)),
            ("hi".into(), Constant::Real(2.5)),
        ],
    )?;
    let declared = context.parse(
        &posterior(
            "limits = external(cartprod(lo = reals, hi = reals))",
            "interval(limits.lo, limits.hi)",
        ),
        None,
        None,
    )?;
    assert_eq!(
        domain(&declared, "Pi_post"),
        record(json!({"set": "reals"}))
    );
    let bound = context.set(&declared, &[("limits".into(), limits())])?;
    assert_eq!(domain(&scalars, "Pi_post"), window());
    assert_eq!(domain(&bound, "Pi_post"), window());
    Ok(())
}

#[test]
fn an_import_resolves_its_own_data_and_its_substituted_endpoints() -> Result {
    let dir = Directory::new(
        "imported",
        &[
            ("data.json", r#"{"lo": 1.0, "hi": 2.5}"#),
            (
                "own.flatppl",
                "data = load_data(\"data.json\", cartprod(lo = reals, hi = reals))\n\
                 prior = normalize(truncate(Normal(0.0, 2.0), interval(data.lo, data.hi)))",
            ),
            (
                "open.flatppl",
                "lo = external(reals)\nhi = external(reals)\n\
                 prior = normalize(truncate(Normal(0.0, 2.0), interval(lo, hi)))",
            ),
        ],
    )?;
    for source in [
        "p = load_module(\"own.flatppl\")\nm ~ p.prior\nPi = lawof(record(m = m))",
        "p = load_module(\"open.flatppl\", lo = 1.0, hi = 2.5)\nm ~ p.prior\nPi = lawof(record(m = m))",
    ] {
        let module = Context::default().parse(source, None, Some(&dir.model()))?;
        assert_eq!(domain(&module, "Pi"), window(), "{source}");
    }
    Ok(())
}

#[test]
fn loaded_endpoints_select_the_coordinates_of_literal_endpoints() -> Result {
    let dir = Directory::new("chart", &[("data.json", r#"{"lo": 1.0, "hi": 2.5}"#)])?;
    let mut context = Context::default();
    let mut constrain = |declarations: &str, set: &str| -> Result<String> {
        let source = format!(
            "{declarations}\nx = elementof({set})\ninputs = x\noutputs = logdensityof(Normal(0.0, 2.0), x)"
        );
        let query = context.parse(&source, None, Some(&dir.model()))?;
        let charts = context.transform(&query, true)?;
        Ok(charts.constrain.compile(&EmitOptions::default())?.stablehlo)
    };
    let literal = constrain("", "interval(1.0, 2.5)")?;
    let loaded = constrain(
        "data = load_data(\"data.json\", cartprod(lo = reals, hi = reals))",
        "interval(data.lo, data.hi)",
    )?;
    assert_eq!(loaded, literal);
    assert_ne!(loaded, constrain("", "reals")?);
    Ok(())
}

/// An array of vectors keeps its nesting when its endpoints come from a file.
#[test]
fn loaded_endpoints_bound_the_cells_of_a_nested_array() -> Result {
    let dir = Directory::new("nested", &[("data.json", r#"{"lo": 1.0, "hi": 2.5}"#)])?;
    let declaration = "data = load_data(\"data.json\", cartprod(lo = reals, hi = reals))";
    let nested = |set: &str| {
        format!(
            "{declaration}\n\
             cell = normalize(truncate(Normal(0.0, 2.0), {set}))\n\
             x ~ iid(iid(cell, 3), 2)\nprior = lawof(record(m = x))"
        )
    };
    let mut context = Context::default();
    let mut domains = Vec::new();
    for set in ["interval(data.lo, data.hi)", "interval(1.0, 2.5)"] {
        let module = context.parse(&nested(set), None, Some(&dir.model()))?;
        domains.push([domain(&module, "x"), domain(&module, "prior")]);
    }
    assert_eq!(domains[0], domains[1]);
    let text = domains[0][0].to_string();
    assert!(
        text.contains("\"lo\":1.0") && text.contains("\"hi\":2.5"),
        "{text}"
    );
    Ok(())
}

#[test]
fn varying_and_unreadable_endpoints_keep_the_inferred_set() -> Result {
    let dir = Directory::new("open", &[("data.json", r#"{"lo": 1.0, "hi": 2.5}"#)])?;
    let reals = record(json!({"set": "reals"}));
    let loaded = "load_data(\"data.json\", cartprod(lo = reals, hi = reals))";
    for (declarations, set, inputs) in [
        // A parameter moves the endpoint.
        ("lo = elementof(reals)".to_string(), "interval(lo, 2.5)", ""),
        (
            format!("data = {loaded}\nshift = elementof(reals)"),
            "interval(data.lo + shift, data.hi)",
            "",
        ),
        // The query supplies this data, so its file is never read.
        (
            format!("data = {loaded}"),
            "interval(data.lo, data.hi)",
            "\ninputs = data",
        ),
        (
            "data = load_data(\"missing.json\", cartprod(lo = reals, hi = reals))".into(),
            "interval(data.lo, data.hi)",
            "",
        ),
    ] {
        let source = posterior(&declarations, set) + inputs;
        let module = Context::default().parse(&source, None, Some(&dir.model()))?;
        assert_eq!(domain(&module, "Pi_post"), reals, "{source}");
    }
    Ok(())
}

#[test]
fn a_query_input_replaces_the_authored_endpoints() -> Result {
    let source = posterior(
        "limits = record(lo = 0.5, hi = 1.25)",
        "interval(2.0 * limits.lo, 2.0 * limits.hi)",
    );
    let mut context = Context::default();
    let authored = context.parse(&source, None, None)?;
    assert_eq!(domain(&authored, "Pi_post"), window());
    let supplied = context.parse(&(source + "\ninputs = limits"), None, None)?;
    assert_eq!(
        domain(&supplied, "Pi_post"),
        record(json!({"set": "reals"}))
    );
    Ok(())
}

#[test]
fn an_unreadable_source_leaves_other_endpoints_resolved() -> Result {
    let dir = Directory::new("partial", &[("data.json", r#"{"lo": 1.0, "hi": 2.5}"#)])?;
    let set = "cartprod(lo = reals, hi = reals)";
    let source = format!(
        "a = load_data(\"data.json\", {set})\nb = load_data(\"missing.json\", {set})\n\
         left ~ normalize(truncate(Normal(0.0, 2.0), interval(a.lo, a.hi)))\n\
         right ~ normalize(truncate(Normal(0.0, 2.0), interval(b.lo, b.hi)))"
    );
    let module = Context::default().parse(&source, None, Some(&dir.model()))?;
    assert_eq!(
        domain(&module, "left"),
        json!({"set": "interval", "lo": 1.0, "hi": 2.5})
    );
    assert_eq!(domain(&module, "right"), json!({"set": "reals"}));
    Ok(())
}
