#![cfg(feature = "json")]
use flatppl_mathdoc::json::{export_math, render_math};
use serde_json::{Value, json};

fn read(source: &str, style: Value) -> Value {
    let request = json!({"source":source,"presentation":style,"document":true,"formats":["mathml","typst","tex"]});
    serde_json::from_str(&render_math(&request.to_string()).unwrap()).unwrap()
}
fn row<'a>(r: &'a Value, name: &str) -> &'a Value {
    r["bindings"]
        .as_array()
        .unwrap()
        .iter()
        .find(|x| x["name"] == name)
        .unwrap()
}

const MODEL: &str = "observations = table(group = [1,2,3,1,2,3], x = [-1.2,0.4,1.1,-0.3,0.8,2.0])\na ~ iid(Normal(0.0,1.0),3)\nb ~ Normal(0.0,1.0)\neta = a[observations.group] .+ b .* observations.x\np = invlogit.(eta)\ny ~ Bernoulli.(p)\nother ~ iid(Normal(0.0,1.0),6)";

#[test]
fn different_ranges_use_distinct_free_indices() {
    let r = read(MODEL, json!({}));
    assert_eq!(row(&r, "a")["annotation"], "j = 1, …, 3");
    assert!(row(&r, "a")["tex"].as_str().unwrap().starts_with("a_{j}"));
    for name in ["eta", "p", "y", "other"] {
        assert_eq!(row(&r, name)["annotation"], "i = 1, …, 6");
    }
    let r = read(
        "i = 2\nx = [1,2]\ny = [1,2,3]\na = x .+ i\nb = y .+ i",
        json!({}),
    );
    assert_eq!(row(&r, "a")["tex"], "a_{k} = x_{k} + i");
    assert_eq!(row(&r, "b")["tex"], "b_{j} = y_{j} + i");
}

#[test]
fn following_a_free_index_keeps_authored_sums_bound() {
    let source = "x = [1,2,3]\ny = [1,2,3,4,5,6]\nz = x .+ aggregate(sum, [], y[.j])";
    let r = read(source, json!({}));
    assert_eq!(row(&r, "z")["annotation"], "k = 1, …, 3");
    let r = read(source, json!({"follow":{"name":"z","index":2}}));
    let z = row(&r, "z")["tex"].as_str().unwrap();
    assert_eq!(z, r"z_{2} = 2 + \sum_{j} y_{j}");
}

#[test]
fn indexing_follows_the_gather_instead_of_matching_lengths() {
    let r = read(MODEL, json!({"follow":{"name":"y","index":5}}));
    let eta = row(&r, "eta")["tex"].as_str().unwrap();
    assert!(eta.contains("a_{2}") && eta.contains("0.8"), "{eta}");
    assert_eq!(row(&r, "a")["annotation"], "j = 2 of 3");
    assert_eq!(row(&r, "other")["annotation"], "i = 1, …, 6");
    assert_eq!(row(&r, "y")["annotation"], "i = 5 of 6");
    assert_eq!(
        row(&r, "eta")["refs"],
        row(&read(MODEL, json!({"mode":"explicit"})), "eta")["refs"]
    );
    assert_eq!(
        read(MODEL, json!({"follow":{"name":"y","index":0}})),
        read(MODEL, json!({}))
    );
}

#[test]
fn names_and_rows_are_local_to_a_request() {
    let src = format!("# @math observations.group = j\n{MODEL}");
    let r = read(&src, json!({}));
    let eta = row(&r, "eta");
    assert!(
        eta["mathml"]
            .as_str()
            .unwrap()
            .contains("data-flatppl-path=\"observations.group\"")
    );
    assert!(eta["tex"].as_str().unwrap().contains("j_{i}"));
    let v = read(&src, json!({"mode":"expanded","rows":{"eta":"explicit"}}));
    assert!(
        row(&v, "p")["tex"]
            .as_str()
            .unwrap()
            .contains("observations")
    );
    assert!(!row(&v, "eta")["tex"].as_str().unwrap().contains("j_{i}"));
    assert!(row(&r, "a")["typst"].as_str().unwrap().contains("iid"));
}

#[test]
fn one_vector_is_shared_by_the_kernel_likelihood_and_integral() {
    let src = "theta = 0.1\na ~ Normal(0,1)\nb ~ Normal(0,1)\nc ~ Normal(0,1)\ny ~ Normal(a+b+c,1)\nK = kernelof(record(y=y),a,b,c)\nL = likelihoodof(K,record(y=0.1))\nprior = lawof(record(a=a,b=b,c=c))\npost = bayesupdate(L,prior)";
    let r = read(src, json!({}));
    for id in ["K", "L", "post"] {
        assert!(
            row(&r, id)["mathml"]
                .as_str()
                .unwrap()
                .contains("data-flatppl-group=\"@a,b,c\""),
            "{id}"
        );
    }
    assert_eq!(
        row(&r, "post")["tex"]
            .as_str()
            .unwrap()
            .matches('φ')
            .count(),
        2
    );
    let all = read(src, json!({"unpack":["@a,b,c"]}));
    assert!(!row(&all, "post")["tex"].as_str().unwrap().contains('φ'));
    assert_eq!(row(&r, "post")["refs"], row(&all, "post")["refs"]);
    let doc =
        export_math(&json!({"source":src,"presentation":{},"document":"tex"}).to_string()).unwrap();
    assert!(doc.contains("Parameters") && doc.contains('φ'));
}

#[test]
fn compact_idioms_keep_their_preconditions() {
    let src = "s ~ normalize(truncate(Cauchy(0, 5),interval(0,inf)))\nt ~ truncate(Cauchy(0,5),interval(0,inf))\nu ~ normalize(truncate(Normal(2,1),interval(0,inf)))\nx = [1.0,2.0,3.0]\nT = sum(x)\nX = colstack([ones(lengthof(x)),x])\nm = normalize(superpose(weighted(2,Normal(0,1)),weighted(3,Normal(1,1))))\nz = logdensityof(iid(Normal(0,1),3),x)";
    let r = read(src, json!({}));
    for (name, expected) in [
        ("s", "HalfCauchy"),
        ("X", "mtable"),
        ("T", "∑"),
        ("m", "Mix"),
        ("z", "∑"),
    ] {
        assert!(
            row(&r, name)["mathml"].as_str().unwrap().contains(expected),
            "{name}"
        );
    }
    for id in ["t", "u"] {
        assert!(!row(&r, id)["tex"].as_str().unwrap().contains("Half"));
    }
    assert!(
        !row(&read(src, json!({"mode":"explicit"})), "s")["tex"]
            .as_str()
            .unwrap()
            .contains("Half")
    );
}

#[test]
fn keep_aliases_distinct_from_indices_and_constants() {
    for name in ["initial", "xylophone_initial"] {
        let src = format!("x = [1,2,3]\n{name} = 2\ny = sum(x .* {name})");
        let doc = read(&src, json!({}));
        let alias = row(&doc, name)["tex"].as_str().unwrap();
        assert!(
            !alias.starts_with("i =") && !alias.starts_with("x_{i} ="),
            "{alias}"
        );
    }
    let doc = read("# @math b = pi\nb = 2\nz = pi + b", json!({}));
    assert!(!row(&doc, "b")["tex"].as_str().unwrap().starts_with("π ="));
}

#[test]
fn expanding_and_tracing_preserve_scopes_and_products() {
    let doc = read("a = 2\nb = 3\nz = a * b", json!({"mode":"expanded"}));
    assert_eq!(row(&doc, "z")["tex"], r"z = 2 \cdot 3");
    let doc = read(
        "x = [1,2,3]\ny = 2 .* x",
        json!({"follow":{"name":"y","index":2}}),
    );
    assert_eq!(row(&doc, "y")["tex"], r"y_{2} = 2 \cdot 2");
    let doc = read(
        "x = [1,2,3]\ny = sum(x)\nz = y .+ x",
        json!({"mode":"expanded","follow":{"name":"z","index":2}}),
    );
    let z = row(&doc, "z")["tex"].as_str().unwrap();
    assert!(
        z.contains("i = 1") && z.contains("x_{i}") && z.ends_with("+ 2"),
        "{z}"
    );
    let doc = read(
        MODEL,
        json!({"mode":"expanded","follow":{"name":"y","index":5}}),
    );
    for name in ["y", "p", "eta", "observations"] {
        assert_eq!(row(&doc, name)["range"]["selected"], 5, "{name}");
    }
    assert!(row(&doc, "y")["tex"].as_str().unwrap().contains("0.8"));
}

#[test]
fn singleton_broadcasts_and_indirect_gathers_use_their_own_indices() {
    let follow = json!({"follow":{"name":"y","index":3}});
    let doc = read("x = [1,2,3]\nu = [5]\ny = u .+ x", follow.clone());
    assert_eq!(row(&doc, "y")["tex"], "y_{3} = u_{1} + 3");
    for expr in ["u .+ x", "x .+ u"] {
        let src = format!("x = [1,2,3]\nu ~ iid(Normal(0,1),1)\ny = {expr}");
        let doc = read(&src, follow.clone());
        let y = row(&doc, "y")["tex"].as_str().unwrap();
        assert!(y.contains("u_{1}"), "{y}");
    }
    let src = "obs = table(group = [1,2,1,1])\ngroup = obs.group\nn = 2\na ~ iid(Normal(0,1),n)\nmu = a[group]\ny ~ Normal.(mu,1)";
    let doc = read(src, follow);
    assert_eq!(row(&doc, "a")["refs"], json!(["n"]));
    assert_eq!(row(&doc, "a")["range"]["selected"], 1);
    assert_eq!(row(&doc, "obs")["range"]["selected"], 3);
    assert_eq!(row(&doc, "mu")["tex"], "μ_{3} = a_{1}");
    assert!(
        doc["notation"]
            .as_array()
            .unwrap()
            .iter()
            .all(|n| n["name"] != "metric-equality")
    );
}

#[test]
fn unresolved_arguments_can_expand_singletons() {
    let doc = read(
        "U = [0.7]\nf(t) = U .* t\nx = f([1.0, 2.0, 3.0])",
        json!({"mode":"compact"}),
    );
    let tex = row(&doc, "f")["tex"].as_str().unwrap();
    assert!(tex.contains("U_{1}"), "{tex}");
    assert!(!tex.contains("i = 1}^{1}"), "{tex}");
}

#[test]
fn nested_broadcast_indexes_each_operand_on_its_own_axes() {
    let src = "A = addaxes([1.0,2.0],0,1)
               B = rowstack([[1.0,2.0],[3.0,4.0]])
               f(t) = (A ./ t) .* exp.(B ./ (t .* t))";
    let doc = read(src, json!({"mode":"compact"}));
    let tex = row(&doc, "f")["tex"].as_str().unwrap();
    assert!(tex.contains("A_{i , 1}"), "{tex}");
    assert!(tex.contains("B_{i , j}"), "{tex}");
    assert!(tex.contains("j = 1}^{2}"), "{tex}");
}

#[test]
fn expansion_keeps_inline_function_parameters_bound() {
    let source = "x ~ Normal(0,1)\nu = x + 3\nz = pushfwd(functionof(u*u,u),Normal(0,1))";
    let expanded = read(source, json!({"mode":"expanded"}));
    let explicit = read(source, json!({"mode":"explicit"}));
    assert_eq!(row(&expanded, "z")["tex"], row(&explicit, "z")["tex"]);
}

#[test]
fn reserve_the_indexed_forms_of_new_aliases() {
    let r = read(
        "x_i = 5\nobs = table(x=[1,2,3])\ny = x_i .+ obs.x",
        json!({}),
    );
    let y = row(&r, "y")["tex"].as_str().unwrap();
    assert_eq!(y.matches("x_{i}").count(), 1, "{y}");
    let r = read(
        "exposure = [1,2,3]\nexposure_initial = 2\ny = sum(exposure .* exposure_initial)",
        json!({}),
    );
    let y = row(&r, "y")["tex"].as_str().unwrap();
    assert_eq!(y.matches("e_{i}").count(), 1, "{y}");
}
