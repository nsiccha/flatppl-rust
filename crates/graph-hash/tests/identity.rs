use flatppl_graph_hash::Graph;
use flatppl_infer::{Level, ModuleBundle, infer_module};
use std::collections::HashMap;

fn hash(src: &str, targets: &[&str]) -> String {
    let mut m = flatppl_syntax::parse(src).unwrap();
    let bundle = ModuleBundle::new();
    infer_module(&mut m, &bundle, Level::Type);
    let sources = HashMap::new();
    let mut graph = Graph::new(&m, src, &bundle, &sources);
    if targets.is_empty() {
        graph.model()
    } else {
        graph.target(targets)
    }
    .unwrap()
    .digest()
}

#[test]
fn exact_encoding_and_literals() {
    assert_eq!(
        hash("answer = 2 + 3", &["answer"]),
        "b5c62171acc04f5918abdecb2fbb7269c59b3c78a26e87775d417565a9180b0a"
    );
    assert_eq!(hash("x = 123.4500", &[]), hash("z = 12345e-2", &[]));
    assert_ne!(hash("x = 1.0", &[]), hash("x = 1.000000000000000001", &[]));
    assert_ne!(hash("x = 1", &[]), hash("x = 1.0", &[]));
    assert_ne!(
        hash("x = 1.0\ny = x + 1.0", &["y"]),
        hash("y = 1.0 + 1.0", &["y"])
    );
}

#[test]
fn wide_literals_keep_their_exact_magnitudes() {
    for (hex, decimal, next) in [
        (
            "0x8000000000000000",
            "9223372036854775808",
            "9223372036854775809",
        ),
        (
            "0x10000000000000000",
            "18446744073709551616",
            "18446744073709551617",
        ),
    ] {
        let value = hash(&format!("x = {decimal}"), &[]);
        assert_eq!(value, hash(&format!("x = {hex}"), &[]));
        assert_ne!(value, hash(&format!("x = {next}"), &[]));
    }
    assert_eq!(hash("x = 1e309", &[]), hash("x = 10.0e308", &[]));
    assert_ne!(
        hash("x = 1e309", &[]),
        hash("x = 1.000000000000000001e309", &[])
    );
}

#[test]
fn names_and_layout_do_not_change_edges() {
    let a = "x = elementof(reals)\ny = exp(x) + exp(x)";
    let b = "v = base.add(t, exp(z))\nt = exp(z)\nz = elementof(reals)\n# note";
    let c = "v = t + t\nt = exp(z)\nz = elementof(reals)";
    assert_eq!(hash(a, &[]), hash(b, &[]));
    assert_eq!(hash(a, &["y"]), hash(b, &["v"]));
    assert_ne!(hash(b, &[]), hash(c, &[]));
    let more = format!("{a}\n_unused = sin(x)");
    assert_ne!(hash(a, &[]), hash(&more, &[]));
    assert_eq!(hash(a, &["y"]), hash(&more, &["y"]));
    assert_ne!(
        hash("a ~ Normal(0.0,1.0)\nb = lawof([a,a])", &["b"]),
        hash(
            "a ~ Normal(0.0,1.0)\nc ~ Normal(0.0,1.0)\nb = lawof([a,c])",
            &["b"]
        )
    );
}

#[test]
fn projection_order_and_keyword_wiring() {
    let a = "a = elementof(reals)\nb = elementof(reals)\nf = functionof(a - b)\ny = f(a = 5.0, b = 2.0)";
    let b = "z = elementof(reals)\nb = elementof(reals)\nf = functionof(z - b)\ny = f(b = 2.0, z = 5.0)";
    assert_eq!(hash(a, &["y"]), hash(b, &["y"]));
    assert_ne!(
        hash(a, &["y"]),
        hash(&a.replace("a - b)", "a - b, a, b)"), &["y"])
    );
    assert_ne!(hash(a, &["y", "f"]), hash(a, &["f", "y"]));
    assert_ne!(
        hash("x = record(k=1,l=2)", &[]),
        hash("x = record(l=2,k=1)", &[])
    );
}

#[test]
fn terminal_order_and_symmetric_uses() {
    let terms = ["a = exp(x)", "b = exp(y)", "c = sin(x)"];
    let mut results = std::collections::HashSet::new();
    for order in [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ] {
        let ops = order.map(|n| terms[n]).join("\n");
        results.insert(hash(
            &format!("x = elementof(reals)\ny = elementof(reals)\n{ops}"),
            &[],
        ));
    }
    assert_eq!(results.len(), 1);
    let base = "p = Normal(0.0,1.0)\na ~ p\nb ~ p\nc ~ p\nd ~ p";
    let cycle = format!("{base}\nw = a-b\nx = b-c\ny = c-d\nz = d-a");
    let pairs = format!("{base}\nw = a-b\nx = b-a\ny = c-d\nz = d-c");
    assert_ne!(hash(&cycle, &[]), hash(&pairs, &[]));
    assert_eq!(
        hash(&cycle, &[]),
        hash(&format!("{base}\ny = c-d\nx = b-c\nw = a-b\nz = d-a"), &[])
    );
}

#[test]
fn aggregate_binders_are_local() {
    let source = "a = [1.0, 2.0]\nx[.i] := a[.i]";
    assert_eq!(hash(source, &[]), hash(&source.replace(".i", ".j"), &[]));
}

#[test]
fn a_port_tracks_only_the_requested_columns() {
    let src = "x = load_data(\"a.csv\",cartpow(cartprod(x=reals,y=reals),2))\na=x.x\nb=x.y";
    let mut m = flatppl_syntax::parse(src).unwrap();
    let bundle = ModuleBundle::new();
    infer_module(&mut m, &bundle, Level::Type);
    let sources = HashMap::new();
    let mut graph = Graph::new(&m, src, &bundle, &sources);
    let one = graph.target(&["a"]).unwrap();
    assert_eq!(one.ports[0].columns, ["x"]);
    assert_eq!(one.digest(), hash(&src.replace("a.csv", "b.csv"), &["a"]));
    assert_eq!(
        graph.target(&["b", "a"]).unwrap().ports[0].columns,
        ["x", "y"]
    );
    assert!(
        graph.target(&["a", "x"]).unwrap().ports[0]
            .columns
            .is_empty()
    );
}

#[test]
fn splats_preserve_the_projection_and_its_wiring() {
    let y = |params: &str, call: &str| {
        hash(
            &format!("r=record(a=1,b=2)\nt=(1,2)\n{params}\ny=f({call})"),
            &["y"],
        )
    };
    let f = "f(a,b)=a-b";
    assert_ne!(y(f, "r"), y("f(b,a)=b-a", "r"));
    assert_eq!(y(f, "r"), y(f, "a=r.a,b=r.b"));
    assert_eq!(y(f, "t"), y(f, "t[1],t[2]"));
    assert_eq!(y(f, "1,2"), y(f, "b=2,a=1"));
    assert_ne!(y(f, "r"), y(f, "1,2"));
    let aliased = |params: &str| hash(&format!("{params}\ng=f\ny=g(a=1,b=2)"), &["y"]);
    assert_ne!(aliased(f), aliased("f(b,a)=b-a"));
}

#[test]
fn alias_roots_and_observable_derivative_labels() {
    assert_eq!(hash("x=2.0", &[]), hash("x=2.0\na=x", &[]));
    assert_eq!(hash("x=2.0", &["x"]), hash("x=2.0\na=x", &["a"]));
    let grad = "x=2.0\nz=3.0\ny=gradient(x*z,a=x,b=z).a";
    assert_ne!(
        hash(grad, &["y"]),
        hash(&grad.replace("a=x,b=z", "b=x,a=z"), &["y"])
    );
}

#[test]
fn callbacks_preserve_formal_wiring() {
    let y = |f: &str, body: &str| hash(&format!("{f}\ny={body}"), &["y"]);
    let f = "f(a,b)=a-b";
    let reversed = "f(b,a)=b-a";
    let named = "f.(a=[5.0],b=[2.0])";
    assert_ne!(y(f, named), y(reversed, named));
    assert_eq!(y(f, named), y("f(x,b)=x-b", "f.(b=[2.0],x=[5.0])"));
    assert_eq!(y(f, named), y(f, "broadcast(f,[5.0],[2.0])"));
    let table = "broadcast(f,table(a=[5.0],b=[2.0]))";
    assert_ne!(y(f, table), y(reversed, table));
    let chain = "fchain(x -> record(a=x,b=2.0),f)(5.0)";
    assert_ne!(y(f, chain), y(reversed, chain));
    let tuple = "fchain(x -> (x,2.0),f)(5.0)";
    assert_eq!(y(f, tuple), y(reversed, tuple));
    let inferred = "a=elementof(reals)\nb=elementof(reals)\nf=functionof(a-b)";
    let renamed = "z=elementof(reals)\nb=elementof(reals)\nf=functionof(z-b)";
    assert_eq!(y(inferred, named), y(renamed, "f.(b=[2.0],z=[5.0])"));
}

#[test]
fn builtin_calls_use_formal_slots() {
    let y = |expr: &str| hash(&format!("r=record(a=2,b=3)\ny={expr}"), &["y"]);
    assert_eq!(y("add(b=3,a=2)"), y("2+3"));
    assert_eq!(y("add(r)"), y("add(r.a,r.b)"));
    assert_eq!(y("Normal(mu=0.0,sigma=1.0)"), y("Normal(0.0,1.0)"));
}

#[test]
fn likelihood_points_bind_fields_even_for_one_input() {
    let y = |kernel: &str, query: &str| {
        hash(
            &format!("{kernel}\nL=likelihoodof(f,2.0)\ny={query}"),
            &["y"],
        )
    };
    let score = "logdensityof(L,record(a=5.0,b=2.0))";
    let posterior = "bayesupdate(L,joint(a=Normal(0.0,1.0),b=Normal(0.0,1.0)))";
    for query in [score, posterior] {
        assert_ne!(
            y("f(a,b)=Normal(a-b,1.0)", query),
            y("f(b,a)=Normal(b-a,1.0)", query)
        );
        let inferred = "a=elementof(reals)\nb=elementof(reals)\nf=functionof(Normal(a-b,1.0))";
        assert_ne!(
            y(inferred, query),
            y(&inferred.replace("a-b", "b-a"), query)
        );
    }
    let joint = "logdensityof(joint_likelihood(L,likelihoodof((a,b)->Normal(a+b,1.0),2.0)),record(a=5.0,b=2.0))";
    assert_ne!(
        y("f(a)=Normal(a,1.0)", joint),
        y("f(b)=Normal(b,1.0)", joint)
    );
    for expr in [
        "joint(f,f)",
        "joint(x=f,y=f)",
        "joint(pushfwd(exp,f),pushfwd(exp,f))",
        "joint(kchain(f,x -> Normal(x,1.0)),f)",
        "joint(jointchain(f,x -> Normal(x,1.0)),f)",
        "joint(x=jointchain(p=f,q=x -> Normal(x.p,1.0)),z=f)",
        "joint(iid(f,2),f)",
    ] {
        let query = |f: &str| hash(&format!("{f}\nK={expr}"), &["K"]);
        assert_ne!(
            query("f(a,b)=Normal(a-b,1.0)"),
            query("f(b,a)=Normal(b-a,1.0)")
        );
    }
}
