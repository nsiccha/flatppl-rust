use crate::derivatives::Request;
use flatppl_graph_hash::Graph;
use serde::Deserialize;

#[derive(Deserialize)]
struct Query {
    #[serde(flatten)]
    model: Request,
    targets: Option<Vec<String>>,
}

/// Hash all terminal computations, or just an ordered selection of targets.
/// Input locations are returned separately so a host can attach its data.
pub fn graph_hash_str(input: &str) -> Result<String, String> {
    let Query { model, targets } =
        serde_json::from_str(input).map_err(|e| format!("graph request: {e}"))?;
    let mut m = flatppl_syntax::parse(&model.source).map_err(|e| e.message)?;
    let path = model.path.as_deref().unwrap_or("model.flatppl");
    let bundle = model
        .resolve_modules(&m, path)
        .map_err(|e| serde_json::json!(e).to_string())?;
    let (diagnostics, bundle) =
        flatppl_infer::infer_module_with_inputs(&mut m, bundle, flatppl_infer::Level::Type);
    for diagnostic in diagnostics {
        if diagnostic.severity == flatppl_infer::Severity::Error {
            return Err(diagnostic.message);
        }
    }
    let mut graph = Graph::new(&m, &model.source, &bundle, &model.sources);
    let result = if let Some(targets) = targets {
        graph.target(&targets.iter().map(String::as_str).collect::<Vec<_>>())?
    } else {
        graph.model()?
    };
    let ports: Vec<_> = result
        .ports
        .iter()
        .map(|p| (&p.importer, &p.source, &p.columns))
        .collect();
    Ok(serde_json::json!({"version":1,"hash":result.digest(),"ports":ports}).to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn empty_target_list_is_not_a_model_request() {
        let request = serde_json::json!({"source":"x=1.0", "targets":[]});
        assert_eq!(
            graph_hash_str(&request.to_string()).unwrap_err(),
            "select at least one target"
        );
    }

    #[test]
    fn changing_an_unused_import_does_not_change_the_target() {
        let hash = |other: i32| {
            graph_hash_str(
                &serde_json::json!({
                    "source": "m = load_module(\"m.flatppl\")\ny = exp(m.x)",
                    "sources": {"m.flatppl": format!("x = 2.0\nother = {other}")},
                    "targets": ["y"]
                })
                .to_string(),
            )
            .unwrap()
        };
        assert_eq!(hash(1), hash(2));
    }

    #[test]
    fn repeated_loads_share_the_resolved_instance() {
        let hash = |other: &str| {
            graph_hash_str(&serde_json::json!({
            "source":format!("a=load_module(\"m.flatppl\")\nb=load_module(\"m.flatppl\")\ny=a.x-{other}.x"),
            "sources":{"m.flatppl":"x=exp(2.0)"},
            "targets":["y"]
        }).to_string()).unwrap()
        };
        assert_eq!(hash("a"), hash("b"));
    }

    #[test]
    fn imported_keywords_bind_in_the_defining_module() {
        let hash = |f: &str, args: &str| {
            graph_hash_str(
                &serde_json::json!({
                    "source":format!("m=load_module(\"m.flatppl\")\ny=m.f({args})"),
                    "sources":{"m.flatppl":f},
                    "targets":["y"]
                })
                .to_string(),
            )
            .unwrap()
        };
        let a = hash("f(a,b)=a-b", "a=1,b=2");
        assert_ne!(a, hash("f(b,a)=b-a", "a=1,b=2"));
        assert_eq!(a, hash("f(z,b)=z-b", "z=1,b=2"));
    }

    fn target(source: &str, dep: &str) -> String {
        graph_hash_str(
            &serde_json::json!({
                "source":source,
                "sources":{"m.flatppl":dep,"s.flatppl":"x=2.0"},
                "targets":["y"]
            })
            .to_string(),
        )
        .unwrap()
    }

    #[test]
    fn repeated_substitutions_use_resolved_members() {
        let dep = "x=external(reals)\nz=elementof(reals)";
        let source = "s=load_module(\"s.flatppl\")\na=load_module(\"m.flatppl\",x=s.x)\nb=load_module(\"m.flatppl\",x=s.x)\ny=a.z-b.z";
        assert_eq!(
            target(source, dep),
            target(&source.replace("-b.z", "-a.z"), dep)
        );
        assert_ne!(
            target(source, dep),
            target(&source.replace("x=s.x)\ny", "x=3.0)\ny"), dep)
        );
    }

    #[test]
    fn substitution_preserves_literal_reference_role() {
        let dep = "x=external(reals)\na=exp(x)";
        let source = "c=2.0\nm=load_module(\"m.flatppl\",x=c)\ny=m.a";
        let inline = source.replace("x=c", "x=2.0");
        assert_ne!(target(source, dep), target(&inline, dep));
        assert_eq!(target(source, dep), target("c=2.0\ny=exp(c)", dep));
        assert_eq!(target(&inline, dep), target("y=exp(2.0)", dep));
    }

    #[test]
    fn unresolved_higher_order_splats_do_not_produce_identities() {
        for body in [
            "g(k,x)=k(x)\ny=g(f,record(a=5.0,b=2.0))",
            "g(k,x)=k.(x)\ny=g(f,table(a=[5.0],b=[2.0]))",
        ] {
            let source = format!("f(a,b)=a-b\n{body}");
            let request = serde_json::json!({"source":source,"targets":["y"]});
            assert_eq!(
                graph_hash_str(&request.to_string()).unwrap_err(),
                "unresolved callable argument wiring"
            );
        }
    }

    #[test]
    fn unresolved_joint_kernel_inputs_do_not_produce_identities() {
        let request = serde_json::json!({
            "source":"f(a,b)=Normal(a-b,1.0)\ng(k)=joint(k,k)\ny=g(f)",
            "targets":["y"]
        });
        assert_eq!(
            graph_hash_str(&request.to_string()).unwrap_err(),
            "unresolved callback argument wiring"
        );
    }

    #[test]
    fn higher_order_kernel_wrappers_cannot_hide_input_names() {
        let request = serde_json::json!({
            "source":"f(a,b)=Normal(a-b,1.0)\ng(k)=pushfwd(exp,k)\ny=joint(g(f),g(f))",
            "targets":["y"]
        });
        assert_eq!(
            graph_hash_str(&request.to_string()).unwrap_err(),
            "unresolved callback argument wiring"
        );
    }

    #[test]
    fn imported_measures_have_the_same_interface_as_local_measures() {
        for law in [
            "Normal(0.0,1.0)",
            "weighted(0.5,Normal(0.0,1.0))",
            "lawof(draw(Normal(0.0,1.0)))",
        ] {
            for op in ["joint", "superpose"] {
                let dep = format!("f={law}\ny={op}(f,f)");
                let local = target(&dep, "");
                assert_eq!(target("m=load_module(\"m.flatppl\")\ny=m.y", &dep), local);
                assert_eq!(
                    target(
                        &format!("m=load_module(\"m.flatppl\")\ny={op}(m.f,m.f)"),
                        &dep
                    ),
                    local
                );
            }
        }
    }

    #[test]
    fn inferred_inputs_and_opaque_splats() {
        let dep = "a=elementof(reals)\nb=elementof(reals)\nf=functionof(a-b)";
        let source = "m=load_module(\"m.flatppl\")\ny=m.f(a=5.0,b=2.0)";
        assert_eq!(
            target(source, dep),
            target(&format!("{dep}\ny=f(a=5.0,b=2.0)"), dep)
        );
        let opaque = "x=external(cartprod(a=reals,b=reals))\nf(a,b)=a-b\ny=f(x)";
        assert_eq!(
            target(opaque, dep),
            target(&opaque.replace("f(x)", "f(x.a,x.b)"), dep)
        );
    }
}
