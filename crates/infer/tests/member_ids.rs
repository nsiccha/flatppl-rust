//! Inference records the resolved standard-module member on each reference.

use flatppl_core::graph::verify_members;
use flatppl_core::member::members;
use flatppl_core::{MemberId, MemberRef, Module, Node, NodeId, RefNs};
use flatppl_infer::{Level, ModuleBundle, Severity, infer_module_ext, parse_catalogue};

fn inferred(src: &str) -> Module {
    let mut module = flatppl_syntax::parse(src).unwrap();
    let diagnostics = flatppl_infer::infer(&mut module);
    assert!(
        diagnostics.iter().all(|d| d.severity != Severity::Error),
        "{diagnostics:?}"
    );
    module
}

/// Every `alias.member` reference node, with its member name.
fn member_refs(m: &Module) -> Vec<(NodeId, String)> {
    (0..m.node_count())
        .map(<NodeId as flatppl_core::Idx>::from_usize)
        .filter_map(|id| match m.node(id) {
            Node::Ref(r) if matches!(r.ns, RefNs::Module(_)) => {
                Some((id, m.resolve(r.name).to_string()))
            }
            _ => None,
        })
        .collect()
}

#[test]
fn inference_records_each_member_reference() {
    let m = inferred(
        r#"
sf = standard_module("special-functions", "0.1")
alias = sf
hep = standard_module("particle-physics", "0.1")
x = elementof(reals)
a = sf.erf(x)
b = alias.log_ndtr(x)
c = broadcast(sf.erfc, [x, x])
y ~ hep.CrystalBall(m0 = 0.0, sigma = 1.0, alpha = 1.5, n = 2.0)
"#,
    );
    verify_members(&m).unwrap();
    let mut seen: Vec<(String, MemberId)> = member_refs(&m)
        .into_iter()
        .map(|(id, name)| (name, m.member_of(id).expect("recorded")))
        .collect();
    seen.sort();
    assert_eq!(
        seen,
        [
            (
                "CrystalBall".into(),
                MemberId::ParticlePhysics(members::ParticlePhysics::CrystalBall)
            ),
            (
                "erf".into(),
                MemberId::SpecialFunctions(members::SpecialFunctions::Erf)
            ),
            (
                "erfc".into(),
                MemberId::SpecialFunctions(members::SpecialFunctions::Erfc)
            ),
            (
                "log_ndtr".into(),
                MemberId::SpecialFunctions(members::SpecialFunctions::LogNdtr)
            ),
        ]
    );
}

#[test]
fn an_unknown_version_is_refused() {
    let mut module = flatppl_syntax::parse(
        r#"
sf = standard_module("special-functions", "0.2")
x = elementof(reals)
a = sf.erf(x)
"#,
    )
    .unwrap();
    let diagnostics = flatppl_infer::infer(&mut module);
    assert!(
        diagnostics
            .iter()
            .any(|d| d.severity == Severity::Error && d.message.contains("unknown version")),
        "{diagnostics:?}"
    );
}

#[test]
fn standard_modules_accept_a_matching_compatibility_alternative() {
    let source = |compat, named| {
        let call = if named {
            format!("compat = \"{compat}\"\nh = standard_module(\"particle-physics\", compat)\n")
        } else {
            format!("h = standard_module(\"particle-physics\", \"{compat}\")\n")
        };
        call + "v = h.kallen(1.0, 2.0, 3.0)\n"
    };
    for (compat, named) in [("0.0, 0.1", false), ("0.1.0, 2", true)] {
        let src = source(compat, named);
        // Both readers and inference must resolve to the catalogue's identity.
        let parsed = flatppl_syntax::parse(&src).unwrap();
        let checked = inferred(&src);
        for module in [parsed, checked] {
            let [(id, _)] = member_refs(&module)[..] else {
                panic!("one member reference")
            };
            assert_eq!(
                module.member_of(id),
                Some(MemberId::ParticlePhysics(members::ParticlePhysics::Kallen)),
                "{compat}"
            );
        }
    }
    for (compat, named) in [
        ("0.0, 0.2", false),
        ("0.1.1, 2", true),
        ("0.1, invalid", false),
        ("0.1,", false),
    ] {
        let mut module = flatppl_syntax::parse(&source(compat, named)).unwrap();
        let diagnostics = flatppl_infer::infer(&mut module);
        assert!(
            diagnostics.iter().any(|d| d.severity == Severity::Error),
            "{compat}"
        );
    }
}

#[test]
fn an_external_member_is_marked_external() {
    let ext = parse_catalogue(
        r#"Catalogue(base: [], modules: [
            Module(name: "myext", version: "0.1", bindings: [
                Binding(name: "MyDist", sig: Distribution(
                    domain: Scalar(Real), support: Reals, mass: Normalized)),
            ]),
        ])"#,
    )
    .unwrap();
    let mut m = flatppl_syntax::parse(
        r#"
e = standard_module("myext", "0.1")
x = e.MyDist(0.0, 1.0)
"#,
    )
    .unwrap();
    let diagnostics = infer_module_ext(&mut m, &ModuleBundle::new(), &[ext], Level::Shape);
    assert!(
        diagnostics.iter().all(|d| d.severity != Severity::Error),
        "{diagnostics:?}"
    );
    verify_members(&m).unwrap();
    let [(id, _)] = member_refs(&m)[..] else {
        panic!("one member reference")
    };
    assert_eq!(m.member_ref_of(id), Some(MemberRef::External));
    assert_eq!(m.member_of(id), None);
}

#[test]
fn a_reference_built_after_inference_without_an_entry_fails_the_check() {
    let mut m = inferred(
        r#"
sf = standard_module("special-functions", "0.1")
x = elementof(reals)
a = sf.erf(x)
"#,
    );
    let alias = m.symbol("sf").unwrap();
    let name = m.intern("erfc");
    let x = m.alloc(Node::Lit(flatppl_core::Scalar::Real(0.5)));
    let callee = m.alloc(Node::Ref(flatppl_core::Ref {
        ns: RefNs::Module(alias),
        name,
    }));
    let call = m.alloc(Node::Call(flatppl_core::Call {
        head: flatppl_core::CallHead::User(callee),
        args: Box::new([x]),
        named: Box::new([]),
        inputs: None,
    }));
    let b = m.intern("b");
    m.add_binding(flatppl_core::Binding {
        name: b,
        rhs: call,
        doc: None,
        public: true,
        synthetic: false,
    });
    assert_eq!(verify_members(&m), Err(vec![callee]));

    // The builder records the entry.
    let built = flatppl_core::graph::member_ref(
        &mut m,
        alias,
        MemberId::SpecialFunctions(members::SpecialFunctions::Erfc),
    );
    m.set_binding_rhs(m.binding_by_name(b).unwrap(), built);
    verify_members(&m).unwrap();
}

#[test]
fn the_readers_record_members_without_inference() {
    let src = r#"
sf = standard_module("special-functions", "0.1")
x = elementof(reals)
a = sf.erf(x)
"#;
    let parsed = flatppl_syntax::parse(src).unwrap();
    verify_members(&parsed).unwrap();
    let mut module = parsed.clone();
    flatppl_infer::infer(&mut module);
    let read = flatppl_flatpir::read(&flatppl_flatpir::write(&module)).unwrap();
    verify_members(&read).unwrap();
    for m in [&parsed, &read] {
        let [(id, _)] = member_refs(m)[..] else {
            panic!("one member reference")
        };
        assert_eq!(
            m.member_of(id),
            Some(MemberId::SpecialFunctions(members::SpecialFunctions::Erf))
        );
    }
}

#[test]
fn a_reader_marks_a_host_module_and_skips_an_unknown_member() {
    let m = flatppl_syntax::parse(
        r#"
e = standard_module("myext", "0.1")
sf = standard_module("special-functions", "0.1")
a = e.MyDist(0.0, 1.0)
b = sf.no_such_member(1.0)
"#,
    )
    .unwrap();
    let refs = member_refs(&m);
    let entry = |name: &str| {
        let (id, _) = refs.iter().find(|(_, n)| n == name).unwrap();
        m.member_ref_of(*id)
    };
    assert_eq!(entry("MyDist"), Some(MemberRef::External));
    assert_eq!(entry("no_such_member"), None);
}

#[test]
fn callee_member_follows_one_alias_hop() {
    let m = inferred(
        r#"
sf = standard_module("special-functions", "0.1")
f = sf.erf
x = elementof(reals)
a = f(x)
"#,
    );
    let f = m
        .binding(m.binding_by_name(m.symbol("f").unwrap()).unwrap())
        .rhs;
    let a = m
        .binding(m.binding_by_name(m.symbol("a").unwrap()).unwrap())
        .rhs;
    let Node::Call(call) = m.node(a) else {
        panic!("a call")
    };
    let flatppl_core::CallHead::User(callee) = call.head else {
        panic!("a user call")
    };
    let erf = Some(MemberId::SpecialFunctions(members::SpecialFunctions::Erf));
    assert_eq!(flatppl_core::graph::callee_member(&m, f), erf);
    assert_eq!(flatppl_core::graph::callee_member(&m, callee), erf);
}

#[test]
#[should_panic(expected = "lost its member entry")]
fn callee_member_refuses_a_lost_entry() {
    let mut m = inferred(
        r#"
sf = standard_module("special-functions", "0.1")
x = elementof(reals)
a = sf.erf(x)
"#,
    );
    let alias = m.symbol("sf").unwrap();
    let name = m.intern("erfc");
    let copied = m.alloc(Node::Ref(flatppl_core::Ref {
        ns: RefNs::Module(alias),
        name,
    }));
    flatppl_core::graph::callee_member(&m, copied);
}

#[test]
fn a_bare_member_head_is_a_member_and_still_unresolvable_in_source() {
    let mut m = flatppl_syntax::parse("y = CrystalBall(0.0, 1.0, 1.5, 2.0)\n").unwrap();
    let rhs = m
        .binding(m.binding_by_name(m.symbol("y").unwrap()).unwrap())
        .rhs;
    let Node::Call(call) = m.node(rhs) else {
        panic!("a call")
    };
    assert_eq!(
        call.head,
        flatppl_core::CallHead::Member(MemberId::ParticlePhysics(
            members::ParticlePhysics::CrystalBall
        ))
    );
    let diagnostics = flatppl_infer::infer(&mut m);
    assert!(
        diagnostics
            .iter()
            .any(|d| d.severity == Severity::Error && d.message.contains("unresolvable call")),
        "{diagnostics:?}"
    );
}
